"""
小盘股 1 分钟线下载（日内分钟级策略的数据准备）

股票池：每个交易日按当天流通市值取最小的 30%，剔除 ST（含 *ST、退市整理）、
科创板、北交所。取所有交易日股票池的并集来下载。

为什么按日取而不是用今天的名单：今天的小盘股里有一半一年前不是小盘股，
反过来也一样。用今天的名单回测是未来函数——等于提前知道了谁会跌成小盘股。

为什么能断点续传、有截止时间
----------------------------
miniQMT 只提供约 13 个月的 1 分钟线（实测最早到 2025-09-05），而且批量接口
会卡住，只能逐只下载，平均每只约 23 秒，近两千只要十几个小时。必须放在晚上跑，
到 --deadline（默认 08:30）准时停下把客户端让给实盘，没下完的下次接着下。
已完成的记在 <lab>/minute_progress.txt，重跑时跳过。

数据下载进 miniQMT 本地缓存，转换进研究实验室是下一步的事。

用法：
    python download_smallcap_minute.py
    python download_smallcap_minute.py --deadline 07:00
"""

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from download_common import Board, filter_boards, to_vt_symbol        # noqa: E402
from st_filter import require_st_periods, st_symbols_on               # noqa: E402


ST_LAB: str = r"D:\WorkSpace\alpha_lab\ashare10y_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="小盘股 1 分钟线下载")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\smallcap_1m")
    parser.add_argument("--start", default="2025-09-01", help="QMT 1分钟线实测最早到 2025-09-05")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--quantile", type=float, default=0.30, help="取流通市值最小的比例")
    parser.add_argument("--deadline", default="08:30", help="到这个时刻停止，把客户端让给实盘")
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def load_circ_mv(lab: Path, dates: list[str]) -> pl.DataFrame:
    """
    逐日拉流通市值，缓存到 <lab>/circ_mv.parquet，已有的日期不重复拉
    """
    import tushare as ts

    cache: Path = lab / "circ_mv.parquet"
    have: pl.DataFrame = pl.read_parquet(cache) if cache.exists() else pl.DataFrame()
    done: set[str] = set(have["date"].unique()) if not have.is_empty() else set()

    todo: list[str] = [d for d in dates if d not in done]
    if todo:
        log(f"拉取流通市值：{len(todo)} 个交易日")

    pro = ts.pro_api()
    frames: list[pl.DataFrame] = [have] if not have.is_empty() else []

    for i, d in enumerate(todo, 1):
        df = pro.daily_basic(trade_date=d.replace("-", ""), fields="ts_code,circ_mv")
        if df is None or df.empty:
            continue

        frames.append(pl.DataFrame({
            "date": [d] * len(df),
            "vt_symbol": [to_vt_symbol(c) for c in df["ts_code"]],
            "circ_mv": df["circ_mv"].astype(float).tolist(),
        }))

        if i % 20 == 0:
            log(f"  流通市值 {i}/{len(todo)}")
            pl.concat(frames).write_parquet(cache)

        time.sleep(0.35)              # tushare 限频

    result: pl.DataFrame = pl.concat(frames) if frames else pl.DataFrame()
    if todo and not result.is_empty():
        result.write_parquet(cache)

    return result


def build_universe(lab: Path, args: argparse.Namespace) -> tuple[pl.DataFrame, list[str]]:
    """
    按日构造小盘股票池

    Returns
    -------
    (逐日股票池表 date/vt_symbol, 需要下载的并集)
    """
    from xtquant import xtdata                                    # type: ignore

    raw = xtdata.get_trading_dates(
        "SH", args.start.replace("-", ""), args.end.replace("-", "")
    )
    dates: list[str] = sorted({
        datetime.fromtimestamp(int(t) / 1000).strftime("%Y-%m-%d") for t in raw
    })
    log(f"交易日 {len(dates)} 个：{dates[0]} ~ {dates[-1]}")

    mv: pl.DataFrame = load_circ_mv(lab, dates)
    periods: pl.DataFrame = require_st_periods(ST_LAB)

    rows: list[pl.DataFrame] = []
    for d in dates:
        day: pl.DataFrame = mv.filter(pl.col("date") == d)
        if day.is_empty():
            continue

        # 先剔除科创板、北交所、当天的 ST，再在剩下的里面取市值最小的 30%。
        # 顺序不能反：先取30%再剔除，池子会因为 ST 集中在小市值而明显变小
        symbols: list[str] = filter_boards(day["vt_symbol"].to_list(), {Board.STAR, Board.BSE})
        st: set[str] = st_symbols_on(periods, d)
        day = day.filter(pl.col("vt_symbol").is_in(symbols) & ~pl.col("vt_symbol").is_in(st))

        n: int = int(day.height * args.quantile)
        rows.append(day.sort("circ_mv").head(n).select(["date", "vt_symbol", "circ_mv"]))

    pool: pl.DataFrame = pl.concat(rows)
    pool.write_parquet(lab / "smallcap_pool.parquet")

    union: list[str] = sorted(pool["vt_symbol"].unique().to_list())
    per_day: float = pool.group_by("date").len()["len"].mean()
    log(f"逐日股票池平均 {per_day:.0f} 只，全期并集 {len(union)} 只")

    return pool, union


def to_qmt(vt_symbol: str) -> str:
    code, ex = vt_symbol.split(".")
    return f"{code}.{'SH' if ex == 'SSE' else 'SZ'}"


def main() -> None:
    args: argparse.Namespace = parse_args()

    lab: Path = Path(args.lab)
    lab.mkdir(parents=True, exist_ok=True)

    hh, mm = (int(x) for x in args.deadline.split(":"))
    now: datetime = datetime.now()
    deadline: datetime = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += timedelta(days=1)
    log(f"截止时间 {deadline:%Y-%m-%d %H:%M}，到点停止，未完成的下次续传")

    _, union = build_universe(lab, args)

    progress: Path = lab / "minute_progress.txt"
    done: set[str] = set(progress.read_text(encoding="utf-8").split()) if progress.exists() else set()
    todo: list[str] = [s for s in union if s not in done]
    log(f"待下载 {len(todo)} 只（已完成 {len(done)} 只）")

    from xtquant import xtdata                                    # type: ignore
    xtdata.enable_hello = False

    start: str = args.start.replace("-", "")
    end: str = args.end.replace("-", "")

    t0: float = time.time()
    finished: int = 0

    with progress.open("a", encoding="utf-8") as f:
        for i, vt_symbol in enumerate(todo, 1):
            if datetime.now() >= deadline:
                log(f"到截止时间，停止。本次完成 {finished} 只，剩余 {len(todo) - i + 1} 只，下次续传")
                return

            s0: float = time.time()
            try:
                xtdata.download_history_data(to_qmt(vt_symbol), period="1m",
                                             start_time=start, end_time=end)
            except Exception as e:                                # noqa: BLE001
                log(f"  {vt_symbol} 下载失败：{e}")
                continue

            f.write(vt_symbol + "\n")
            f.flush()
            finished += 1

            avg: float = (time.time() - t0) / finished
            eta: datetime = datetime.now() + timedelta(seconds=avg * (len(todo) - i))
            log(f"  [{i}/{len(todo)}] {vt_symbol} {time.time() - s0:.0f}s  "
                f"平均 {avg:.0f}s/只  预计全部完成 {eta:%m-%d %H:%M}")

    log(f"全部完成，共 {finished} 只，耗时 {(time.time() - t0) / 3600:.1f} 小时")


if __name__ == "__main__":
    main()
