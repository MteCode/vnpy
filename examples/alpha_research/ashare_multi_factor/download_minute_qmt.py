"""
全市场分钟线 / 分笔下载（miniQMT），转存为自己的 parquet，逐次累积

为什么要转存
------------
miniQMT 服务器只保留滚动窗口：1 分钟线、5 分钟线约一年，分笔约一个月，
最早的数据每天都在被丢掉（2026-09 实测 1m 最早到 2025-09-05，一个月后已变成
2025-10-14）。只下到客户端缓存里，历史永远只有一年；转存到自己的 parquet
并定期追加，历史才会越攒越长。至少每隔几个月跑一次，否则中间会断档。

tushare 的分钟线（stk_mins）本账号限频每小时 1 次，全市场不可行，所以只用 QMT。

数据口径
--------
- 不复权原始价格（dividend_type=none）。复权用日线的复权因子另算，
  分钟线存复权价的话，每次除权都要整段重写
- volume 是 QMT 原样单位（股票为"手"），amount 为元
- datetime 为 bar 的结束时刻（QMT 口径：09:31 这根是 09:30~09:31）
- 股票池：沪深A股 + 京市A股 + 常用指数，全部下载（含 ST、科创板、北交所）。
  研究时再按时点剔除 ST、科创板、北交所——数据层不做筛选，免得以后换口径要重下

断点续传与截止时间
------------------
每只股票的 parquet 已覆盖到目标交易日的就跳过，否则从已有的最后一天接着下，
所以中途停掉、隔天再跑都安全。到 --deadline（默认 08:30）准时停下，
把客户端让给实盘。

输出：<out>/<周期>/<vt_symbol>.parquet，日志同时写 <out>/log/minute_YYYYMMDD.log

用法：
    python download_minute_qmt.py                       # 1m + 5m
    python download_minute_qmt.py --periods tick        # 分笔（只有约一个月，量很大）
    python download_minute_qmt.py --periods 1m --limit 20   # 试跑
"""

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from download_common import to_vt_symbol                              # noqa: E402

INDEXES: list[str] = [
    "000001.SH", "000016.SH", "000300.SH", "000905.SH", "000852.SH", "000688.SH",
    "399001.SZ", "399006.SZ",
]
BAR_FIELDS: list[str] = ["time", "open", "high", "low", "close", "volume", "amount"]
TICK_FIELDS: list[str] = [
    "time", "lastPrice", "open", "high", "low", "lastClose", "amount", "volume", "pvolume",
    "transactionNum", "askPrice", "askVol", "bidPrice", "bidVol",
]
# 服务器的窗口比这个短，从更早开始要也只会返回窗口内的；写早一些不会漏
EARLIEST: dict[str, str] = {"1d": "19900101", "1m": "20240101", "5m": "20240101", "tick": "20250101"}

LOG_FILE: Path | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="全市场分钟线/分笔下载（miniQMT）")
    parser.add_argument("--out", default=r"D:\WorkSpace\alpha_lab\minute")
    parser.add_argument("--periods", nargs="+", default=["1m", "5m"], choices=["1d", "1m", "5m", "tick"])
    parser.add_argument("--deadline", default="08:30", help="到这个时刻停止，把客户端让给实盘")
    parser.add_argument("--limit", type=int, default=0, help="只下前 N 只，试跑用")
    return parser.parse_args()


def log(msg: str) -> None:
    line: str = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    print(line, flush=True)
    if LOG_FILE:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def target_day(xtdata) -> str:
    """最后一个已收盘的交易日（15:30 之后才算当天收盘，数据才完整）"""
    now: datetime = datetime.now()
    raw = xtdata.get_trading_dates("SH", (now - timedelta(days=20)).strftime("%Y%m%d"), now.strftime("%Y%m%d"))
    days: list[str] = sorted(datetime.fromtimestamp(int(t) / 1000).strftime("%Y%m%d") for t in raw)
    if days and days[-1] == now.strftime("%Y%m%d") and now.hour * 60 + now.minute < 15 * 60 + 30:
        days.pop()
    return days[-1]


def universe(xtdata) -> list[str]:
    stocks: list[str] = []
    for sector in ("沪深A股", "京市A股"):
        stocks += xtdata.get_stock_list_in_sector(sector)
    return sorted(set(stocks)) + INDEXES


def to_frame(df, period: str) -> pl.DataFrame:
    """QMT 返回的 pandas 表转成 polars，time（毫秒）转成北京时间 datetime"""
    pdf = df.reset_index(drop=True)
    out: pl.DataFrame = pl.from_pandas(pdf)
    out = out.with_columns(
        (pl.col("time").cast(pl.Int64) * 1000).cast(pl.Datetime("us", "Asia/Shanghai"))
        .dt.replace_time_zone(None).alias("datetime")
    ).drop("time")
    if period != "tick":
        out = out.filter(pl.col("close") > 0)
    return out.select(["datetime", *[c for c in out.columns if c != "datetime"]])


def last_saved_day(path: Path) -> str | None:
    if not path.exists():
        return None
    d = pl.scan_parquet(path).select(pl.col("datetime").max()).collect().item()
    return d.strftime("%Y%m%d") if d else None


def fetch_one(xtdata, code: str, period: str, path: Path, target: str) -> tuple[str, int]:
    """
    下载一只并合并进 parquet

    Returns
    -------
    (状态, 新增行数)；状态 skip / ok / empty
    """
    saved: str | None = last_saved_day(path)
    if saved and saved >= target:
        return "skip", 0

    # 已有数据的最后一天整天重下：上次可能是盘中下的，那天不完整
    start: str = saved or EARLIEST[period]
    xtdata.download_history_data(code, period=period, start_time=start, end_time=target)

    fields: list[str] = TICK_FIELDS if period == "tick" else BAR_FIELDS
    raw = xtdata.get_local_data(fields, [code], period=period, start_time=start,
                                end_time=target + "235959", dividend_type="none").get(code)
    if raw is None or raw.empty:
        return "empty", 0

    new: pl.DataFrame = to_frame(raw, period)
    if path.exists():
        old: pl.DataFrame = pl.read_parquet(path)
        cut: datetime = datetime.strptime(start, "%Y%m%d")
        merged: pl.DataFrame = pl.concat([old.filter(pl.col("datetime") < cut), new], how="vertical_relaxed")
    else:
        merged = new

    merged = merged.unique("datetime", keep="last").sort("datetime")
    tmp: Path = path.with_suffix(".tmp")
    merged.write_parquet(tmp, compression="zstd")
    tmp.replace(path)                                                 # 写完再替换，中途被打断不会留下坏文件
    return "ok", new.height


def main() -> None:
    global LOG_FILE
    args: argparse.Namespace = parse_args()
    out: Path = Path(args.out)
    (out / "log").mkdir(parents=True, exist_ok=True)
    LOG_FILE = out / "log" / f"minute_{datetime.now():%Y%m%d}.log"

    hh, mm = (int(x) for x in args.deadline.split(":"))
    now: datetime = datetime.now()
    deadline: datetime = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += timedelta(days=1)

    from xtquant import xtdata                                        # type: ignore
    xtdata.enable_hello = False

    target: str = target_day(xtdata)
    codes: list[str] = universe(xtdata)
    if args.limit:
        codes = codes[: args.limit]
    log(f"目标交易日 {target}，{len(codes)} 只（沪深A股+京市A股+{len(INDEXES)} 个指数），"
        f"周期 {args.periods}，截止 {deadline:%m-%d %H:%M}")

    for period in args.periods:
        folder: Path = out / period
        folder.mkdir(exist_ok=True)
        t0: float = time.time()
        counts: dict[str, int] = {"ok": 0, "skip": 0, "empty": 0, "fail": 0}
        rows: int = 0

        for i, code in enumerate(codes, 1):
            if datetime.now() >= deadline:
                log(f"[{period}] 到截止时间停止：完成 {counts['ok']}，跳过 {counts['skip']}，"
                    f"剩余 {len(codes) - i + 1} 只，下次接着下")
                return

            try:
                status, n = fetch_one(xtdata, code, period, folder / f"{to_vt_symbol(code)}.parquet", target)
            except Exception as e:                                    # noqa: BLE001
                status, n = "fail", 0
                log(f"[{period}] {code} 失败：{e}")
            counts[status] += 1
            rows += n

            if status != "skip" and (counts["ok"] + counts["empty"] + counts["fail"]) % 50 == 0 or i == len(codes):
                done: int = counts["ok"] + counts["empty"] + counts["fail"]
                avg: float = (time.time() - t0) / max(done, 1)
                left: int = len(codes) - i
                log(f"[{period}] {i}/{len(codes)}  新下 {counts['ok']} 空 {counts['empty']} 失败 {counts['fail']} "
                    f"跳过 {counts['skip']}  共 {rows:,} 行  平均 {avg:.1f}s/只  "
                    f"剩余约 {avg * left / 3600:.1f} 小时")

        log(f"[{period}] 完成：新下 {counts['ok']}，已是最新 {counts['skip']}，无数据 {counts['empty']}，"
            f"失败 {counts['fail']}，{rows:,} 行，用时 {(time.time() - t0) / 60:.0f} 分钟")

    log("全部周期完成")


if __name__ == "__main__":
    main()
