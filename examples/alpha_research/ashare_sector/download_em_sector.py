"""
东方财富板块、涨停池、人气榜下载（板块龙头研究用）

在独立环境里运行（akshare 依赖多，不装进 vnpy 的 .venv）：
    D:\\WorkSpace\\.venv_akshare\\Scripts\\python.exe download_em_sector.py

为什么要每天跑
--------------
- 概念、行业的成分东财只给"今天的名单"，没有纳入日期。拿今天的名单回测过去是未来函数
  （股票常常是先涨起来、后被归进热门概念）。每天存一份，攒下来才是时点数据。
- 涨停池、炸板池、跌停池、强势股池、昨日涨停池只能查到最近约 14 个交易日
  （2026-11-11 实测最早到 10-23），隔两周不跑就永久缺一段。
- 人气榜每只股票只有最近一年的每日排名，每周拉一次整表，攒下来超过一年。
板块指数日线东财保留全部历史：第一次整段下，以后只补最近 20 天。

tushare 本账号没有同花顺/东财/通达信/开盘啦概念、涨停榜、热榜接口的权限（2026-11-11 逐个实测），
所以用东财网页接口（akshare 封装）。

时点约定
--------
快照文件名是下载当天的日期，taken_at 列是下载时刻。收盘后下载的快照，只能用于下一个交易日
及以后的决策（盘后选股可以用当天收盘后的快照）。

输出 <out>/
    em_pool/<zt|zb|dt|strong|prev>/<交易日>.parquet   涨停/炸板/跌停/强势股/昨日涨停池
    em_board/<concept|industry>/list/<下载日>.parquet  板块列表（当天涨跌、领涨股）
    em_board/<concept|industry>/cons/<下载日>.parquet  板块成分：board_code board_name vt_symbol name
    em_board/<concept|industry>/hist/<BK代码>.parquet  板块指数日线
    em_hot/top/<下载日>.parquet                        人气榜前 100
    em_hot/rank/<下载日>.parquet                       每只股票近一年每日人气排名（每周一次）
    log/em_<下载日>.log

用法：
    python download_em_sector.py                     # 每天收盘后
    python download_em_sector.py --only pool board   # 只跑部分
    python download_em_sector.py --hot-rank          # 不管上次是哪天，强制拉人气排名
"""

import argparse
import os
import sys
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

os.environ.setdefault("TQDM_DISABLE", "1")         # akshare 的进度条会刷满日志

POOLS: dict[str, str] = {
    "zt": "stock_zt_pool_em", "zb": "stock_zt_pool_zbgc_em", "dt": "stock_zt_pool_dtgc_em",
    "strong": "stock_zt_pool_strong_em", "prev": "stock_zt_pool_previous_em",
}
POOL_LOOKBACK_DAYS: int = 35            # 自然日；akshare 限最近 30 个交易日，东财实际只给约 14 个，再早的返回空
POOL_REFETCH: int = 2                   # 最近几个交易日每次都重拉
BOARD_KINDS: dict[str, tuple[str, str, str]] = {
    "concept": ("stock_board_concept_name_em", "stock_board_concept_cons_em", "stock_board_concept_hist_em"),
    "industry": ("stock_board_industry_name_em", "stock_board_industry_cons_em", "stock_board_industry_hist_em"),
}
HIST_COLUMNS: dict[str, str] = {
    "日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low", "涨跌幅": "pct_chg",
    "涨跌额": "change", "成交量": "volume", "成交额": "amount", "振幅": "amplitude", "换手率": "turnover",
}
HIST_REFETCH_DAYS: int = 20
HOT_RANK_EVERY_DAYS: int = 6
PAUSE: float = 0.15                     # 每次请求之间停一下，免得被东财限流（akshare 翻页时自己还会停 0.5~1.5 秒）
LOCK_HOURS: float = 3.0
STEPS: list[str] = ["pool", "board", "hot"]

LOG_FILE: Path | None = None


def log(msg: str) -> None:
    line: str = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    print(line, flush=True)
    if LOG_FILE:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def to_vt(code: object) -> str:
    """东财 6 位代码 -> vnpy 代码；不认识的返回空串。人气榜的代码带 SH / SZ / BJ 前缀，先去掉"""
    c: str = str(code).strip().upper()
    if c[:2] in ("SH", "SZ", "BJ"):
        c = c[2:]
    c = c.zfill(6)
    if c.startswith(("60", "68", "90")):
        return c + ".SSE"
    if c.startswith(("00", "30", "20")):
        return c + ".SZSE"
    if c.startswith(("92", "8", "4")):
        return c + ".BSE"
    return ""


def pool_available(frames: dict[str, pl.DataFrame]) -> bool:
    """东财查不到的日子五个池都是空的；涨停池和强势股池同时为空才算没有数据（跌停池空很常见）"""
    return frames["zt"].height > 0 or frames["strong"].height > 0


def closed_trading_days(cal_path: Path, now: datetime) -> list[date]:
    """已收盘的交易日（上交所日历）。当天 15:30 以前不算"""
    cal = pl.read_parquet(cal_path).filter((pl.col("exchange") == "SSE") & (pl.col("is_open").cast(pl.Int64) == 1))
    days: list[date] = sorted(datetime.strptime(str(d), "%Y%m%d").date() for d in cal["cal_date"].to_list())
    cutoff: date = now.date() if now.strftime("%H%M") >= "1530" else now.date() - timedelta(days=1)
    return [d for d in days if d <= cutoff]


def to_polars(df) -> pl.DataFrame:                                    # noqa: ANN001  pandas.DataFrame
    if df is None or len(df) == 0:
        return pl.DataFrame()
    obj: dict = {c: "string" for c in df.columns if df[c].dtype == object}
    return pl.from_pandas(df.astype(obj))


def save(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path = path.with_suffix(".tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(path)


def call(fn: Callable, *a, tries: int = 4, **kw) -> pl.DataFrame:
    """调一次接口，网络错误重试；返回 polars 表"""
    for attempt in range(tries):
        time.sleep(PAUSE)
        try:
            return to_polars(fn(*a, **kw))
        except Exception as e:                                        # noqa: BLE001
            if "只能获取最近" in str(e):                                # 超出东财的查询窗口，不是网络问题
                return pl.DataFrame()
            if attempt == tries - 1:
                raise
            log(f"    {getattr(fn, '__name__', fn)} {a} {kw} 出错，{3 * (attempt + 1)} 秒后重试：{str(e)[:80]}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def patient(fn: Callable, waits: tuple[int, ...] = (300, 600, 900)):   # noqa: ANN201
    """
    东财行情服务器限流（Push2RateLimitError）一般 5 分钟后恢复，几秒后重试没有用：等 5、10、15 分钟各再试一次。
    2026-11-12、11-13 两天 17:30 的板块列表都是这样失败的，当天的概念成分快照就缺了。
    """
    for wait in (*waits, None):
        try:
            return fn()
        except Exception as e:                                        # noqa: BLE001
            if wait is None or "RateLimit" not in type(e).__name__:
                raise
            log(f"    东财限流，{wait // 60} 分钟后再试")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def unique_codes(df: pl.DataFrame, key: str = "代码") -> bool:
    return df.is_empty() or key not in df.columns or df[key].n_unique() == df.height


def call_unique(fn: Callable, key: str = "代码", tries: int = 6, **kw) -> pl.DataFrame:
    """
    东财偶尔返回错位的表：同一代码出现两次，其中一行的数字是别的股票的，还会漏掉几只。
    2026-11-11 实测同一请求时好时坏（11-05 涨停池一次 84 行只有 53 只，再拉一次 84 只全对），
    所以有重复代码就重拉，一直不干净就报错（这次不存，下次再拉）。
    """
    for attempt in range(tries):
        df = call(fn, **kw)
        if unique_codes(df, key):
            return df
        time.sleep(1 + attempt)
    raise RuntimeError(f"{getattr(fn, '__name__', fn)} {kw} 连续 {tries} 次都有重复代码（东财数据错位）")


def add_vt(df: pl.DataFrame, col: str = "代码") -> pl.DataFrame:
    if df.is_empty() or col not in df.columns:
        return df
    return df.with_columns(pl.col(col).map_elements(to_vt, return_dtype=pl.Utf8).alias("vt_symbol"))


# ----------------------------------------------------------------------
def step_pool(ak, out: Path, days: list[date]) -> str:               # noqa: ANN001
    recent: list[date] = [d for d in days if d >= days[-1] - timedelta(days=POOL_LOOKBACK_DAYS)]
    saved: int = 0
    missing: list[str] = []
    for d in recent:
        ds: str = d.strftime("%Y%m%d")
        paths: dict[str, Path] = {k: out / "em_pool" / k / f"{ds}.parquet" for k in POOLS}
        if all(p.exists() and unique_codes(pl.read_parquet(p)) for p in paths.values()) and d < days[-POOL_REFETCH]:
            continue
        try:
            frames: dict[str, pl.DataFrame] = {k: add_vt(call_unique(getattr(ak, fn), date=ds)) for k, fn in POOLS.items()}
        except RuntimeError as e:
            log(f"  警告：涨停池 {ds} 没存：{e}")
            continue
        if not pool_available(frames):
            missing.append(ds)
            continue
        for k, df in frames.items():
            save(df.with_columns(pl.lit(d).alias("date")) if df.height else df, paths[k])
        saved += 1
        log(f"  涨停池 {ds}：" + "，".join(f"{k} {frames[k].height}" for k in POOLS))
    have: list[str] = sorted(p.stem for p in (out / "em_pool" / "zt").glob("*.parquet"))
    gaps: list[str] = [d.strftime("%Y%m%d") for d in days if have and have[0] <= d.strftime("%Y%m%d") and d.strftime("%Y%m%d") not in have]
    if gaps:
        log(f"  警告：涨停池中间缺 {len(gaps)} 个交易日（东财已查不到）：{gaps[:10]}")
    msg: str = f"本次存 {saved} 天，已有 {len(have)} 天（{have[0] if have else '-'} ~ {have[-1] if have else '-'}）"
    if missing:
        msg += f"；东财查不到 {len(missing)} 天（{missing[0]} ~ {missing[-1]}，超出约两周的窗口）"
    return msg


def step_board(ak, out: Path, today: str, taken_at: datetime) -> str:  # noqa: ANN001
    msgs: list[str] = []
    for kind, (name_fn, cons_fn, hist_fn) in BOARD_KINDS.items():
        base: Path = out / "em_board" / kind
        list_fn: Callable = getattr(ak, name_fn)
        boards: pl.DataFrame = patient(lambda: call_unique(list_fn, key="板块代码"))        # noqa: B023  当场就调用
        if boards.is_empty():
            raise RuntimeError(f"{kind} 板块列表是空的")
        save(boards.with_columns(pl.lit(taken_at).alias("taken_at")), base / "list" / f"{today}.parquet")
        codes: list[tuple[str, str]] = list(zip(boards["板块代码"].to_list(), boards["板块名称"].to_list(), strict=True))

        # 成分快照：一个板块失败就整份标为不完整，免得以后当成"那天被剔除"
        parts: list[pl.DataFrame] = []
        failed: list[str] = []
        for i, (code, name) in enumerate(codes, 1):
            if i % 100 == 0:
                log(f"    {kind} 成分 {i}/{len(codes)}")
            try:
                cons = call_unique(getattr(ak, cons_fn), symbol=code)
            except Exception as e:                                    # noqa: BLE001
                failed.append(f"{code}{name}:{str(e)[:40]}")
                continue
            if cons.height:
                parts.append(add_vt(cons).select(
                    pl.lit(code).alias("board_code"), pl.lit(name).alias("board_name"),
                    "vt_symbol", pl.col("代码").alias("code"), pl.col("名称").alias("name")))
        snap = pl.concat(parts) if parts else pl.DataFrame()
        snap = snap.with_columns(pl.lit(taken_at).alias("taken_at"))
        name_out: str = f"{today}.parquet" if not failed else f"{today}.partial.parquet"
        save(snap, base / "cons" / name_out)
        if failed:
            log(f"  警告：{kind} 成分有 {len(failed)} 个板块没拿到，存为 {name_out}：{failed[:5]}")

        # 指数日线：已有的只补最近 HIST_REFETCH_DAYS 天
        hist_new: int = 0
        hist_failed: list[str] = []
        for code, _name in codes:
            path: Path = base / "hist" / f"{code}.parquet"
            old: pl.DataFrame = pl.read_parquet(path) if path.exists() else pl.DataFrame()
            start: str = "19900101" if old.is_empty() else (old["date"].max() - timedelta(days=HIST_REFETCH_DAYS)).strftime("%Y%m%d")
            kw: dict = {"symbol": code, "start_date": start, "end_date": "20500101", "adjust": ""}
            kw["period"] = "daily" if kind == "concept" else "日k"
            try:
                df = call(getattr(ak, hist_fn), **kw)
            except Exception as e:                                    # noqa: BLE001
                hist_failed.append(f"{code}:{str(e)[:40]}")
                continue
            if df.is_empty():
                continue
            df = df.rename({k: v for k, v in HIST_COLUMNS.items() if k in df.columns}).with_columns(
                pl.col("date").str.to_date(), pl.lit(code).alias("board_code"))
            if not old.is_empty():
                df = pl.concat([old.filter(pl.col("date") < df["date"].min()), df], how="diagonal_relaxed")
            save(df.sort("date"), path)
            hist_new += 1
        if hist_failed:
            log(f"  警告：{kind} 指数日线 {len(hist_failed)} 个没拿到：{hist_failed[:5]}")
        msgs.append(f"{kind} {len(codes)} 个板块，成分 {snap.height} 条（{snap['vt_symbol'].n_unique() if snap.height else 0} 只股票），"
                    f"指数日线更新 {hist_new} 个")
        log(f"  {msgs[-1]}")
    return "；".join(msgs)


def step_hot(ak, out: Path, today: str, taken_at: datetime, stock_basic: Path, force: bool) -> str:  # noqa: ANN001
    top = add_vt(call_unique(ak.stock_hot_rank_em))
    save(top.with_columns(pl.lit(taken_at).alias("taken_at")), out / "em_hot" / "top" / f"{today}.parquet")
    msg: str = f"人气榜前 {top.height}"

    rank_dir: Path = out / "em_hot" / "rank"
    done: list[str] = sorted(p.stem for p in rank_dir.glob("*.parquet"))
    if done and not force and datetime.strptime(done[-1], "%Y%m%d") > taken_at - timedelta(days=HOT_RANK_EVERY_DAYS):
        return msg + f"；人气排名上次 {done[-1]}，不到 {HOT_RANK_EVERY_DAYS} 天不重拉"

    basic = pl.read_parquet(stock_basic).filter(pl.col("list_status") == "L")
    codes: list[str] = [c for c in basic["ts_code"].to_list() if c.endswith((".SH", ".SZ"))]
    parts: list[pl.DataFrame] = []
    failed: list[str] = []
    for i, ts_code in enumerate(codes, 1):
        symbol, market = ts_code.split(".")
        try:
            df = call(ak.stock_hot_rank_detail_em, symbol=market + symbol, tries=3)
        except Exception as e:                                        # noqa: BLE001
            failed.append(f"{ts_code}:{str(e)[:30]}")
            continue
        if df.height:
            parts.append(df.select(
                pl.col("时间").cast(pl.Utf8).str.slice(0, 10).str.to_date().alias("date"),
                pl.lit(to_vt(symbol)).alias("vt_symbol"),
                pl.col("排名").cast(pl.Int64).alias("rank"),
                pl.col("新晋粉丝").cast(pl.Float64).alias("new_fans"),
                pl.col("铁杆粉丝").cast(pl.Float64).alias("core_fans")))
        if i % 500 == 0:
            log(f"    人气排名 {i}/{len(codes)}")
    table = pl.concat(parts) if parts else pl.DataFrame()
    name_out: str = f"{today}.parquet" if len(failed) <= len(codes) * 0.01 else f"{today}.partial.parquet"
    save(table, rank_dir / name_out)
    if failed:
        log(f"  警告：人气排名 {len(failed)} 只没拿到：{failed[:5]}")
    span: str = f"{table['date'].min()} ~ {table['date'].max()}" if table.height else "-"
    return msg + f"；人气排名 {len(codes)} 只，{table.height} 条（{span}），存为 {name_out}"


def main() -> int:
    global LOG_FILE
    p = argparse.ArgumentParser(description="东方财富板块、涨停池、人气榜下载")
    p.add_argument("--out", default=r"D:\WorkSpace\alpha_lab\sector")
    p.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    p.add_argument("--only", nargs="*", default=STEPS, choices=STEPS)
    p.add_argument("--hot-rank", action="store_true", help="强制拉全市场人气排名")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    out = Path(args.out)
    (out / "log").mkdir(parents=True, exist_ok=True)
    now: datetime = datetime.now()
    today: str = now.strftime("%Y%m%d")
    LOG_FILE = out / "log" / f"em_{today}.log"

    import warnings
    warnings.simplefilter("ignore")
    import akshare as ak                                              # type: ignore

    # 上一次还没跑完（第一次下人气排名、板块成分要一个小时左右）就不再开一个
    lock: Path = out / "log" / "em.lock"
    if lock.exists() and time.time() - lock.stat().st_mtime < LOCK_HOURS * 3600:
        log(f"上一次 {datetime.fromtimestamp(lock.stat().st_mtime):%m-%d %H:%M} 开始的下载还没结束（{lock}），这次不跑")
        return 0
    lock.write_text(str(os.getpid()))
    try:
        return run_steps(ak, args, out, now, today)
    finally:
        lock.unlink(missing_ok=True)


def run_steps(ak, args: argparse.Namespace, out: Path, now: datetime, today: str) -> int:   # noqa: ANN001
    days: list[date] = closed_trading_days(Path(args.tushare) / "trade_cal" / "trade_cal.parquet", now)
    log(f"开始：{args.only}，最近已收盘交易日 {days[-1]}，akshare {ak.__version__}")
    failed: list[str] = []
    for step in args.only:
        t0 = time.time()
        try:
            if step == "pool":
                msg = step_pool(ak, out, days)
            elif step == "board":
                msg = step_board(ak, out, today, now)
            else:
                msg = step_hot(ak, out, today, now, Path(args.tushare) / "stock_basic" / "stock_basic.parquet", args.hot_rank)
            log(f"{step}：{msg}（{(time.time() - t0) / 60:.1f} 分钟）")
        except Exception as e:                                        # noqa: BLE001
            failed.append(step)
            log(f"{step}：失败 {type(e).__name__}: {e}")
    log("结束" + (f"，失败 {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
