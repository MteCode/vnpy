"""
分钟线清洗：QMT 原始分钟线 -> 干净的分钟线，并与日线逐日核对

规则
----
1. 同一时刻多条只留最后一条
2. 只保留交易时段的 bar（1m：09:30 集合竞价 + 09:31~11:30 + 13:01~15:00，共 241 根；
   5m：09:35~11:30 + 13:05~15:00，共 48 根），其余时刻剔除并计数
3. 整天停牌的日子剔除：QMT 照样给 241 根价格不变、成交量为零的 bar
4. 不完整的交易日整天剔除：QMT 本地缓存的第一天常常只有几十根（从下载那一刻起才有），
   拿它算日内特征会错。bar 数少于标准根数的日子都算不完整
5. OHLC 自相矛盾（最低 > 开/收、最高 < 开/收、价格 ≤ 0）的 bar 打标记
6. 与 tushare 不复权日线逐日核对：分钟成交量之和、最后一根收盘、最高、最低。
   对不上的日子打标记（不删除），汇总进报告
7. 成交量统一换成"股"（QMT 股票分钟线为"手"）

零成交量的 bar 保留：冷门股盘中常见，深市收盘集合竞价期间（14:57~14:59）也是零。

输出
----
    <out>/minute_<周期>/<vt_symbol>.parquet
    <out>/report/minute_<周期>_days.parquet     逐只逐日：根数、各项核对差异、标记
    <out>/report/minute_<周期>_summary.csv      汇总

用法：
    python clean_minute.py --period 1m
    python clean_minute.py --period 5m --workers 6
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))


def session_times(period: str) -> list[str]:
    """标准的 bar 结束时刻"""
    step: int = 1 if period == "1m" else 5
    out: list[str] = ["09:30"] if period == "1m" else []
    for start, end in ((time(9, 30), time(11, 30)), (time(13, 0), time(15, 0))):
        m: int = start.hour * 60 + start.minute + step
        while m <= end.hour * 60 + end.minute:
            out.append(f"{m // 60:02d}:{m % 60:02d}")
            m += step
    return out


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def clean_one(path: Path, period: str, daily: pl.DataFrame, out_dir: Path) -> pl.DataFrame:
    """清洗一只股票，返回逐日核对表"""
    times: list[str] = session_times(period)
    full: int = len(times)

    raw: pl.DataFrame = pl.read_parquet(path)
    n_raw: int = raw.height
    df: pl.DataFrame = raw.unique("datetime", keep="last").sort("datetime").with_columns(
        pl.col("datetime").dt.strftime("%H:%M").alias("_t"),
        pl.col("datetime").dt.date().alias("date"),
        (pl.col("volume") * 100).alias("volume"),                   # 手 -> 股
    )
    n_dup: int = n_raw - df.height
    in_session: pl.Expr = pl.col("_t").is_in(times)
    n_off: int = df.filter(~in_session).height
    df = df.filter(in_session)

    df = df.with_columns(
        ((pl.col("low") > pl.min_horizontal("open", "close")) | (pl.col("high") < pl.max_horizontal("open", "close"))
         | (pl.min_horizontal("open", "high", "low", "close") <= 0)).alias("bad_ohlc"),
    )

    vt: str = path.stem
    days: pl.DataFrame = df.group_by("date").agg(
        pl.len().alias("bars"),
        pl.col("volume").sum().alias("m_volume"),
        pl.col("amount").sum().alias("m_amount"),
        pl.col("close").last().alias("m_close"),
        pl.col("high").max().alias("m_high"),
        pl.col("low").min().alias("m_low"),
        pl.col("bad_ohlc").sum().alias("bad_ohlc_bars"),
    ).with_columns(pl.lit(vt).alias("vt_symbol"), (pl.col("bars") < full).alias("partial"),
                   # 整天停牌：QMT 照样给出 241 根价格不变、成交量为零的 bar，留着会被当成可交易的日子
                   (pl.col("m_volume") == 0).alias("suspended"))

    days = days.join(daily.filter(pl.col("vt_symbol") == vt).drop("vt_symbol"), on="date", how="left").with_columns(
        (pl.col("m_volume") / pl.col("d_volume") - 1).alias("vol_diff"),
        (pl.col("m_close") - pl.col("d_close")).alias("close_diff"),
        (pl.col("m_high") - pl.col("d_high")).alias("high_diff"),
        (pl.col("m_low") - pl.col("d_low")).alias("low_diff"),
    ).with_columns(
        pl.col("d_close").is_null().alias("no_daily"),
        (pl.col("d_close").is_not_null() & ~pl.col("partial") & ~pl.col("suspended")
         & ((pl.col("vol_diff").abs() > 0.01) | (pl.col("close_diff").abs() > 0.005)
            | (pl.col("high_diff").abs() > 0.005) | (pl.col("low_diff").abs() > 0.005))).alias("mismatch"),
    )

    bad_days: pl.Series = days.filter(pl.col("partial") | pl.col("suspended"))["date"]
    clean: pl.DataFrame = df.filter(~pl.col("date").is_in(bad_days.implode())).drop(["_t", "date"])
    tmp: Path = out_dir / f"{vt}.tmp"
    clean.write_parquet(tmp, compression="zstd")
    tmp.replace(out_dir / f"{vt}.parquet")

    return days.with_columns(pl.lit(n_dup).alias("dup_rows"), pl.lit(n_off).alias("off_session_rows"))


def load_daily(tushare: Path, years: list[str]) -> pl.DataFrame:
    """tushare 不复权日线（核对用）：成交量换成股"""
    frames: list[pl.DataFrame] = []
    for y in years:
        for p in sorted((tushare / "daily" / y).glob("*.parquet")):
            d: pl.DataFrame = pl.read_parquet(p)
            if d.height:
                frames.append(d.select(["ts_code", "trade_date", "close", "high", "low", "vol"]))
    df: pl.DataFrame = pl.concat(frames)
    ex = pl.col("ts_code").str.slice(7)
    return df.select(
        (pl.col("ts_code").str.slice(0, 6) + "." + pl.when(ex == "SH").then(pl.lit("SSE"))
         .when(ex == "SZ").then(pl.lit("SZSE")).otherwise(pl.lit("BSE"))).alias("vt_symbol"),
        pl.col("trade_date").str.to_date("%Y%m%d").alias("date"),
        pl.col("close").alias("d_close"), pl.col("high").alias("d_high"), pl.col("low").alias("d_low"),
        (pl.col("vol") * 100).alias("d_volume"),
    )


def work(args: tuple) -> pl.DataFrame | None:
    path, period, daily_path, out_dir = args
    daily: pl.DataFrame = pl.read_parquet(daily_path)
    try:
        return clean_one(Path(path), period, daily, Path(out_dir))
    except Exception as e:                                            # noqa: BLE001
        print(f"  {Path(path).stem} 失败：{e}", flush=True)
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分钟线清洗")
    parser.add_argument("--period", default="1m", choices=["1m", "5m"])
    parser.add_argument("--src", default=r"D:\WorkSpace\alpha_lab\minute")
    parser.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    parser.add_argument("--out", default=r"D:\WorkSpace\alpha_lab\clean")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="只清洗前 N 只，试跑用")
    return parser.parse_args()


def main() -> None:
    args: argparse.Namespace = parse_args()
    src: Path = Path(args.src) / args.period
    out_dir: Path = Path(args.out) / f"minute_{args.period}"
    report_dir: Path = Path(args.out) / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    files: list[Path] = sorted(src.glob("*.parquet"))
    if args.limit:
        files = files[: args.limit]
    log(f"{args.period}：{len(files)} 只，标准每天 {len(session_times(args.period))} 根")

    # 核对用的日线：分钟线覆盖的年份
    first: datetime = min(pl.scan_parquet(f).select(pl.col("datetime").min()).collect().item() for f in files[:50])
    years: list[str] = [str(y) for y in range(first.year, datetime.now().year + 1)]
    daily: pl.DataFrame = load_daily(Path(args.tushare), years)
    daily_path: Path = report_dir / f"_daily_ref_{args.period}.parquet"
    daily.write_parquet(daily_path)

    jobs = [(str(f), args.period, str(daily_path), str(out_dir)) for f in files]
    results: list[pl.DataFrame] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, r in enumerate(pool.map(work, jobs, chunksize=8), 1):
            if r is not None:
                results.append(r)
            if i % 500 == 0:
                log(f"  {i}/{len(files)}")

    days: pl.DataFrame = pl.concat(results, how="diagonal_relaxed")
    days.write_parquet(report_dir / f"minute_{args.period}_days.parquet")
    daily_path.unlink()

    full: pl.DataFrame = days.filter(~pl.col("partial") & ~pl.col("suspended"))
    summary: dict = {
        "stocks": days["vt_symbol"].n_unique(),
        "stock_days": days.height,
        "partial_days_dropped": int(days["partial"].sum()),
        "suspended_days_dropped": int((days["suspended"] & ~days["partial"]).sum()),
        "dup_rows": int(days.group_by("vt_symbol").agg(pl.col("dup_rows").first())["dup_rows"].sum()),
        "off_session_rows": int(days.group_by("vt_symbol").agg(pl.col("off_session_rows").first())["off_session_rows"].sum()),
        "bad_ohlc_bars": int(days["bad_ohlc_bars"].sum()),
        "no_daily_days": int(full["no_daily"].sum()),
        "mismatch_days": int(full["mismatch"].sum()),
        "mismatch_rate": float(full["mismatch"].mean()) if full.height else 0.0,
        "vol_diff_p99": float(full["vol_diff"].abs().quantile(0.99)) if full.height else 0.0,
    }
    pl.DataFrame([summary]).write_csv(report_dir / f"minute_{args.period}_summary.csv")

    log("清洗完成：")
    for k, v in summary.items():
        print(f"    {k:22s} {v:,.4f}" if isinstance(v, float) else f"    {k:22s} {v:,}")
    worst: pl.DataFrame = full.filter(pl.col("mismatch")).sort(pl.col("vol_diff").abs(), descending=True)
    if worst.height:
        with pl.Config(tbl_rows=10, tbl_width_chars=180, tbl_hide_dataframe_shape=True):
            print(worst.select(["vt_symbol", "date", "bars", "m_volume", "d_volume", "vol_diff", "close_diff",
                                "high_diff", "low_diff"]).head(10))


if __name__ == "__main__":
    main()
