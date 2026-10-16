"""
日线清洗：把 tushare 各接口合成一张干净的日线宽表，并逐项检查数据质量

合并
----
    daily        不复权 OHLC、昨收、成交量（手→股）、成交额（千元→元）
    adj_factor   复权因子，缺失的在同一只股票内向前填充（并记数）
    daily_basic  换手率、股本、市值、估值
    stk_limit    涨跌停价
    suspend_d    停复牌
    namechange   按时点的 ST 状态（名称含 ST 或"退"，与 st_filter 一致）
    stock_basic  板块、上市/退市日期

另外派生：后复权价（×复权因子）、均价、上市天数、是否涨停/跌停、板块。

检查（不改数据，只打标记并汇总到报告，研究时自己决定怎么用）
------------------------------------------------------------
    dup          同一天同一只出现多次（保留最后一条）
    bad_ohlc     最低价 > 开/收 或最高价 < 开/收，或价格 ≤ 0
    bad_vwap     成交额/成交量得出的均价不在 [最低, 最高] 内（容差 1%）
    over_limit   涨跌幅超出涨跌停价（新股上市首日、无涨跌幅限制的日子除外）
    adj_ffill    复权因子是向前填充的
    preclose_gap 昨收与上一交易日收盘不同、复权因子却没变（可能漏了除权）
    qmt_diff     与 QMT 日线（不复权）收盘价差超过 0.5% 或成交量差超过 5%

输出
----
    <out>/daily/<年>.parquet          清洗后的日线（按年分文件）
    <out>/report/daily_quality.csv    逐年逐项的问题计数
    <out>/report/daily_issues.parquet 每条有问题的记录及其标记

用法：
    python clean_daily.py
    python clean_daily.py --start 2015
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

TOL_PRICE: float = 0.011            # 涨跌停价判断的容差（元），吸收四舍五入
FLAGS: list[str] = ["dup", "bad_ohlc", "bad_vwap", "over_limit", "adj_ffill", "preclose_gap", "qmt_diff"]


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="日线清洗")
    parser.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    parser.add_argument("--qmt-daily", default=r"D:\WorkSpace\alpha_lab\minute\1d")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2", help="namechange 没下完时用实验室的 ST 区间")
    parser.add_argument("--out", default=r"D:\WorkSpace\alpha_lab\clean")
    parser.add_argument("--start", type=int, default=1990)
    return parser.parse_args()


def load_by_date(base: Path, api: str, cols: list[str], start: int) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for year_dir in sorted((base / api).iterdir()):
        if not year_dir.is_dir() or int(year_dir.name) < start:
            continue
        for p in sorted(year_dir.glob("*.parquet")):
            d: pl.DataFrame = pl.read_parquet(p)
            if d.height:
                frames.append(d.select([c for c in cols if c in d.columns]))
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def to_vt(col: str = "ts_code") -> pl.Expr:
    ex = pl.col(col).str.slice(7)
    return (pl.col(col).str.slice(0, 6) + "."
            + pl.when(ex == "SH").then(pl.lit("SSE")).when(ex == "SZ").then(pl.lit("SZSE")).otherwise(pl.lit("BSE")))


def board_expr() -> pl.Expr:
    code, ex = pl.col("ts_code").str.slice(0, 6), pl.col("ts_code").str.slice(7)
    return (pl.when(ex == "BJ").then(pl.lit("bse"))
            .when(code.str.starts_with("688") | code.str.starts_with("689")).then(pl.lit("star"))
            .when(code.str.starts_with("30")).then(pl.lit("chinext"))
            .when(ex == "SH").then(pl.lit("sse_main")).otherwise(pl.lit("szse_main")))


def st_periods(base: Path, lab: str) -> tuple[pl.DataFrame, str]:
    """
    ST 区间（vt_symbol, start, end）：tushare namechange 与实验室 ST 区间取并集

    剔除 ST 是硬性条件，宁可多剔：2026-10-15 那次全量下载里 namechange 的 2023 年
    只拿到 5 条（tushare 当时返回了不完整的结果且不报错），单用它会漏掉上百只 ST。
    实验室的 ST 区间由每日任务维护、带与 QMT 的交叉核对；namechange 覆盖更早的年份。
    """
    from st_filter import load_st_periods
    parts: list[pl.DataFrame] = []
    sources: list[str] = []

    path: Path = base / "namechange" / "namechange.parquet"
    if path.exists():
        nc: pl.DataFrame = pl.read_parquet(path).filter(
            pl.col("name").str.contains("ST") | pl.col("name").str.contains("退"))
        parts.append(nc.select(
            to_vt().alias("vt_symbol"),
            pl.col("start_date").str.to_date("%Y%m%d").alias("start"),
            pl.col("end_date").str.to_date("%Y%m%d", strict=False).fill_null(pl.date(2099, 12, 31)).alias("end"),
        ))
        sources.append(f"namechange {parts[-1].height} 个区间")

    lab_p: pl.DataFrame = load_st_periods(lab)
    if lab_p.height:
        parts.append(lab_p.select("vt_symbol", pl.col("start").dt.date(), pl.col("end").dt.date()))
        sources.append(f"实验室 {lab_p.height} 个区间")

    if not parts:
        raise RuntimeError("没有任何 ST 数据：剔除 ST 是硬性条件，不能在没有 ST 数据时清洗")
    return pl.concat(parts).unique(), "并集（" + "、".join(sources) + "）"


def limit_pct_expr() -> pl.Expr:
    """
    没有 stk_limit 时按规则推涨跌幅：创业板 2020-08-24 起 20%，科创 20%，北交 30%，
    主板 ST 在 2026-07-06 之前 5%、之后与普通主板股一样 10%
    """
    from download_common import CHINEXT_20PCT_FROM, MAIN_ST_10PCT_FROM
    return (pl.when(pl.col("board") == "bse").then(0.30)
            .when(pl.col("board") == "star").then(0.20)
            .when((pl.col("board") == "chinext") & (pl.col("date") >= CHINEXT_20PCT_FROM)).then(0.20)
            .when(pl.col("board") == "chinext").then(0.10)
            .when(pl.col("is_st") & (pl.col("date") < MAIN_ST_10PCT_FROM)).then(0.05)
            .otherwise(0.10))


def main() -> None:
    args: argparse.Namespace = parse_args()
    base, out = Path(args.tushare), Path(args.out)
    (out / "daily").mkdir(parents=True, exist_ok=True)
    (out / "report").mkdir(parents=True, exist_ok=True)

    log("读取 tushare 日线")
    daily: pl.DataFrame = load_by_date(base, "daily", ["ts_code", "trade_date", "open", "high", "low", "close",
                                                      "pre_close", "vol", "amount"], args.start)
    n_raw: int = daily.height
    daily = daily.with_columns(pl.col("trade_date").str.to_date("%Y%m%d").alias("date"))
    dup: pl.DataFrame = daily.filter(pl.struct(["ts_code", "date"]).is_duplicated()).select(["ts_code", "date"]).unique()
    daily = daily.unique(["ts_code", "date"], keep="last")
    log(f"  {n_raw:,} 行，去重后 {daily.height:,} 行，{daily['date'].min()} ~ {daily['date'].max()}")

    adj = load_by_date(base, "adj_factor", ["ts_code", "trade_date", "adj_factor"], args.start)
    basic = load_by_date(base, "daily_basic", ["ts_code", "trade_date", "turnover_rate", "turnover_rate_f",
                                               "volume_ratio", "pe", "pe_ttm", "pb", "ps", "ps_ttm", "dv_ratio",
                                               "dv_ttm", "total_share", "float_share", "free_share", "total_mv",
                                               "circ_mv"], args.start)
    limit = load_by_date(base, "stk_limit", ["ts_code", "trade_date", "up_limit", "down_limit"], args.start)
    susp = load_by_date(base, "suspend_d", ["ts_code", "trade_date", "suspend_type"], args.start)
    sb: pl.DataFrame = pl.read_parquet(base / "stock_basic" / "stock_basic.parquet").select(
        ["ts_code", "name", "list_date", "delist_date", "list_status"])

    df = (daily.join(adj, on=["ts_code", "trade_date"], how="left")
          .join(basic, on=["ts_code", "trade_date"], how="left")
          .join(limit, on=["ts_code", "trade_date"], how="left")
          .join(susp.filter(pl.col("suspend_type") == "S").select(["ts_code", "trade_date"])
                .with_columns(pl.lit(True).alias("suspended")), on=["ts_code", "trade_date"], how="left")
          .join(sb, on="ts_code", how="left")
          .with_columns(to_vt().alias("vt_symbol"), board_expr().alias("board"),
                        pl.col("suspended").fill_null(False))
          .sort(["ts_code", "date"]))

    # 复权因子缺失：同一只股票内向前填充，并标记
    df = df.with_columns(pl.col("adj_factor").is_null().alias("adj_ffill")).with_columns(
        pl.col("adj_factor").forward_fill().over("ts_code"))

    # ST（按时点）
    periods, st_src = st_periods(base, args.lab)
    log(f"  ST 来源：{st_src}，{periods.height:,} 个区间")
    st_hit = (df.select(["vt_symbol", "date"]).join(periods, on="vt_symbol", how="inner")
              .filter((pl.col("date") >= pl.col("start")) & (pl.col("date") <= pl.col("end")))
              .select(["vt_symbol", "date"]).unique().with_columns(pl.lit(True).alias("is_st")))
    df = df.join(st_hit, on=["vt_symbol", "date"], how="left").with_columns(pl.col("is_st").fill_null(False))

    # 单位换算与派生
    df = df.with_columns(
        (pl.col("vol") * 100).alias("volume"),                       # 手 -> 股
        (pl.col("amount") * 1000).alias("amount"),                   # 千元 -> 元
    ).with_columns(
        pl.when(pl.col("volume") > 0).then(pl.col("amount") / pl.col("volume")).alias("vwap"),
        *[(pl.col(c) * pl.col("adj_factor")).alias(f"{c}_hfq") for c in ("open", "high", "low", "close")],
        ((pl.col("date") - pl.col("list_date").str.to_date("%Y%m%d", strict=False)).dt.total_days()).alias("list_days"),
        pl.col("adj_factor").shift(1).over("ts_code").alias("_adj_prev"),
        pl.col("close").shift(1).over("ts_code").alias("_close_prev"),
    ).drop("vol")

    up: pl.Expr = pl.coalesce(pl.col("up_limit"), (pl.col("pre_close") * (1 + limit_pct_expr())).round(2))
    down: pl.Expr = pl.coalesce(pl.col("down_limit"), (pl.col("pre_close") * (1 - limit_pct_expr())).round(2))
    # 无涨跌幅限制：上市首日（主板/创业板注册制后前 5 日、科创前 5 日也无限制，统一放宽到上市 5 天内）；
    # 1996-12-16 之前 A 股没有涨跌幅限制
    no_limit: pl.Expr = (pl.col("list_days").fill_null(9999) < 7) | (pl.col("date") < pl.date(1996, 12, 16))
    df = df.with_columns(up.alias("up_limit"), down.alias("down_limit")).with_columns(
        (pl.col("close") >= pl.col("up_limit") - TOL_PRICE).alias("is_limit_up"),
        (pl.col("close") <= pl.col("down_limit") + TOL_PRICE).alias("is_limit_down"),
        ((pl.col("low") > pl.min_horizontal("open", "close")) | (pl.col("high") < pl.max_horizontal("open", "close"))
         | (pl.min_horizontal("open", "high", "low", "close") <= 0)).alias("bad_ohlc"),
        (pl.col("vwap").is_not_null() & ((pl.col("vwap") < pl.col("low") * 0.99)
                                         | (pl.col("vwap") > pl.col("high") * 1.01))).alias("bad_vwap"),
        (~no_limit & ((pl.col("high") > pl.col("up_limit") + TOL_PRICE)
                      | (pl.col("low") < pl.col("down_limit") - TOL_PRICE))).fill_null(False).alias("over_limit"),
        (pl.col("_close_prev").is_not_null() & ((pl.col("pre_close") - pl.col("_close_prev")).abs() > 0.005)
          & ((pl.col("adj_factor") - pl.col("_adj_prev")).abs() < 1e-9)).fill_null(False).alias("preclose_gap"),
    ).drop(["_adj_prev", "_close_prev"])

    dup_keys = dup.with_columns(pl.lit(True).alias("dup"))
    df = df.join(dup_keys, on=["ts_code", "date"], how="left").with_columns(pl.col("dup").fill_null(False))

    # 与 QMT 日线交叉核对（QMT 日线下完才有）
    qmt_dir: Path = Path(args.qmt_daily)
    qmt_files: list[Path] = sorted(qmt_dir.glob("*.parquet")) if qmt_dir.exists() else []
    if qmt_files:
        q: pl.DataFrame = pl.concat([
            pl.read_parquet(p, columns=["datetime", "close", "volume"]).with_columns(pl.lit(p.stem).alias("vt_symbol"))
            for p in qmt_files], how="vertical_relaxed").select(
            "vt_symbol", pl.col("datetime").dt.date().alias("date"),
            pl.col("close").alias("qmt_close"), (pl.col("volume") * 100).alias("qmt_volume"))
        df = df.join(q, on=["vt_symbol", "date"], how="left").with_columns(
            (pl.col("qmt_close").is_not_null()
             & (((pl.col("qmt_close") / pl.col("close") - 1).abs() > 0.005)
                | ((pl.col("qmt_volume") / pl.col("volume") - 1).abs() > 0.05))).fill_null(False).alias("qmt_diff"))
        log(f"  QMT 日线核对：{len(qmt_files)} 只，可比 {df['qmt_close'].is_not_null().sum():,} 行")
    else:
        df = df.with_columns(pl.lit(False).alias("qmt_diff"))
        log("  QMT 日线还没下载，跳过交叉核对")

    # 写出
    df = df.with_columns(pl.col("date").dt.year().alias("year"))
    for (year,), g in df.group_by("year", maintain_order=True):
        g.drop("year").write_parquet(out / "daily" / f"{year}.parquet", compression="zstd")

    issues = df.filter(pl.any_horizontal(FLAGS))
    issues.select(["date", "vt_symbol", "name", "open", "high", "low", "close", "pre_close", "volume", "amount",
                   "adj_factor", "up_limit", "down_limit", *FLAGS]).write_parquet(out / "report" / "daily_issues.parquet")
    report = df.group_by("year").agg(pl.len().alias("rows"), pl.col("vt_symbol").n_unique().alias("stocks"),
                                     pl.col("is_st").sum().alias("st_rows"), pl.col("suspended").sum().alias("suspended"),
                                     *[pl.col(f).sum().alias(f) for f in FLAGS]).sort("year")
    report.write_csv(out / "report" / "daily_quality.csv")

    log(f"清洗完成：{df.height:,} 行，{df['vt_symbol'].n_unique()} 只，{df['date'].n_unique()} 个交易日")
    with pl.Config(tbl_rows=50, tbl_width_chars=200, tbl_hide_dataframe_shape=True):
        print(report)
        print(report.select(FLAGS).sum())


if __name__ == "__main__":
    main()
