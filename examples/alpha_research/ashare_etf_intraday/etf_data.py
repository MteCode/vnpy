"""
T+0 ETF 的 5 分钟线和每日可交易名单

数据：alpha_lab/minute_etf_cb/5m/<vt_symbol>.parquet（QMT 下载，不复权，datetime 是 bar 结束时刻，volume 为手，amount 为元）。
QMT 5 分钟线只留一年，第一天是半天（从 14:50 开始），去掉。

T+0 的 ETF：tushare fund_basic 场内基金里
  - 名称带 QDII 的跨境 ETF
  - 黄金、商品期货 ETF（fund_type = 其他）
  - 债券 ETF（fund_type = 债券型）
不含货币 ETF。港股通 ETF（名称没有 QDII 的）没把握是不是 T+0，不放进来。

每天能不能做（全部只用前一天及以前的数据，开盘前就知道）：
  - 前 20 个交易日平均成交额 >= MIN_AMOUNT
  - 前 20 个交易日日内振幅（最高/最低 - 1）中位数 >= MIN_RANGE（振幅太小的债券 ETF 不做）
  - 前一天收盘价 >= MIN_PRICE：最小价位 0.001 元，价格 1 元时一跳就是 10bp
"""

from datetime import date
from pathlib import Path

import polars as pl

LAB: Path = Path(r"D:\WorkSpace\alpha_lab")
BARS_DIR: Path = LAB / "minute_etf_cb" / "5m"
OUT_DIR: Path = LAB / "etf_intraday"

TICK: float = 0.001
LIMIT_PCT: float = 0.10
MIN_AMOUNT: float = 5e7
MIN_RANGE: float = 0.006
MIN_PRICE: float = 1.0
LOOKBACK: int = 20


def t0_etfs() -> pl.DataFrame:
    """vt_symbol、name、group（qdii / gold / commodity / bond）"""
    fb = pl.read_parquet(LAB / "tushare" / "fund_basic" / "fund_basic.parquet").filter(pl.col("market") == "E")
    fb = fb.filter(pl.col("ts_code").str.slice(0, 2).is_in(["51", "56", "58", "15"]))
    group = (
        pl.when(pl.col("name").str.contains("QDII")).then(pl.lit("qdii"))
        .when(pl.col("invest_type").fill_null("").str.contains("黄金")).then(pl.lit("gold"))
        .when(pl.col("fund_type") == "其他").then(pl.lit("commodity"))
        .when(pl.col("fund_type") == "债券型").then(pl.lit("bond"))
        .otherwise(None)
    )
    out = fb.with_columns(group=group).filter(pl.col("group").is_not_null())
    vt = pl.col("ts_code").str.replace(r"\.SH$", ".SSE").str.replace(r"\.SZ$", ".SZSE")
    return out.select(vt.alias("vt_symbol"), "name", "group").unique("vt_symbol").sort("vt_symbol")


def load_bars(vt_symbols: list[str], bars_dir: Path = BARS_DIR) -> pl.DataFrame:
    """所有 ETF 的 5 分钟线，一个大表。每只第一天（半天）去掉"""
    frames: list[pl.DataFrame] = []
    for vt in vt_symbols:
        path = bars_dir / f"{vt}.parquet"
        if not path.exists():
            continue
        df = pl.read_parquet(path).with_columns(pl.col("datetime").dt.date().alias("date"))
        first = df["date"].min()
        df = df.filter(pl.col("date") > first)
        if df.height:
            frames.append(df.with_columns(pl.lit(vt).alias("vt_symbol")))
    bars = pl.concat(frames).sort(["vt_symbol", "datetime"])
    return bars.with_columns(pl.col("datetime").dt.time().alias("time"))


def daily_table(bars: pl.DataFrame) -> pl.DataFrame:
    """
    每只每天一行：开收高低、成交额、前收、涨跌停价、能不能做（eligible）

    eligible 只用前一天及以前的数据。
    """
    day = (
        bars.group_by(["vt_symbol", "date"])
        .agg(
            pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
            pl.col("amount").sum(), pl.len().alias("n_bars"),
        )
        .sort(["vt_symbol", "date"])
    )
    prev = lambda c: pl.col(c).shift(1).over("vt_symbol")      # noqa: E731
    day = day.with_columns(
        prev("close").alias("pre_close"),
        (pl.col("high") / pl.col("low") - 1).alias("range"),
    )
    day = day.with_columns(
        pl.col("amount").shift(1).rolling_mean(LOOKBACK, min_samples=LOOKBACK).over("vt_symbol").alias("amount20"),
        pl.col("range").shift(1).rolling_median(LOOKBACK, min_samples=LOOKBACK).over("vt_symbol").alias("range20"),
        (pl.col("pre_close") * (1 + LIMIT_PCT) / TICK).round(0).mul(TICK).alias("up_limit"),
        (pl.col("pre_close") * (1 - LIMIT_PCT) / TICK).round(0).mul(TICK).alias("down_limit"),
    )
    eligible = (
        (pl.col("amount20") >= MIN_AMOUNT) & (pl.col("range20") >= MIN_RANGE) & (pl.col("pre_close") >= MIN_PRICE)
    ).fill_null(False)
    return day.with_columns(eligible.alias("eligible"))


def split_of(d: date, test_start: date) -> str:
    return "train" if d < test_start else "test"
