"""
尾盘买、次日卖：把一分钟线整理成"每只股票每天一行"的面板

时间约定（QMT 分钟线的时间是这根 bar 的结束时刻）
----------------------------------------------
- 决策只用 14:50 这根及以前的数据（DECISION）
- 买入价 = 14:51 这根的开盘价，也就是 14:50:00 之后的第一笔（ENTRY）
- 卖出价 = 下单时刻之后的第一笔：09:30 是开盘集合竞价价，其余是下一根 bar 的开盘价

特征列只来自 DECISION 及以前；entry_*、x_*、close_1500 是决策之后才知道的价格，只能用来算收益，不能进选股。

数据：clean/minute_1m（不复权，一年）+ clean/daily（涨跌停价、复权因子、上市天数、ST）。
ST 是硬性条件：clean/daily 的 is_st 与实验室 st_periods 取并集，都按当天的状态；st_periods 缺失直接报错。
这个脚本只读实验室的 ST 表，不往实验室写任何东西。

用法：
    python overnight_panel.py
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent.parent / "ashare_multi_factor"))

from st_filter import require_st_periods    # noqa: E402

MINUTE_DIR: Path = Path(r"D:\WorkSpace\alpha_lab\clean\minute_1m")
DAILY_DIR: Path = Path(r"D:\WorkSpace\alpha_lab\clean\daily")
LAB: str = r"D:\WorkSpace\alpha_lab\ashare10y_v2"
OUT: Path = Path(r"D:\WorkSpace\alpha_lab\overnight")

DECISION: str = "14:50"
ENTRY: str = "14:51"
# 下单时刻 -> 成交用哪一根 bar 的开盘价
EXIT_BARS: dict[str, str] = {"x_0930": "09:30", "x_0935": "09:36", "x_1000": "10:01", "x_1030": "10:31", "x_1450": "14:51"}

BOARDS: tuple[str, ...] = ("sse_main", "szse_main", "chinext")
FEATURES: tuple[str, ...] = ("ret_day", "ret_intraday", "gap", "ret_60m", "ret_30m", "ret_10m", "range_loc", "vwap_dev",
                             "rv", "rskew", "down_share", "late_share", "pv_corr", "amihud")


def day_rows(df: pl.DataFrame) -> pl.DataFrame:
    """一只股票的一分钟线 -> 每天一行：决策特征（只用 DECISION 及以前）+ 决策之后的成交价"""
    df = df.sort("datetime").with_columns(
        pl.col("datetime").dt.date().alias("date"),
        pl.col("datetime").dt.strftime("%H:%M").alias("t"),
    ).with_columns(
        (pl.col("close") / pl.col("close").shift(1) - 1).over("date").alias("r"),
    )

    at = lambda column, time: pl.col(column).filter(pl.col("t") == time).first()    # noqa: E731
    seen = df.filter(pl.col("t") <= DECISION).group_by("date").agg(
        pl.col("open").first().alias("open_0930"),
        at("close", DECISION).alias("c_1450"),
        at("close", "14:40").alias("c_1440"),
        at("close", "14:20").alias("c_1420"),
        at("close", "13:50").alias("c_1350"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("volume").sum().alias("vol"),
        pl.col("amount").sum().alias("amt"),
        pl.col("amount").filter(pl.col("t") >= "14:41").sum().alias("amt_last10"),
        pl.col("amount").filter(pl.col("t") >= "14:21").sum().alias("amt_last30"),
        (pl.col("r") ** 2).sum().alias("rv2"),
        (pl.col("r") ** 3).sum().alias("r3"),
        (pl.col("r") ** 2).filter(pl.col("r") < 0).sum().alias("rv2_down"),
        pl.col("r").is_not_null().sum().alias("n_r"),
        pl.corr("r", "volume").alias("pv_corr"),
        (pl.col("r").abs() / pl.col("amount")).filter(pl.col("amount") > 0).mean().alias("amihud"),
        pl.col("bad_ohlc").any().alias("bad_seen"),
    ).with_columns(
        (pl.col("c_1450") / pl.col("open_0930") - 1).alias("ret_intraday"),
        (pl.col("c_1450") / pl.col("c_1350") - 1).alias("ret_60m"),
        (pl.col("c_1450") / pl.col("c_1420") - 1).alias("ret_30m"),
        (pl.col("c_1450") / pl.col("c_1440") - 1).alias("ret_10m"),
        pl.when(pl.col("high") > pl.col("low")).then((pl.col("c_1450") - pl.col("low")) / (pl.col("high") - pl.col("low"))).otherwise(0.5).alias("range_loc"),
        pl.when(pl.col("vol") > 0).then(pl.col("c_1450") / (pl.col("amt") / pl.col("vol")) - 1).otherwise(None).alias("vwap_dev"),
        pl.col("rv2").sqrt().alias("rv"),
        pl.when(pl.col("rv2") > 0).then(pl.col("n_r").cast(pl.Float64).sqrt() * pl.col("r3") / pl.col("rv2") ** 1.5).otherwise(0.0).alias("rskew"),
        pl.when(pl.col("rv2") > 0).then(pl.col("rv2_down") / pl.col("rv2")).otherwise(0.5).alias("down_share"),
        pl.when(pl.col("amt") > 0).then(pl.col("amt_last30") / pl.col("amt")).otherwise(None).alias("late_share"),
    ).drop("rv2", "r3", "rv2_down", "n_r", "c_1440", "c_1420", "c_1350")

    after = df.group_by("date").agg(
        at("open", ENTRY).alias("entry_px"),
        at("amount", ENTRY).alias("entry_amt"),
        at("close", "15:00").alias("close_1500"),
        *[at("open", bar).alias(name) for name, bar in EXIT_BARS.items()],
        pl.col("bad_ohlc").any().alias("bad_day"),
    )
    return seen.join(after, on="date", how="inner").sort("date")


def one_stock(path: Path) -> pl.DataFrame:
    return day_rows(pl.read_parquet(path)).with_columns(pl.lit(path.name[:-8]).alias("vt_symbol"))


def load_daily(start: str = "2025-09-01") -> pl.DataFrame:
    """涨跌停价、复权因子、上市天数等，当天收盘前就能知道的字段"""
    columns: list[str] = ["vt_symbol", "date", "pre_close", "up_limit", "down_limit", "adj_factor", "list_days", "is_st", "board", "name"]
    frames: list[pl.DataFrame] = [pl.read_parquet(DAILY_DIR / f"{year}.parquet", columns=columns) for year in (2025, 2026)]
    return pl.concat(frames).filter(pl.col("date") >= datetime.strptime(start, "%Y-%m-%d").date())


def mark_st(panel: pl.DataFrame, periods: pl.DataFrame) -> pl.DataFrame:
    """is_st = clean/daily 的 is_st 或者当天落在实验室 ST 区间内"""
    ranges = periods.select(pl.col("vt_symbol"), pl.col("start").dt.date().alias("s"), pl.col("end").dt.date().alias("e"))
    hit = panel.select("vt_symbol", "date").join(ranges, on="vt_symbol", how="inner").filter(
        (pl.col("date") >= pl.col("s")) & (pl.col("date") <= pl.col("e"))
    ).select("vt_symbol", "date").unique().with_columns(pl.lit(True).alias("_lab_st"))
    return panel.join(hit, on=["vt_symbol", "date"], how="left").with_columns(
        (pl.col("is_st") | pl.col("_lab_st").fill_null(False)).alias("is_st")
    ).drop("_lab_st")


def add_day_features(panel: pl.DataFrame) -> pl.DataFrame:
    """需要前收盘的特征（pre_close 开盘前就知道）"""
    return panel.with_columns(
        (pl.col("c_1450") / pl.col("pre_close") - 1).alias("ret_day"),
        (pl.col("open_0930") / pl.col("pre_close") - 1).alias("gap"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="尾盘买、次日卖：分钟线面板")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    periods: pl.DataFrame = require_st_periods(LAB)
    daily: pl.DataFrame = load_daily()
    keep: set[str] = set(daily.filter(pl.col("board").is_in(BOARDS))["vt_symbol"].unique().to_list())
    paths: list[Path] = [p for p in sorted(MINUTE_DIR.glob("*.parquet")) if p.name[:-8] in keep]
    print(f"{datetime.now():%H:%M:%S} 主板+创业板 {len(paths)} 只，开始整理", flush=True)

    with ProcessPoolExecutor(args.workers) as pool:
        frames: list[pl.DataFrame] = list(pool.map(one_stock, paths, chunksize=32))
    panel: pl.DataFrame = pl.concat(frames).join(daily, on=["vt_symbol", "date"], how="inner")
    panel = add_day_features(mark_st(panel, periods)).sort(["date", "vt_symbol"])
    panel.write_parquet(OUT / "panel.parquet")
    print(f"{datetime.now():%H:%M:%S} 完成：{panel.height:,} 行，{panel['vt_symbol'].n_unique()} 只，{panel['date'].n_unique()} 天，"
          f"{panel['date'].min()} ~ {panel['date'].max()}，其中 ST {panel['is_st'].sum():,} 行", flush=True)


if __name__ == "__main__":
    main()
