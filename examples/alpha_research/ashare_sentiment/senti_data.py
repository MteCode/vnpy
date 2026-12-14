"""
情绪龙头第二轮：日线面板（涨停、连板、一字板、申万二级行业）和每天的市场情绪

只用清洗好的日线（clean/daily，不复权，含退市股）。每一行的标记只用这只股票当天及以前的数据，
市场情绪只用当天及以前的全市场数据（截断测试见 test_senti.py）。

运行：
    python senti_data.py        # 写 alpha_lab/sentiment/panel.parquet、market.parquet
"""

import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent.parent / "ashare_multi_factor"))

from st_filter import require_st_periods    # noqa: E402

LAB_ROOT: Path = Path(r"D:\WorkSpace\alpha_lab")
DAILY_DIR: Path = LAB_ROOT / "clean" / "daily"
LAB: str = str(LAB_ROOT / "ashare10y_v2")
OUT: Path = LAB_ROOT / "sentiment"

BOARDS: tuple[str, ...] = ("sse_main", "szse_main", "chinext")
TOL: float = 0.005              # 价格到分，比较涨跌停价留半分
MIN_LIST_DAYS: int = 60         # 上市满 60 天（自然日）
MIN_PRICE: float = 2.0
FIRST_YEAR: int = 2016          # 2016 用来算连板和情绪分位，信号从 2017 起

RAW_COLUMNS: list[str] = ["vt_symbol", "date", "open", "high", "low", "close", "pre_close", "amount", "adj_factor",
                          "up_limit", "down_limit", "board", "name", "list_days", "is_st"]


def load_raw(first_year: int = FIRST_YEAR, last_year: int | None = None) -> pl.DataFrame:
    """主板 + 创业板的日线。clean/daily 只有有成交的日子，停牌日没有行"""
    last_year = last_year or date.today().year
    frames = [pl.read_parquet(DAILY_DIR / f"{y}.parquet", columns=RAW_COLUMNS) for y in range(first_year, last_year + 1)]
    return pl.concat(frames).filter(pl.col("board").is_in(BOARDS))


def mark_st(df: pl.DataFrame, periods: pl.DataFrame) -> pl.DataFrame:
    """is_st = clean/daily 的 is_st，或者当天落在实验室 ST 区间内（两边取并集，都是当天的状态）"""
    ranges = periods.select("vt_symbol", pl.col("start").dt.date().alias("s"), pl.col("end").dt.date().alias("e"))
    hit = df.select("vt_symbol", "date").join(ranges, on="vt_symbol", how="inner").filter(
        (pl.col("date") >= pl.col("s")) & (pl.col("date") <= pl.col("e"))
    ).select("vt_symbol", "date").unique().with_columns(pl.lit(True).alias("_st"))
    return df.join(hit, on=["vt_symbol", "date"], how="left").with_columns(
        (pl.col("is_st") | pl.col("_st").fill_null(False)).alias("is_st")).drop("_st")


def load_industry() -> pl.DataFrame:
    """申万二级行业成分：vt_symbol、l2、in_date、out_date（tushare index_member_all，带纳入、剔除日期）"""
    m = pl.read_parquet(LAB_ROOT / "tushare" / "index_member_all" / "index_member_all.parquet")
    vt = pl.col("ts_code").str.replace(r"\.SH$", ".SSE").str.replace(r"\.SZ$", ".SZSE")
    return m.select(
        vt.alias("vt_symbol"), pl.col("l2_code").alias("l2"),
        pl.col("in_date").str.to_date("%Y%m%d").alias("in_date"),
        pl.col("out_date").str.to_date("%Y%m%d", strict=False).alias("out_date"),
    ).drop_nulls("in_date").sort("in_date")


def add_industry(df: pl.DataFrame, members: pl.DataFrame) -> pl.DataFrame:
    """当天所属的申万二级行业（纳入日 <= 当天 < 剔除日），没有的为 null"""
    out = df.sort("date").join_asof(members, left_on="date", right_on="in_date", by="vt_symbol", strategy="backward")
    return out.with_columns(
        pl.when(pl.col("out_date").is_null() | (pl.col("date") < pl.col("out_date"))).then(pl.col("l2")).otherwise(None).alias("l2")
    ).drop("in_date", "out_date")


def flags(df: pl.DataFrame) -> pl.DataFrame:
    """
    加上涨停、连板等标记。df 每只股票每个有成交的日子一行。

    eligible：能不能做，开盘前就知道（非 ST、不带「退」、上市满 60 天、有涨跌停、前收 >= 2 元）
    zt 收盘封涨停、touch 盘中摸过涨停、yizi 一字板（最低价就是涨停价）、dt 收盘跌停
    lb 到当天收盘的连板数、yz 到当天的连续一字板数
    prev_date 这只股票上一个有成交的日子
    """
    vt = "vt_symbol"
    df = df.sort([vt, "date"]).with_columns(
        (~pl.col("is_st") & ~pl.col("name").fill_null("").str.contains("退") & (pl.col("list_days") >= MIN_LIST_DAYS)
         & (pl.col("up_limit") < 1e5) & (pl.col("pre_close") >= MIN_PRICE)).alias("eligible"),
        (pl.col("close") >= pl.col("up_limit") - TOL).alias("zt"),
        (pl.col("high") >= pl.col("up_limit") - TOL).alias("touch"),
        (pl.col("low") >= pl.col("up_limit") - TOL).alias("yizi"),
        (pl.col("close") <= pl.col("down_limit") + TOL).alias("dt"),
        pl.col("date").shift(1).over(vt).alias("prev_date"),
    )
    df = df.with_columns(
        (~pl.col("zt")).cum_sum().over(vt).alias("_zr"),
        (~pl.col("yizi")).cum_sum().over(vt).alias("_yr"),
    ).with_columns(
        pl.col("zt").cum_sum().over([vt, "_zr"]).cast(pl.Int32).alias("lb"),
        pl.col("yizi").cum_sum().over([vt, "_yr"]).cast(pl.Int32).alias("yz"),
    ).drop("_zr", "_yr")
    return df.with_columns(
        pl.col("lb").shift(1).over(vt).fill_null(0).alias("lb_prev"),
        pl.col("yz").shift(1).over(vt).fill_null(0).alias("yz_prev"),
        (pl.col("zt") & pl.col("eligible")).shift(1).over(vt).fill_null(False).alias("zt_prev"),
    )


def calendar(panel: pl.DataFrame) -> pl.DataFrame:
    """交易日历：date、prev_day、next_day"""
    days = panel.select(pl.col("date").unique().sort())
    return days.with_columns(pl.col("date").shift(1).alias("prev_day"), pl.col("date").shift(-1).alias("next_day"))


def market(panel: pl.DataFrame) -> pl.DataFrame:
    """
    每天收盘后的市场情绪（只算能做的股票）：
      n_zt 涨停家数、n_dt 跌停家数、fail_rate 炸板率（摸过涨停没封住的占比）、max_lb 最高连板
      prem 昨天涨停的股票今天的平均涨幅（赚钱效应）
      hot  prem >= 之前 250 天的 60 分位；cold  prem <= 之前 250 天的 20 分位（分位不含当天）
    """
    cal = calendar(panel)
    p = panel.join(cal.select("date", "prev_day"), on="date", how="left")
    el = pl.col("eligible")
    prev_zt = pl.col("zt_prev") & (pl.col("prev_date") == pl.col("prev_day"))
    m = p.group_by("date").agg(
        (pl.col("zt") & el).sum().alias("n_zt"),
        (pl.col("dt") & el).sum().alias("n_dt"),
        (pl.col("touch") & el).sum().alias("n_touch"),
        pl.col("lb").filter(el).max().alias("max_lb"),
        (pl.col("close") / pl.col("pre_close") - 1).filter(prev_zt).mean().alias("prem"),
    ).sort("date").with_columns(
        pl.when(pl.col("n_touch") > 0).then(1 - pl.col("n_zt") / pl.col("n_touch")).otherwise(None).alias("fail_rate"),
    )
    past = pl.col("prem").shift(1)
    return m.with_columns(
        (pl.col("prem") >= past.rolling_quantile(0.6, window_size=250, min_samples=120)).fill_null(False).alias("hot"),
        (pl.col("prem") <= past.rolling_quantile(0.2, window_size=250, min_samples=120)).fill_null(False).alias("cold"),
    )


def build(first_year: int = FIRST_YEAR) -> tuple[pl.DataFrame, pl.DataFrame]:
    raw = mark_st(load_raw(first_year), require_st_periods(LAB))
    panel = flags(add_industry(raw, load_industry()))
    return panel, market(panel)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel, mkt = build()
    panel.write_parquet(OUT / "panel.parquet")
    mkt.write_parquet(OUT / "market.parquet")
    el = panel.filter(pl.col("eligible"))
    print(f"面板 {panel.height:,} 行，{panel['vt_symbol'].n_unique()} 只，{panel['date'].min()} ~ {panel['date'].max()}；"
          f"能做的 {el.height:,} 行，其中收盘涨停 {el['zt'].sum():,}、一字板 {el['yizi'].sum():,}、没有行业 {el['l2'].null_count():,}")
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=200):
        print(mkt.with_columns(pl.col("date").dt.year().alias("y")).group_by("y").agg(
            pl.len().alias("days"), pl.col("n_zt").mean().round(1), pl.col("n_dt").mean().round(1),
            pl.col("fail_rate").mean().round(3), pl.col("max_lb").mean().round(1), (pl.col("prem").mean() * 100).round(2).alias("prem_pct"),
            pl.col("hot").mean().round(2), pl.col("cold").mean().round(2)).sort("y"))


if __name__ == "__main__":
    main()
