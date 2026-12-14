"""
第二轮模型用的特征和标签：每只 ETF 每根 5 分钟 K 线一行

特征只用这根 K 线收盘及以前的数据（截断测试见 test_etf_model.py）：
  - 本只：过去 1~48 根的涨跌、今天从开盘 / 前收的涨跌、跳空、昨天涨跌、今天区间里的位置和幅度、
    离 VWAP、波动、量比、今天累计成交额、时刻、一跳占价格多少 bp、前 20 天成交额和振幅、类别
  - 同类：同一时刻同类（QDII / 黄金 / 商品 / 债券）的平均涨跌、全部 ETF 的平均涨跌、本只比同类强多少

标签：下一根开盘买，持有 H 根后的开盘卖，不扣成本的收益（对数收益不用，直接比价减 1）。
到 FORCE_EXIT 那根（14:55 结束的那根）还没满 H 根，就按那根开盘价算，与撮合的强制卖出一致。
H = 0 表示一直拿到 FORCE_EXIT 那根。信号 K 线晚于 LAST_SIGNAL 的没有标签。
"""

import numpy as np
import polars as pl

from etf_data import TICK
from etf_engine import FORCE_EXIT, LAST_SIGNAL

GROUP_CODE: dict[str, int] = {"qdii": 0, "gold": 1, "commodity": 2, "bond": 3, "broad": 4, "sector": 5}
LAGS: tuple[int, ...] = (1, 3, 6, 12, 24, 48)
HORIZONS: dict[str, int] = {"h6": 6, "h12": 12, "eod": 0}

FEATURES: list[str] = [
    *[f"r{k}" for k in LAGS],
    "r_open", "r_prev", "gap", "prev_ret", "pos_range", "range_today", "dist_vwap",
    "vol12", "vol48", "vol_ratio", "amt_today", "minute", "tick_bp", "log_amt20", "range20", "grp",
    "g_r1", "g_r6", "g_rprev", "m_r6", "m_rprev", "rel_r6", "rel_rprev",
]


def features(bars: pl.DataFrame, daily: pl.DataFrame, groups: pl.DataFrame, xs_eligible_only: bool = False) -> pl.DataFrame:
    """
    bars：load_bars 的结果；daily：daily_table 的结果；groups：vt_symbol、group
    xs_eligible_only：同类平均只用当天能做的 ETF（能不能做只用前一天及以前的数据，开盘前就知道）

    返回按 vt_symbol、datetime 排好的表，含 FEATURES、eligible、涨跌停价。
    """
    vt, vd = "vt_symbol", ["vt_symbol", "date"]
    d = daily.sort(vd).with_columns(
        (pl.col("pre_close") / pl.col("pre_close").shift(1).over(vt) - 1).alias("prev_ret"),
    ).select(*vd, "pre_close", "prev_ret", "amount20", "range20", "eligible", "up_limit", "down_limit")
    df = (
        bars.sort([vt, "datetime"])
        .join(d, on=vd, how="left")
        .join(groups.select(vt, "group"), on=vt, how="left")
    )
    lc = pl.col("close").log()
    df = df.with_columns(
        *[(lc - lc.shift(k)).over(vt).alias(f"r{k}") for k in LAGS],
        (pl.col("datetime").dt.hour().cast(pl.Int32) * 60 + pl.col("datetime").dt.minute().cast(pl.Int32)).alias("minute"),
        pl.col("open").first().over(vd).alias("day_open"),
        pl.col("high").cum_max().over(vd).alias("hi"),
        pl.col("low").cum_min().over(vd).alias("lo"),
        pl.col("amount").cum_sum().over(vd).alias("cum_amt"),
        (pl.col("volume") * 100).cum_sum().over(vd).alias("cum_vol"),
        (pl.col("volume") / pl.col("volume").shift(1).rolling_mean(48, min_samples=24)).over(vt).alias("vol_ratio"),
    )
    df = df.with_columns(
        pl.col("r1").rolling_std(12, min_samples=6).over(vt).alias("vol12"),
        pl.col("r1").rolling_std(48, min_samples=24).over(vt).alias("vol48"),
        (pl.col("close") / pl.col("day_open") - 1).alias("r_open"),
        (pl.col("close") / pl.col("pre_close") - 1).alias("r_prev"),
        (pl.col("day_open") / pl.col("pre_close") - 1).alias("gap"),
        pl.when(pl.col("hi") > pl.col("lo"))
        .then((pl.col("close") - pl.col("lo")) / (pl.col("hi") - pl.col("lo")))
        .otherwise(0.5).alias("pos_range"),
        (pl.col("hi") / pl.col("lo") - 1).alias("range_today"),
        pl.when(pl.col("cum_vol") > 0)
        .then(pl.col("close") / (pl.col("cum_amt") / pl.col("cum_vol")) - 1)
        .otherwise(None).alias("dist_vwap"),
        (pl.col("cum_amt") / pl.col("amount20")).alias("amt_today"),
        (TICK / pl.col("close") * 1e4).alias("tick_bp"),
        pl.col("amount20").log().alias("log_amt20"),
        pl.col("group").replace_strict(GROUP_CODE, default=None, return_dtype=pl.Int32).alias("grp"),
    )
    xs = df.filter(pl.col("eligible").fill_null(False)) if xs_eligible_only else df
    g = xs.group_by(["datetime", "group"]).agg(
        pl.col("r1").mean().alias("g_r1"), pl.col("r6").mean().alias("g_r6"), pl.col("r_prev").mean().alias("g_rprev"))
    m = xs.group_by("datetime").agg(pl.col("r6").mean().alias("m_r6"), pl.col("r_prev").mean().alias("m_rprev"))
    df = df.join(g, on=["datetime", "group"], how="left").join(m, on="datetime", how="left").with_columns(
        (pl.col("r6") - pl.col("g_r6")).alias("rel_r6"),
        (pl.col("r_prev") - pl.col("g_rprev")).alias("rel_rprev"),
    )
    keep = [vt, "group", "date", "datetime", "open", "high", "low", "close", "volume", "amount",
            "eligible", "up_limit", "down_limit"]
    return df.select(*keep, *[c for c in FEATURES if c not in keep]).sort([vt, "datetime"])


def add_labels(df: pl.DataFrame) -> pl.DataFrame:
    """df 须按 vt_symbol、datetime 排好；加上每个 HORIZONS 的标签列 lab_<名字>（无标签为 null）"""
    vd = ["vt_symbol", "date"]
    r = pl.col("row").cast(pl.Int64)
    idx = df.with_row_index("row").select(
        r.alias("row"),
        pl.col("minute"),
        pl.when(pl.col("minute") >= FORCE_EXIT).then(r).min().over(vd).alias("fe"),
        r.max().over(vd).alias("last"),
    )
    row = idx["row"].to_numpy()
    fe = idx["fe"].fill_null(-1).to_numpy()
    last = idx["last"].to_numpy()
    minute = idx["minute"].to_numpy()
    opn = df["open"].cast(pl.Float64).to_numpy()
    entry = row + 1
    ok = (entry <= last) & (minute <= LAST_SIGNAL) & (fe > entry)
    out = {}
    for name, h in HORIZONS.items():
        ex = fe.copy() if h == 0 else np.minimum(entry + h, fe)
        lab = np.full(len(row), np.nan)
        lab[ok] = opn[ex[ok]] / opn[entry[ok]] - 1
        out[f"lab_{name}"] = lab
    return df.with_columns(*[pl.Series(k, v).fill_nan(None) for k, v in out.items()])
