"""
候选因子表达式（ashare_dataset.EXTRA_FACTORS）

运行：
    pytest test_extra_factors.py -q
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from vnpy.alpha.dataset.utility import calculate_by_expression   # noqa: E402

from ashare_dataset import EXTRA_FACTORS   # noqa: E402  导入时注册 ts_pct_rank


def bars(n_days: int = 320, symbols: tuple[str, ...] = ("600000.SSE", "000001.SZSE", "300750.SZSE")) -> pl.DataFrame:
    rng = np.random.default_rng(7)
    frames = []
    for k, sym in enumerate(symbols):
        close = 10 * (1 + 0.01 * k) * np.exp(np.cumsum(rng.normal(0, 0.02, n_days)))
        high = close * (1 + rng.uniform(0, 0.03, n_days))
        low = close * (1 - rng.uniform(0, 0.03, n_days))
        opn = low + (high - low) * rng.uniform(0, 1, n_days)
        vol = rng.uniform(1e6, 5e6, n_days)
        frames.append(pl.DataFrame({
            "datetime": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n_days)],
            "vt_symbol": sym, "open": opn, "high": high, "low": low, "close": close / close[0],
            "volume": vol, "turnover": vol * close, "vwap": close, "open_interest": close,
        }).with_columns((pl.col("open") / close[0]), (pl.col("high") / close[0]), (pl.col("low") / close[0])))
    return pl.concat(frames)


def test_ts_pct_rank_matches_vnpy_ts_rank() -> None:
    df = bars(80)
    a = calculate_by_expression(df, "ts_rank(close, 20)").rename({"data": "a"})
    b = calculate_by_expression(df, "ts_pct_rank(close, 20)").rename({"data": "b"})
    j = a.join(b, on=["datetime", "vt_symbol"]).drop_nulls()
    assert j.height > 100
    assert np.allclose(j["a"].to_numpy(), j["b"].to_numpy())


@pytest.mark.parametrize("name", list(EXTRA_FACTORS))
def test_extra_factor_evaluates(name: str) -> None:
    """
    每个表达式都能算出来，预热之后没有空值

    30 只价格相近的股票：a101_3 是截面价格排名的时序相关，股票太少时排名 10 天不变、相关系数无定义
    """
    df = bars(symbols=tuple(f"{600000 + k}.SSE" for k in range(30)))
    out = calculate_by_expression(df, EXTRA_FACTORS[name])
    if name == "a101_3":
        # 价格排名 10 天不变（最贵、最便宜的那几只）时相关系数无定义，原始实现（factor_library）同样是空
        rank = calculate_by_expression(df, "ts_std(cs_rank(open * (open_interest / close)), 10)")
        out = out.join(rank.rename({"data": "rank_std"}), on=["datetime", "vt_symbol"]).filter(pl.col("rank_std") > 0)
    late = out.filter(pl.col("datetime") >= datetime(2024, 1, 1) + timedelta(days=260))
    assert late.height > 0 and late["data"].null_count() == 0
    assert np.isfinite(late["data"].to_numpy()).all()


@pytest.mark.parametrize("name", list(EXTRA_FACTORS))
def test_extra_factor_has_no_lookahead(name: str) -> None:
    """截断测试：只给数据到 T 算出来的因子，与给全部数据算的在 ≤T 上逐只一致"""
    df = bars(symbols=tuple(f"{600000 + k}.SSE" for k in range(30)))
    cut = datetime(2024, 1, 1) + timedelta(days=280)
    full = calculate_by_expression(df, EXTRA_FACTORS[name]).filter(pl.col("datetime") <= cut)
    part = calculate_by_expression(df.filter(pl.col("datetime") <= cut), EXTRA_FACTORS[name])
    j = full.join(part, on=["datetime", "vt_symbol"], suffix="_part").sort(["vt_symbol", "datetime"])
    assert j.height == part.height == full.height
    a, b = j["data"].to_numpy(), j["data_part"].to_numpy()
    assert (np.isnan(a) == np.isnan(b)).all()
    ok = ~np.isnan(a)
    assert ok.sum() > 0 and np.allclose(a[ok], b[ok], rtol=1e-10, atol=1e-12)


def test_rsrs_slope_is_regression_beta() -> None:
    """RSRS 的斜率部分 = 最低价对最高价做一元回归的 beta"""
    df = bars(60, ("600000.SSE",))
    expr = "ts_corr(low, high, 18) * ts_std(low, 18) / ts_std(high, 18)"
    got = calculate_by_expression(df, expr)["data"].to_numpy()[-1]
    h, lo = df["high"].to_numpy()[-18:], df["low"].to_numpy()[-18:]
    assert got == pytest.approx(np.polyfit(h, lo, 1)[0], rel=1e-9)
