"""
两段式信号（two_stage_signal.py）与池子划分（conditional_screen.pool_mask）

运行：
    pytest test_two_stage_signal.py -q
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from conditional_screen import pool_mask, top_excess        # noqa: E402
from two_stage_signal import lab_factor_frame, qlib_to_vt, to_matrix, to_signal, two_stage   # noqa: E402

NAN = np.nan


def test_pool_keeps_top_share_of_liquid_stocks() -> None:
    comp = np.array([[5.0, 4.0, 3.0, 2.0, 1.0, NAN]])
    liquid = np.array([[True, False, True, True, True, True]])
    # 有信号且成交额够的：5、3、2、1；前 50% 是 5、3
    assert pool_mask(comp, liquid, 0.5).tolist() == [[True, False, True, False, False, False]]


def test_pool_stocks_rank_above_the_rest_by_factor() -> None:
    comp = np.array([[4.0, 3.0, 2.0, 1.0, NAN]])
    pool = np.array([[True, True, False, False, False]])
    factor = np.array([[1.0, 9.0, 100.0, 50.0, 7.0]])
    s = two_stage(comp, pool, [factor])[0]
    assert s[1] > s[0] > s[2] > s[3], "池内按因子排（9 > 1），池外按现行信号排，池内都在池外前面"
    assert np.isnan(s[4]), "没有现行信号的（ST 等）不进信号"


def test_pool_stock_missing_factor_ranks_last_in_pool() -> None:
    comp = np.array([[3.0, 2.0, 1.0]])
    pool = np.array([[True, True, False]])
    s = two_stage(comp, pool, [np.array([[NAN, 1.0, 5.0]])])[0]
    assert s[1] > s[0] > 0 >= s[2], "缺因子值的排在池内最后，但仍在池外前面"


def test_factors_are_averaged_by_rank() -> None:
    comp = np.array([[3.0, 2.0, 1.0]])
    pool = np.ones((1, 3), dtype=bool)
    a = np.array([[1.0, 2.0, 3.0]])
    b = np.array([[3.0, 1.0, 2.0]])
    s = two_stage(comp, pool, [a, b])[0]
    assert np.allclose(s, 1 + np.array([0.5, 0.25, 0.75]))


def test_to_signal_maps_symbols_and_dates() -> None:
    m = np.array([[0.5, NAN], [NAN, -0.2]])
    df = to_signal(m, [datetime(2026, 1, 5), datetime(2026, 1, 6)], qlib_to_vt(["SH600000", "SZ000001"]))
    assert df.rows() == [(datetime(2026, 1, 5), "600000.SSE", 0.5), (datetime(2026, 1, 6), "000001.SZSE", -0.2)]


def lab_bars(close: list[float], volume: list[float], turnover: list[float]) -> pl.DataFrame:
    n = len(close)
    return pl.DataFrame({"datetime": [datetime(2026, 1, 1) + timedelta(days=k) for k in range(n)],
                         "close": close, "volume": volume, "turnover": turnover})


def test_lab_factors_skip_suspended_days_like_qmt() -> None:
    """停牌日（成交量为 0）去掉后再取最近 20 根K线，与 QMT clean_bars + ts_sum 一致"""
    rng = np.random.default_rng(3)
    close = list(10 * np.exp(np.cumsum(rng.normal(0, 0.02, 30))))
    turnover = list(rng.uniform(1e7, 5e7, 30))
    volume = [1e6] * 30
    volume[12], turnover[12] = 0.0, 0.0                       # 第 13 天停牌，收盘价沿用前一天
    close[12] = close[11]
    out = lab_factor_frame(lab_bars(close, volume, turnover), ["amihud_20", "amount_20"])
    assert out.height == 29
    c = [x for k, x in enumerate(close) if k != 12]
    a = [x for k, x in enumerate(turnover) if k != 12]
    r = [abs(c[k] / c[k - 1] - 1) for k in range(1, len(c))]
    assert out["amount_20"][-1] == pytest.approx(sum(a[-20:]))
    assert out["amihud_20"][-1] == pytest.approx(sum(r[-20:]) / sum(a[-20:]))
    assert out["amihud_20"][19] is None and out["amihud_20"][20] is not None, "要 21 根K线（20 个日收益）"


def test_to_matrix_drops_rows_outside_signal() -> None:
    df = pl.DataFrame({"datetime": [datetime(2026, 1, 5), datetime(2026, 1, 7)],
                       "vt_symbol": ["600000.SSE", "600000.SSE"], "x": [1.0, 2.0]})
    m = to_matrix(df, "x", {datetime(2026, 1, 5): 0}, {"600000.SSE": 0, "000001.SZSE": 1}, (1, 2))
    assert m[0, 0] == 1.0 and np.isnan(m[0, 1])


def test_top_excess_is_top_mean_minus_pool_mean() -> None:
    n = 60
    f = np.arange(n, dtype=float)[None, :]
    label = (np.arange(n, dtype=float) / 100)[None, :]
    pool = np.ones((1, n), dtype=bool)
    got = top_excess(f, label, pool, np.array([0]), 10)
    assert np.isclose(got[0], label[0, -10:].mean() - label[0].mean())
