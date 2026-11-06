"""
两段式信号（two_stage_signal.py）与池子划分（conditional_screen.pool_mask）

运行：
    pytest test_two_stage_signal.py -q
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from conditional_screen import pool_mask, top_excess        # noqa: E402
from two_stage_signal import to_signal, two_stage           # noqa: E402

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
    df = to_signal(m, ["2026-01-05", "2026-01-06"], ["SH600000", "SZ000001"])
    assert df.rows() == [(datetime(2026, 1, 5), "600000.SSE", 0.5), (datetime(2026, 1, 6), "000001.SZSE", -0.2)]


def test_top_excess_is_top_mean_minus_pool_mean() -> None:
    n = 60
    f = np.arange(n, dtype=float)[None, :]
    label = (np.arange(n, dtype=float) / 100)[None, :]
    pool = np.ones((1, n), dtype=bool)
    got = top_excess(f, label, pool, np.array([0]), 10)
    assert np.isclose(got[0], label[0, -10:].mean() - label[0].mean())
