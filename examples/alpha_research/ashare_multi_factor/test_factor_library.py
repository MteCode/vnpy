"""
因子库算子测试：和 pandas / numpy 逐点对拍

运行：
    pytest test_factor_library.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from factor_library import (                                          # noqa: E402
    FACTORS, Panel, consecutive, cs_resid, decay_linear, roll_reg, ts_argmax, ts_cov,
)

rng = np.random.default_rng(11)
T, N = 300, 40
X = rng.normal(size=(T, N))
Y = 0.5 * X + rng.normal(size=(T, N))
X[10:14, 2] = np.nan


def test_ts_argmax_position_from_oldest() -> None:
    a = np.array([1.0, 5, 2, 3, 4])[:, None]
    # 窗口 [5,2,3] 的最大值在最早一天 -> 0；窗口 [2,3,4] 最大值在当天 -> 2
    assert ts_argmax(a, 3)[3, 0] == 0
    assert ts_argmax(a, 3)[4, 0] == 2


def test_decay_linear_weights() -> None:
    a = np.array([1.0, 2, 3, 4])[:, None]
    # 当天权重 3，前一天 2，前两天 1：(4*3 + 3*2 + 2*1) / 6
    assert decay_linear(a, 3)[3, 0] == pytest.approx((12 + 6 + 2) / 6)


def test_ts_cov_matches_pandas() -> None:
    got = ts_cov(X, Y, 20)
    ref = pd.DataFrame(X).rolling(20, min_periods=10).cov(pd.DataFrame(Y)).to_numpy()
    ok = ~np.isnan(got) & ~np.isnan(ref)
    assert ok.sum() > 5000
    assert np.allclose(got[ok], ref[ok], atol=1e-9)


def test_roll_reg_matches_polyfit() -> None:
    m = rng.normal(size=T)
    y = 0.3 + 1.7 * m[:, None] + 0.1 * rng.normal(size=(T, 3))
    r = roll_reg(y, m, 60)
    for t in (100, 250):
        b, a = np.polyfit(m[t - 59:t + 1], y[t - 59:t + 1, 1], 1)
        assert r["beta"][t, 1] == pytest.approx(b, rel=1e-9)
        assert r["alpha"][t, 1] == pytest.approx(a, rel=1e-9)
        resid = y[t - 59:t + 1, 1] - (a + b * m[t - 59:t + 1])
        assert r["sigma"][t, 1] == pytest.approx(resid.std(), rel=1e-6)


def test_consecutive_counts() -> None:
    c = np.array([True, True, False, True, True, True])[:, None]
    assert consecutive(c)[:, 0].tolist() == [1, 2, 0, 1, 2, 3]


def test_cs_resid_is_orthogonal() -> None:
    res = cs_resid(Y, X)
    for t in (50, 200):
        ok = ~np.isnan(res[t])
        assert abs(np.corrcoef(res[t][ok], X[t][ok])[0, 1]) < 1e-9


def test_level_conversion_removes_adjustment() -> None:
    """后复权价 / 复权因子 = 当天真实价格；复权量 × 复权因子 = 真实股数"""
    raw_price, raw_vol, f = 10.0, 1000.0, 3.0
    data = {k: np.full((5, 1), raw_price * f) for k in ("open", "high", "low", "close", "vwap")}
    data["volume"] = np.full((5, 1), raw_vol / f)
    data["factor"] = np.full((5, 1), f)
    p = Panel(data, [f"2026-01-0{i}" for i in range(1, 6)], ["SH600000"], {}, {})
    assert p.lvl(p.c)[0, 0] == pytest.approx(raw_price)
    assert p.vlvl(p.v)[0, 0] == pytest.approx(raw_vol)
    assert p.amount[0, 0] == pytest.approx(raw_price * raw_vol)


def test_registry_counts() -> None:
    """量价部分 117 个：Alpha101 31、动量 20、风险 25、反转 3、流动性 35、市值 3"""
    counts: dict[str, int] = {}
    for cat, _ in FACTORS.values():
        if cat not in ("growth", "quality", "value"):                 # 财务因子由 fin_factors 注册，另有测试
            counts[cat] = counts.get(cat, 0) + 1
    assert counts == {"alpha101": 31, "momentum": 20, "risk": 25, "reversal": 3, "liquidity": 35, "size": 3}


def test_top_excess_picks_the_long_end() -> None:
    """因子等于未来收益时，前 k 只超额为正、最后 k 只为负；不可买的股票不能被选中"""
    from factor_library import top_excess
    label = rng.normal(size=(30, 400))
    mask = np.ones_like(label, dtype=bool)
    rows = np.arange(30)
    assert top_excess(label, label, rows, mask, 10) > 0
    assert top_excess(label, label, rows, mask, 10, bottom=True) < 0

    # 收益最高的那只每天都不可买：结果必须比可买时小
    blocked = mask.copy()
    blocked[np.arange(30), label.argmax(axis=1)] = False
    assert top_excess(label, label, rows, blocked, 1) < top_excess(label, label, rows, mask, 1)
