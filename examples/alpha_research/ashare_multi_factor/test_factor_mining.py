"""
因子挖掘算子的测试

算子错一点，挖出来的"新因子"就是算子本身的 bug，而且 IC 照样能很好看。
逐个和 pandas / scipy 的标准实现对拍。

运行：
    pytest test_factor_mining.py -v
"""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))

from factor_mining import (                                              # noqa: E402
    Node, cs_rank, daily_rank_ic, evaluate, lead, parse_formula, random_tree, shift, to_qlib, ts_corr,
)

rng = np.random.default_rng(7)
X = rng.normal(size=(120, 30)).astype(np.float64)
X[5:9, 3] = np.nan                       # 停牌缺口
Y = rng.normal(size=(120, 30)).astype(np.float64)
DATA = {"close": X, "volume": Y, "open": X, "high": X, "low": X, "vwap": X, "ret": X}


def test_shift_and_lead() -> None:
    a = np.arange(10, dtype=float)[:, None]
    assert np.isnan(shift(a, 2)[:2]).all() and shift(a, 2)[5, 0] == 3
    assert np.isnan(lead(a, 2)[-2:]).all() and lead(a, 2)[5, 0] == 7


@pytest.mark.parametrize("op,fn", [
    ("ts_mean", lambda s, w: s.rolling(w, min_periods=max(w // 2, 2)).mean()),
    ("ts_std", lambda s, w: s.rolling(w, min_periods=max(w // 2, 2)).std(ddof=0)),
    ("ts_max", lambda s, w: s.rolling(w, min_periods=max(w // 2, 2)).max()),
    ("ts_sum", lambda s, w: s.rolling(w, min_periods=max(w // 2, 2)).sum()),
])
def test_rolling_ops_match_pandas(op: str, fn) -> None:
    got = evaluate(Node("ts", op, [Node("field", "close")], 10), DATA)
    ref = fn(pd.DataFrame(X), 10).to_numpy()
    assert np.allclose(got, ref, equal_nan=True, atol=1e-9)


def test_ts_corr_matches_pandas() -> None:
    got = ts_corr(X, Y, 20)
    ref = pd.DataFrame(X).rolling(20, min_periods=10).corr(pd.DataFrame(Y)).to_numpy()
    mask = ~np.isnan(ref) & ~np.isnan(got)
    assert mask.sum() > 1000
    assert np.allclose(got[mask], ref[mask], atol=1e-6)


def test_cs_rank_is_cross_sectional_percentile() -> None:
    r = cs_rank(X)
    row = X[50]
    ref = pd.Series(row).rank().to_numpy()
    assert np.allclose(r[50], (ref - 1) / (np.sum(~np.isnan(row)) - 1), equal_nan=True)
    assert np.nanmin(r) == 0 and np.nanmax(r) == 1


def test_daily_rank_ic_matches_scipy() -> None:
    rows = np.arange(120)
    ic = daily_rank_ic(X, Y, rows, min_count=5)
    for t in (10, 60, 100):
        ok = ~np.isnan(X[t]) & ~np.isnan(Y[t])
        ref = spearmanr(X[t][ok], Y[t][ok]).statistic
        assert ic[t] == pytest.approx(ref, abs=1e-9)


def test_rank_ic_of_factor_with_itself_is_one() -> None:
    big = rng.normal(size=(5, 200))
    assert np.allclose(daily_rank_ic(big, big, np.arange(5)), 1.0)


def test_rank_ic_needs_enough_stocks() -> None:
    """股票太少的日子不算 IC，避免几只股票的偶然排序进入统计"""
    assert np.isnan(daily_rank_ic(X, Y, np.arange(120))).all()


def test_division_by_zero_is_nan_not_inf() -> None:
    zero = {**DATA, "volume": np.zeros_like(Y)}
    out = evaluate(Node("binary", "div", [Node("field", "close"), Node("field", "volume")]), zero)
    assert np.isnan(out).all()


def test_random_trees_evaluate_and_translate() -> None:
    """随机树都能求值、形状不变、能转写成 Qlib 表达式"""
    r = random.Random(0)
    for _ in range(200):
        t = random_tree(r, 5)
        out = evaluate(t, DATA)
        assert out.shape == X.shape
        q = to_qlib(t)
        assert q.count("(") == q.count(")")


def test_parse_formula_round_trip() -> None:
    """结果文件里存的是公式文本，重建出来的树必须与原树完全一致，算出的值也一致"""
    r = random.Random(1)
    for _ in range(300):
        t = random_tree(r, 6)
        back = parse_formula(str(t))
        assert str(back) == str(t)
        assert np.array_equal(evaluate(back, DATA), evaluate(t, DATA), equal_nan=True)


def test_parse_formula_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_formula("foo(close)")
    with pytest.raises(ValueError):
        parse_formula("ts_mean(close, 5) extra")


def test_qlib_translation_examples() -> None:
    t = Node("ts2", "ts_corr", [Node("field", "close"), Node("ts", "ts_mean", [Node("field", "volume")], 5)], 20)
    assert to_qlib(t) == "Corr($close,Mean($volume,5),20)"
    assert to_qlib(Node("field", "ret")) == "($close/Ref($close,1)-1)"


def test_neutralize_removes_liquidity_exposure() -> None:
    """中性化之后，因子与流动性在每一天都不再相关"""
    from factor_mining import neutralize

    r = np.random.default_rng(3)
    z = r.normal(size=(40, 300))
    f = 2 * z + r.normal(size=(40, 300))          # 大部分是流动性
    resid = neutralize(f, cs_rank(z))

    before = daily_rank_ic(f, z, np.arange(40))
    after = daily_rank_ic(resid, z, np.arange(40))
    assert np.nanmean(before) > 0.8
    # 这个例子里因子九成由流动性决定，属于极端情况；剔除后残余暴露要低于0.05
    assert abs(np.nanmean(after)) < 0.05


def test_neutralize_keeps_independent_signal() -> None:
    """与流动性无关的信号，中性化后基本保留"""
    from factor_mining import neutralize

    r = np.random.default_rng(4)
    z = r.normal(size=(40, 300))
    sig = r.normal(size=(40, 300))
    resid = neutralize(sig, cs_rank(z))
    # 分段回归每组要估两个参数，会顺带削掉一点真信号：剔得越干净误伤越多。
    # 取舍是残余暴露 < 0.05、独立信号保留 > 0.9
    assert np.nanmean(daily_rank_ic(resid, sig, np.arange(40))) > 0.9
