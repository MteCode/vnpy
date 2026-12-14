"""
第二轮模型的测试：特征没有未来数据、标签与撮合一致、按月滚动只用过去、持有 N 根就卖

运行：
    pytest examples/alpha_research/ashare_etf_intraday/test_etf_model.py -q
"""

import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from etf_data import daily_table                               # noqa: E402
from etf_engine import Costs, simulate                         # noqa: E402
from etf_features import FEATURES, add_labels, features        # noqa: E402
from etf_model import windows                                  # noqa: E402
from etf_rules import hm                                       # noqa: E402
from test_etf_intraday import MINUTES, bars_of, synthetic      # noqa: E402

GROUPS = pl.DataFrame({"vt_symbol": ["A", "B", "C"], "group": ["qdii", "qdii", "gold"]})


def three_etfs(days: int = 30) -> pl.DataFrame:
    return pl.concat([synthetic(days, seed=k).with_columns(pl.lit(vt).alias("vt_symbol")) for k, vt in enumerate("ABC")])


def test_features_have_no_lookahead() -> None:
    """只给到某一时刻的数据算出的特征，与给全部数据算的在该时刻及以前逐行一致"""
    bars = three_etfs()
    full = features(bars, daily_table(bars), GROUPS)
    for cut in (datetime(2026, 1, 27, 10, 30), datetime(2026, 1, 30, 14, 0)):
        part_bars = bars.filter(pl.col("datetime") <= cut)
        part = features(part_bars, daily_table(part_bars), GROUPS)
        a = full.filter(pl.col("datetime") <= cut).select("vt_symbol", "datetime", *FEATURES)
        assert a.equals(part.select("vt_symbol", "datetime", *FEATURES)), f"截断在 {cut}"
    assert full.filter(pl.col("datetime") > datetime(2026, 1, 26)).select(FEATURES).null_count().sum_horizontal()[0] == 0


def test_labels_match_engine_exit() -> None:
    n = len(MINUTES)
    prices = [(1.0 + 0.001 * k, 1.0 + 0.001 * k) for k in range(2 * n)]
    b = bars_of(prices, days=2)
    df = pl.DataFrame({
        "vt_symbol": "A", "date": [date(2026, 1, 5 + int(d) - 1) for d in b.day], "minute": b.minute, "open": b.open,
    })
    lab = add_labels(df)
    i10 = MINUTES.index(hm(10, 0))
    fe = MINUTES.index(hm(14, 55))
    o = b.open
    assert lab["lab_h6"][i10] == pytest.approx(o[i10 + 7] / o[i10 + 1] - 1), "下一根开盘买，第 6 根后的开盘卖"
    assert lab["lab_eod"][i10] == pytest.approx(o[fe] / o[i10 + 1] - 1)
    i1440 = MINUTES.index(hm(14, 40))
    assert lab["lab_h12"][i1440] == pytest.approx(o[fe] / o[i1440 + 1] - 1), "不满 12 根就到 14:55，按那根开盘价"
    assert lab["lab_h6"][MINUTES.index(hm(14, 45))] is None, "14:40 以后没有标签"
    assert lab["lab_h6"][n - 1] is None and lab["lab_h6"][n + i10] is not None, "不跨天"


def test_engine_max_hold() -> None:
    n = len(MINUTES)
    b = bars_of([(2.0, 2.0)] * n)
    enter = np.zeros(n, dtype=bool)
    enter[5] = True
    res = simulate(b, (enter, np.zeros(n, dtype=bool), np.full(n, np.nan)), np.ones(n, bool), np.full(n, 9.9),
                   np.zeros(n), Costs(), max_hold=3)
    t = res.trades[0]
    assert (t.entry_minute, t.exit_minute, t.forced) == (MINUTES[6], MINUTES[9], False), "第 6 根买，持 3 根，第 9 根开盘卖"


def test_walk_forward_trains_on_past_only() -> None:
    days = pl.date_range(date(2025, 12, 9), date(2026, 4, 20), eager=True).to_numpy()
    ws = windows(days, first=date(2026, 2, 1))
    assert [m for m, _, _ in ws] == [date(2026, 2, 1), date(2026, 3, 1), date(2026, 4, 1)]
    for m, train, test in ws:
        assert days[train].max() < days[test].min()
        assert days[test].min() == np.datetime64(m)
