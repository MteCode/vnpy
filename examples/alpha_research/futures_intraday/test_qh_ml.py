"""Unit tests use synthetic inputs only, without QMT or a brokerage account."""

import numpy as np
import pandas as pd
import pytest

from qh_ml import pick, simulate, splits
from qh_ml_data import choose, transform


def test_missing_leader_not_replaced():
    days = pd.date_range("2026-08-03", periods=3)
    vols = {"rb2701": pd.Series([4000, 10000], index=days[[0, 2]])}
    assert list(choose(vols, days, {days[1]: "rb2610"})) == []
    assert list(choose(vols, days)) == [(days[1], "rb2701")]


def test_no_future_price_or_volume():
    idx = pd.date_range("2026-11-02 09:05", periods=15, freq="5min")
    bars = pd.DataFrame(
        dict(open=100, high=102, low=99, close=101, volume=600, oi=np.arange(15) + 800),
        index=idx,
    )
    before = transform(bars, "rb")[1]
    assert len(before) == 1
    bars.iloc[12:] *= 9
    pd.testing.assert_frame_equal(before, transform(bars, "rb")[1])
    assert transform(bars.iloc[1:], "rb")[1].empty


def test_monthly_purge():
    days = pd.bdate_range("2026-04-01", "2026-09-04")
    x = pd.DataFrame(dict(day=days, filled=True))
    folds = list(splits(x, days))
    assert len(folds) == 2
    for _, train, test in folds:
        assert days.get_loc(test.day.min()) - days.get_loc(train.day.max()) == 2


def example():
    return pd.DataFrame(
        dict(
            day=pd.Timestamp("2026-08-03"),
            month="2026-08",
            symbol=["sn2701", "rb2701", "hc2701"],
            market="SF",
            product=["sn", "rb", "hc"],
            mark=[300000, 3000, 3200],
            tick=[10, 1, 1],
            unit=[1, 10, 10],
            lgb=[45, -25, 18],
            without_sn=[np.nan, -12, 10],
            filled=True,
            entry=3000,
            exit=3010,
            gross=100,
            cost=20,
        )
    )


def test_margin_no_future_ranking_and_control():
    x = example()
    assert [r.symbol for r in pick(x, "lgb", 25000)] == ["rb2701", "hc2701"]
    assert [r.symbol for r in pick(x, "lgb", 75000)] == ["sn2701", "rb2701"]
    assert [r.symbol for r in pick(x, "without_sn", 75000)] == ["rb2701", "hc2701"]
    x.loc[1, "filled"] = False
    with pytest.raises(ValueError, match="Unverified"):
        simulate(x, x.day.unique(), "lgb", 50000)


def test_first_day_drawdown_and_stress():
    x = example()
    days, trades = simulate(x, x.day.unique(), "lgb", 50000)
    assert len(trades) == 2
    assert days.iloc[0].equity == 49960
    assert days.iloc[0].stress == 49920
    assert days.iloc[0].drawdown == pytest.approx(-40 / 50000)
