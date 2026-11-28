import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from round2_research import CANDIDATES, factors, metrics, simulate  # noqa: E402


def fixture_bars():
    times = pd.date_range("2026-01-05 09:01", periods=100, freq="min")
    close = np.full(100, 3000.0)
    return pd.DataFrame({"datetime": times, "day": pd.Timestamp("2026-01-05"),
                         "vt_symbol": "rb2605.SHFE", "open": close.copy(), "close": close.copy(),
                         "high": close + 2, "low": close - 2, "volume": 100})


def test_twelve_candidates_are_fixed_and_unique():
    assert len(CANDIDATES) == 12
    assert len({c["name"] for c in CANDIDATES}) == 12


def test_future_changes_cannot_change_earlier_features():
    raw = fixture_bars()
    raw.loc[:, "close"] += np.sin(np.arange(len(raw)))
    first = factors(raw)
    raw.loc[70:, ["open", "high", "low", "close"]] += 50
    second = factors(raw)
    pd.testing.assert_frame_equal(first.iloc[:70], second.iloc[:70])


def test_opening_range_is_not_visible_until_window_has_closed():
    data = factors(fixture_bars())
    assert data.upper_30.iloc[:30].isna().all()
    assert data.upper_30.iloc[30] == 3002


def test_opening_signal_executes_next_open_and_costs_reconcile():
    raw = fixture_bars()
    raw.loc[20:, ["open", "close"]] = 3006
    raw.loc[20:, "high"] = 3007
    raw.loc[20:, "low"] = 3005
    data = factors(raw)
    candidate = next(c for c in CANDIDATES if c["name"] == "opening_range_15_30")
    engine, daily, trades = simulate(data, candidate)
    assert len(trades) == 2
    assert trades.iloc[0].datetime == raw.iloc[21].datetime
    assert trades.iloc[0].price == 3007
    result = metrics(daily, trades)
    assert result["gross_before_cost"] == 0
    assert result["net_pnl"] == -44
    assert engine.strategy.pos == 0
