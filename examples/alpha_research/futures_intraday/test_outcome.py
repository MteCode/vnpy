import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from regime_model import make_regime_features  # noqa: E402
from test_lgbm import bars  # noqa: E402
from trade_outcome import make_events, potential_trade, simulate_outcomes, uniqueness_weights  # noqa: E402


def shaped_bars(kind):
    raw = bars()
    i = raw.index[raw.datetime.eq(pd.Timestamp("2026-01-05 09:35"))][0]
    first = i+1
    if kind in {"stop", "profit"}:
        target = 3000.0 if kind == "stop" else 3040.0
        raw.loc[first+1:, ["open", "close"]] = target
        raw.loc[first, "close"] = target
    elif kind == "unfilled":
        raw.loc[first, "open"] = raw.loc[i, "close"]+10
    elif kind == "pending":
        raw.loc[first, "close"] = 3008.0
        raw.loc[first+1, "open"] = 3000.0
        raw.loc[first+1:, "close"] = 3020.0
        raw.loc[first+2:, "open"] = 3020.0
    raw["high"] = raw[["open", "close"]].max(axis=1)+1
    raw["low"] = raw[["open", "close"]].min(axis=1)-1
    return make_regime_features(raw, include_labels=False), i


@pytest.mark.parametrize("kind", ["time", "stop", "profit", "unfilled", "pending"])
@pytest.mark.parametrize("side", [1, -1])
def test_trade_labels_match_next_open_cta_engine(kind, side):
    frame, i = shaped_bars(kind)
    label = potential_trade(list(frame.itertuples(index=False)), i, side)
    assert np.isfinite(label["label_net_yuan"])
    daily, trades, _ = simulate_outcomes(frame, event_time=str(frame.iloc[i].datetime), side=side)
    assert daily.net_pnl.sum() == pytest.approx(label["label_net_yuan"])
    assert len(trades) == (2 if label["entered"] else 0)
    if label["entered"]:
        assert trades.iloc[0].datetime == label["label_start"]
        assert trades.iloc[-1].datetime == label["label_end"]
        np.testing.assert_allclose(trades.price, [label["entry_price"], label["exit_price"]])


def test_unfilled_entry_has_zero_outcome_and_no_commission():
    frame, i = shaped_bars("unfilled")
    label = potential_trade(list(frame.itertuples(index=False)), i, 1)
    assert not label["entered"]
    assert label["label_net_yuan"] == 0
    assert label["exit_reason"] == "not_marketable_at_open"


def test_stop_exit_remains_pending_after_rejected_close():
    frame, i = shaped_bars("pending")
    label = potential_trade(list(frame.itertuples(index=False)), i, 1)
    assert label["exit_reason"] == "stop"
    assert label["label_end"] == frame.iloc[i+3].datetime


def test_concurrency_weights_count_both_directions():
    start = pd.Timestamp("2026-01-05 09:36")
    events = pd.DataFrame({"product": ["m", "m"], "day": [start.normalize()]*2,
                           "label_start": [start, start], "label_end": [start+pd.Timedelta(minutes=4), start]})
    weights = uniqueness_weights(events)
    assert weights.mean() == pytest.approx(1)
    assert weights.iloc[0]/weights.iloc[1] == pytest.approx(1.8)


def test_labels_do_not_cross_sessions_or_day_and_features_stay_causal():
    frame, _ = shaped_bars("time")
    events = make_events(frame)
    complete = events[events.label_net_yuan.notna()]
    assert complete.day.eq(complete.label_end.dt.normalize()).all()
    assert (complete.label_end-complete.label_start).le(pd.Timedelta(minutes=30)).all()
    assert complete.groupby(["datetime", "product"]).side.nunique().eq(2).all()
    # One long and one short are alternative actions, not two accounts.
    assert set(complete.side) == {1, -1}


def test_prediction_gate_uses_net_profit_and_resolves_direction_conflict():
    frame, _ = shaped_bars("time")
    frame["predicted_long_net_yuan"] = 21.0
    frame["predicted_short_net_yuan"] = -10.0
    _, trades, _ = simulate_outcomes(frame)
    assert trades.empty
    frame["predicted_long_net_yuan"] = 100.0
    frame["predicted_short_net_yuan"] = 100.0
    _, trades, _ = simulate_outcomes(frame)
    assert trades.empty
    frame["predicted_short_net_yuan"] = -100.0
    daily, trades, _ = simulate_outcomes(frame)
    assert len(trades) == 4
    assert daily.end_pos.eq(0).all()
