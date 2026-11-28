import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from train_lgbm import FEATURES, entry_time_allowed, make_features, predict, simulate  # noqa: E402


def bars():
    times = pd.DatetimeIndex([])
    for start, end in [("09:01", "10:15"), ("10:31", "11:30"), ("13:31", "15:00")]:
        times = times.append(pd.date_range("2026-01-05 " + start, "2026-01-05 " + end, freq="min"))
    close = 3000 + np.arange(len(times)) * 0.5
    return pd.DataFrame({"datetime": times, "day": pd.Timestamp("2026-01-05"), "product": "m",
                         "vt_symbol": "m2605.DCE", "open": close.copy(), "high": close + 1,
                         "low": close - 1, "close": close.copy(), "volume": 100 + np.arange(len(times)),
                         "close_oi": 100_000 + np.arange(len(times))})


class FixedForecast:
    def predict(self, frame):
        return np.full(len(frame), 100.0)


def test_model_features_are_invariant_to_future_market_changes():
    raw = bars()
    first = make_features(raw)
    raw.loc[70:, ["open", "high", "low", "close", "close_oi", "volume"]] += 50
    second = make_features(raw)
    pd.testing.assert_frame_equal(first.loc[:69, FEATURES], second.loc[:69, FEATURES])


def test_training_label_uses_next_open_and_never_crosses_recess_or_date():
    raw = bars()
    frame = make_features(raw)
    ix = frame.index[frame.datetime == pd.Timestamp("2026-01-05 09:35")][0]
    expected = (raw.open.iloc[ix+31] / raw.open.iloc[ix+1] - 1) * 10_000
    assert frame.loc[ix, "label_bp"] == pytest.approx(expected)
    assert frame.loc[ix, "label_end"] == raw.datetime.iloc[ix+31]
    valid = frame[frame.label_bp.notna()]
    assert valid.day.eq(valid.label_end.dt.normalize()).all()
    assert frame.loc[frame.datetime.eq(pd.Timestamp("2026-01-05 10:05")), "label_bp"].isna().all()


def test_inference_does_not_require_future_label_columns():
    frame = make_features(bars(), include_labels=False)
    assert "label_bp" not in frame
    answer = predict(FixedForecast(), frame)
    assert answer.prediction_bp[answer.feature_ready].eq(100).all()
    assert (answer.cost_bp > 0).all()


def test_trade_gate_is_clock_based_and_does_not_inspect_future_labels():
    assert entry_time_allowed(pd.Timestamp("2026-01-05 09:35"))
    assert not entry_time_allowed(pd.Timestamp("2026-01-05 10:00"))
    assert entry_time_allowed(pd.Timestamp("2026-01-05 14:25"))
    assert not entry_time_allowed(pd.Timestamp("2026-01-05 14:30"))


def test_model_signal_replays_with_next_open_and_lot_limit():
    frame = predict(FixedForecast(), make_features(bars(), include_labels=False))
    daily, trades = simulate(frame)
    assert len(trades) == 4  # no more than two round trips per day
    assert trades.iloc[0].datetime == pd.Timestamp("2026-01-05 09:36")
    assert trades.opening.tolist() == [True, False, True, False]
    assert daily.end_pos.eq(0).all()
    assert daily.commission.sum() == 48


def test_different_day_labels_do_not_contaminate_earlier_features():
    original = bars()
    tomorrow = original.copy()
    tomorrow["datetime"] += pd.Timedelta(days=1)
    tomorrow["day"] += pd.Timedelta(days=1)
    tomorrow[["open", "high", "low", "close"]] += 100
    whole = make_features(pd.concat([original, tomorrow], ignore_index=True))
    prefix = make_features(original)
    pd.testing.assert_frame_equal(whole.loc[:224, FEATURES], prefix[FEATURES])
