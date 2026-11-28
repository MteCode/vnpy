import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).parent))
from regime_model import REGIME_FEATURES, JsonForest, export_forest, forecast, make_regime_features  # noqa: E402
from research_engine import FuturesEngine  # noqa: E402
from round2_research import SPEC  # noqa: E402
from test_lgbm import bars  # noqa: E402
from train_lgbm import sampled, simulate  # noqa: E402
from train_regime import walk_forward_splits  # noqa: E402
from vnpy_regime_forest import RegimeForestStrategy  # noqa: E402


def test_regime_features_exclude_future_and_current_bar():
    raw = bars()
    original = make_regime_features(raw, include_labels=False)
    raw.loc[70:, ["open", "high", "low", "close", "volume"]] += 100
    changed = make_regime_features(raw, include_labels=False)
    pd.testing.assert_frame_equal(original.loc[:69, REGIME_FEATURES], changed.loc[:69, REGIME_FEATURES])
    pd.testing.assert_series_equal(original.loc[70, REGIME_FEATURES[-4:]], changed.loc[70, REGIME_FEATURES[-4:]])


def test_native_forest_matches_sklearn_and_checks_tree_topology():
    frame = sampled(make_regime_features(bars()))
    model = RandomForestRegressor(n_estimators=3, max_depth=3, min_samples_leaf=2, random_state=42)
    model.fit(frame[REGIME_FEATURES], frame.label_bp)
    state = export_forest(model)
    native = JsonForest(json.loads(json.dumps(state)))
    np.testing.assert_allclose(native.predict(frame[REGIME_FEATURES]), model.predict(frame[REGIME_FEATURES]), atol=1e-10)
    state["trees"][0]["left"][0] = 0
    with pytest.raises(ValueError, match="topology|leaf"):
        JsonForest(state)


def test_walk_forward_panel_keeps_whole_dates_and_purges_actual_label_end():
    days = list(pd.bdate_range("2026-01-01", periods=120))
    panel = pd.DataFrame([{"product": p, "day": d, "datetime": d + pd.Timedelta(hours=9, minutes=35),
                           "label_end": d + pd.Timedelta(hours=10, minutes=6), "feature_ready": True,
                           "entry_allowed": True, "label_bp": 0.0} for p in ["rb", "m"] for d in days])
    splits = list(walk_forward_splits(panel, days))
    assert [len(train) for _, train, _ in splits] == [118, 158, 198]
    for start, train, validation in splits:
        assert not train.day.isin([days[start-1]]).any()
        assert set(validation.day) == set(days[start:start+20])
        assert train.label_end.max() < validation.datetime.min()
    panel.loc[0, "label_end"] = days[60] + pd.Timedelta(hours=10)
    with pytest.raises(ValueError, match="overlap"):
        list(walk_forward_splits(panel, days))


def test_streaming_strategy_matches_batch_forecasts_and_next_open_trades(tmp_path):
    state = {"features": REGIME_FEATURES, "trees": [{"feature": [-2], "threshold": [-2.0],
             "left": [-1], "right": [-1], "value": [100.0]}]}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(state))
    frame = forecast(JsonForest(state), make_regime_features(bars(), include_labels=False), {"m": 0.0})
    batch_daily, batch_trades = simulate(frame)
    spec = dict(SPEC, sessions=[["09:01", "10:15"], ["10:31", "11:30"], ["13:31", "15:00"]])
    engine = FuturesEngine(frame, {}, spec)
    for bar, row in zip(engine.history_data, frame.itertuples(), strict=True):
        bar.open_interest = row.close_oi
    engine.add_strategy(RegimeForestStrategy, {"model_file": str(path), "bar_timestamp": "end",
                        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    stream_daily, stream_trades = engine.results()
    pd.testing.assert_frame_equal(batch_trades, stream_trades)
    np.testing.assert_allclose(batch_daily.net_pnl, stream_daily.net_pnl)
    assert len(stream_trades) == 4
    assert stream_trades.iloc[0].datetime == pd.Timestamp("2026-01-05 09:36")
    assert stream_daily.end_pos.eq(0).all()


def test_forest_rejects_reordered_or_nonfinite_input():
    state = {"features": REGIME_FEATURES, "trees": [{"feature": [-2], "threshold": [-2.0],
             "left": [-1], "right": [-1], "value": [0.0]}]}
    model = JsonForest(state)
    x = pd.DataFrame(np.zeros((1, len(REGIME_FEATURES))), columns=REGIME_FEATURES)
    with pytest.raises(ValueError, match="order"):
        model.predict(x[REGIME_FEATURES[::-1]])
    x.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.predict(x)
