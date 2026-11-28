import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_lgbm import bars  # noqa: E402
from train_lgbm import FEATURES, make_features, sampled  # noqa: E402
from train_ridge import JsonRidge, export, fit  # noqa: E402


def test_serialized_ridge_matches_sklearn_and_rejects_reordered_features():
    frame = sampled(make_features(bars()))
    model = fit(frame)
    restored = JsonRidge(json.loads(json.dumps(export(model))))
    np.testing.assert_allclose(model.predict(frame[FEATURES]), restored.predict(frame[FEATURES]), atol=1e-10)
    with pytest.raises(ValueError, match="order"):
        restored.predict(frame[FEATURES[::-1]])


def test_scaler_uses_only_training_rows():
    frame = sampled(make_features(bars()))
    training = frame.iloc[:5]
    model = fit(training)
    state = export(model)
    np.testing.assert_allclose(state["mean"], training[FEATURES].mean())
    changed_validation = frame.iloc[5:][FEATURES] * 100
    model.predict(changed_validation)
    np.testing.assert_allclose(export(model)["mean"], state["mean"])


def test_native_model_rejects_invalid_scaling():
    state = export(fit(sampled(make_features(bars()))))
    state["scale"][0] = 0
    with pytest.raises(ValueError, match="numeric"):
        JsonRidge(state)
