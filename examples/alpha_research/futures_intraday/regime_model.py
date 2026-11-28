"""Causal regime features and a native JSON forest predictor."""
import numpy as np
import pandas as pd

from train_lgbm import FEATURES, make_features

REGIME_FEATURES = FEATURES + ["trend_efficiency_30", "volatility_regime", "volume_regime", "range_regime"]


def make_regime_features(data, include_labels=True):
    frame = make_features(data, include_labels=include_labels)
    pieces = []
    for _, day in frame.groupby(["product", "day"], sort=True):
        day = day.sort_values("datetime").copy()
        close = day.close
        change = close.pct_change()
        denominator = close.diff().abs().shift(1).rolling(30).sum().replace(0, np.nan)
        day["trend_efficiency_30"] = close.shift(1).diff(30).abs() / denominator
        day["volatility_regime"] = (change.shift(1).rolling(5).std()
                                   / change.shift(1).rolling(20).std().replace(0, np.nan))
        lag_volume = day.volume.shift(1)
        day["volume_regime"] = lag_volume.rolling(5).mean() / lag_volume.rolling(30).mean().replace(0, np.nan)
        tr = pd.concat([day.high - day.low, (day.high - close.shift()).abs(),
                        (day.low - close.shift()).abs()], axis=1).max(axis=1).shift(1)
        day["range_regime"] = tr.rolling(5).mean() / tr.rolling(20).mean().replace(0, np.nan)
        day["feature_ready"] = np.isfinite(day[REGIME_FEATURES].to_numpy()).all(axis=1)
        pieces.append(day)
    return pd.concat(pieces, ignore_index=True)


class JsonForest:
    def __init__(self, state):
        if state["features"] != REGIME_FEATURES:
            raise ValueError("Forest feature schema mismatch")
        self.trees = state["trees"]
        if not self.trees:
            raise ValueError("Empty forest")
        for tree in self.trees:
            n = len(tree["feature"])
            if not n or any(len(tree[key]) != n for key in ["threshold", "left", "right", "value"]):
                raise ValueError("Invalid tree dimensions")
            for i, feature in enumerate(tree["feature"]):
                if feature == -2:
                    if tree["left"][i] != -1 or tree["right"][i] != -1:
                        raise ValueError("Invalid leaf")
                elif not (0 <= feature < len(REGIME_FEATURES) and i < tree["left"][i] < n
                          and i < tree["right"][i] < n):
                    raise ValueError("Invalid tree topology")
            if not np.isfinite(tree["threshold"]).all() or not np.isfinite(tree["value"]).all():
                raise ValueError("Non-finite tree")
        self.arrays = [{key: np.asarray(value) for key, value in tree.items()} for tree in self.trees]

    def predict(self, frame):
        if list(frame.columns) != REGIME_FEATURES:
            raise ValueError("Forest input feature order mismatch")
        # sklearn tree prediction converts inputs to float32 before comparisons.
        x = frame.to_numpy(dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite forest input")
        total = np.zeros(len(frame))
        for tree in self.arrays:
            node = np.zeros(len(x), dtype=int)
            for _ in range(len(tree["feature"])):
                active = tree["feature"][node] >= 0
                if not active.any():
                    break
                ix = np.flatnonzero(active)
                current = node[ix]
                left = x[ix, tree["feature"][current]] <= tree["threshold"][current]
                node[ix] = np.where(left, tree["left"][current], tree["right"][current])
            else:
                raise ValueError("Tree traversal failed")
            total += tree["value"][node]
        return total / len(self.trees)


def export_forest(model):
    trees = []
    for estimator in model.estimators_:
        t = estimator.tree_
        trees.append({"feature": t.feature.tolist(), "threshold": t.threshold.tolist(),
                      "left": t.children_left.tolist(), "right": t.children_right.tolist(),
                      "value": t.value[:, 0, 0].tolist()})
    return {"algorithm": "RandomForestRegressor", "features": REGIME_FEATURES, "trees": trees}


def forecast(model, frame, baseline):
    result = frame.copy()
    result["prediction_bp"] = np.nan
    valid = result.feature_ready
    if valid.any():
        result.loc[valid, "prediction_bp"] = model.predict(result.loc[valid, REGIME_FEATURES])
    result["cost_bp"] = 44 / (result.close * 10) * 10_000
    result["baseline_bp"] = result["product"].map(baseline)
    return result
