"""One preregistered linear futures model; never evaluates the later period."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from round2_research import metrics
from train_lgbm import FEATURES, HERE, load_sources, make_features, predict, prediction_metrics, sampled, simulate

ALPHA = 100.0
SOURCES = ["train_ridge.py", "train_lgbm.py", "research_engine.py", "round2_research.py", "RIDGE_STUDY.md"]


def fit(frame):
    model = make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))
    model.fit(frame[FEATURES], frame.label_bp)
    return model


class JsonRidge:
    """Portable coefficients, with explicit feature-order validation."""

    def __init__(self, state):
        if state["features"] != FEATURES:
            raise ValueError("Feature order mismatch")
        self.mean = np.asarray(state["mean"], dtype=float)
        self.scale = np.asarray(state["scale"], dtype=float)
        self.coef = np.asarray(state["coef"], dtype=float)
        self.intercept = float(state["intercept"])
        if any(a.shape != (len(FEATURES),) for a in [self.mean, self.scale, self.coef]):
            raise ValueError("Invalid coefficient shape")
        if not np.isfinite(np.r_[self.mean, self.scale, self.coef, self.intercept]).all() or (self.scale <= 0).any():
            raise ValueError("Invalid numeric model parameters")

    def predict(self, frame):
        if list(frame.columns) != FEATURES:
            raise ValueError("Input feature order mismatch")
        return ((frame.to_numpy() - self.mean) / self.scale) @ self.coef + self.intercept


def export(model):
    scaler, ridge = model.steps[0][1], model.steps[1][1]
    return {"algorithm": "StandardScaler + Ridge", "alpha": ALPHA, "features": FEATURES,
            "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": ridge.coef_.tolist(), "intercept": float(ridge.intercept_)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def train(output):
    # Refuse to replace an existing completed run.
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training_result.json").exists():
        raise FileExistsError("Use a new --output directory for another run")
    data, days = load_sources()
    dev = make_features(data[data.day.isin(days[:120])])
    initial = sampled(dev[dev.day.isin(days[:80])])
    diagnostic = dev[dev.day.isin(days[81:100])]
    model = fit(initial)
    baseline = initial.groupby("product").label_bp.mean().to_dict()
    internal = predict(model, diagnostic, baseline)
    internal_metrics = {p: prediction_metrics(f) for p, f in internal.groupby("product")}
    final = sampled(dev[dev.day.isin(days[:100])])
    model = fit(final)
    state = export(model)
    write_json(output / "model.json", state)
    restored = JsonRidge(json.loads((output / "model.json").read_text(encoding="utf-8")))
    np.testing.assert_allclose(model.predict(final[FEATURES]), restored.predict(final[FEATURES]), atol=1e-10, rtol=0)
    baseline = final.groupby("product").label_bp.mean().to_dict()
    validation = predict(restored, dev[dev.day.isin(days[100:120])], baseline)
    validation.to_parquet(output / "validation_predictions.parquet", index=False)
    rows = []
    for product, frame in validation.groupby("product"):
        daily, trades = simulate(frame)
        stress_daily, stress_trades = simulate(frame, 2)
        ordinary, stressed = metrics(daily, trades), metrics(stress_daily, stress_trades, 2)
        chunks = [float(daily.iloc[:10].net_pnl.sum()), float(daily.iloc[10:].net_pnl.sum())]
        rows.append({"product": product, "prediction": prediction_metrics(frame), "trading": ordinary,
                     "stress": stressed, "chunk_pnl": chunks,
                     "eligible": ordinary["round_trips"] >= 10 and ordinary["net_pnl"] > 0
                     and all(n > 0 for n in chunks) and stressed["net_pnl"] > 0})
        daily.to_csv(output / f"validation_{product}_daily.csv")
        trades.to_csv(output / f"validation_{product}_trades.csv", index=False)
        stress_daily.to_csv(output / f"validation_{product}_stress_daily.csv")
        stress_trades.to_csv(output / f"validation_{product}_stress_trades.csv", index=False)
    metadata = {"algorithm": state["algorithm"], "alpha": ALPHA, "features": FEATURES,
                "sklearn_version": sklearn.__version__, "initial_samples": len(initial), "refit_samples": len(final),
                "training_start": str(pd.Timestamp(days[0]).date()),
                "training_end": str(pd.Timestamp(days[99]).date()),
                "validation_start": str(pd.Timestamp(days[100]).date()),
                "validation_end": str(pd.Timestamp(days[119]).date()),
                "later_start": str(pd.Timestamp(days[120]).date()),
                "training_product_mean_bp": baseline, "label_horizon_minutes": 30, "entry_cost_multiple": 1.5,
                "model_sha256": sha(output / "model.json"),
                "source_sha256": {name: sha(HERE / name) for name in SOURCES},
                "data_sha256": {p: sha(HERE / f"data/edb_{p}/bars.parquet") for p in ["rb", "m"]}}
    result = {"metadata": metadata, "internal_diagnostic": internal_metrics, "validation": rows,
              "validation_reused_from_previous_study": True,
              "later_period_evaluated": False, "qualified_for_live": False,
              "selected_product": "cash"}
    write_json(output / "model_metadata.json", metadata)
    write_json(output / "training_result.json", result)
    pd.DataFrame({"feature": FEATURES, "standardized_coefficient": state["coef"]}).to_csv(output / "coefficients.csv", index=False)
    print(json.dumps(result, indent=2), flush=True)
    return result


def inference(directory, input_path, output):
    metadata = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
    if sha(directory / "model.json") != metadata["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    for name in SOURCES:
        if sha(HERE / name) != metadata["source_sha256"][name]:
            raise ValueError(f"Source checksum mismatch: {name}")
    frame = pd.read_parquet(input_path)
    if "product" not in frame:
        frame["product"] = frame.vt_symbol.str.extract(r"^([a-zA-Z]+)", expand=False).str.lower()
    if not frame["product"].isin(["rb", "m"]).all():
        raise ValueError("Only rb and m are supported")
    model = JsonRidge(json.loads((directory / "model.json").read_text(encoding="utf-8")))
    predictions = predict(model, make_features(frame, include_labels=False), metadata["training_product_mean_bp"])
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions[["datetime", "vt_symbol", "product", "prediction_bp", "cost_bp", "entry_allowed"]].to_parquet(output, index=False)
    print(f"Saved {len(predictions)} research predictions to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--model-directory", type=Path, default=HERE / "output/ridge_v1")
    args = parser.parse_args()
    if args.predict:
        inference(args.model_directory, args.predict, args.output or args.model_directory / "predictions.parquet")
    else:
        train(args.output or HERE / "output/ridge_v1")


if __name__ == "__main__":
    main()
