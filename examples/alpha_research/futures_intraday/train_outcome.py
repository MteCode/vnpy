"""Train cost-aware trade outcome forests without opening the later period."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

from regime_model import REGIME_FEATURES, JsonForest, export_forest, make_regime_features
from round2_research import metrics
from trade_outcome import NET_GATE_YUAN, make_events, simulate_outcomes, uniqueness_weights
from train_lgbm import HERE, load_sources
from train_regime import PARAMETERS
from train_ridge import sha, write_json

SOURCES = ["train_outcome.py", "trade_outcome.py", "regime_model.py", "train_lgbm.py", "train_regime.py",
           "train_ridge.py", "research_engine.py", "round2_research.py", "OUTCOME_STUDY.md"]


def audit_labels(frame, events):
    selected = events[events.label_net_yuan.notna()].groupby(["product", "side", "exit_reason"], sort=True).head(3)
    days = {(p, d): f for (p, d), f in frame.groupby(["product", "day"])}
    checks = []
    for row in selected.itertuples():
        daily, trades, rejections = simulate_outcomes(days[row.product, row.day], event_time=str(row.datetime), side=row.side)
        realized = float(daily.net_pnl.sum())
        if abs(realized-row.label_net_yuan) > 1e-8:
            raise AssertionError(f"Label differs from CTA: {row.product} {row.datetime} side{row.side}: {row.label_net_yuan} != {realized}")
        if len(trades) != (2 if row.entered else 0):
            raise AssertionError("Label trade count differs from CTA")
        if row.entered:
            if trades.iloc[0].datetime != row.label_start or trades.iloc[-1].datetime != row.label_end:
                raise AssertionError("Label fill time differs from CTA")
            np.testing.assert_allclose(trades.price, [row.entry_price, row.exit_price], atol=1e-10, rtol=0)
        checks.append({"product": row.product, "datetime": str(row.datetime), "side": row.side,
                       "reason": row.exit_reason, "label_net_yuan": row.label_net_yuan,
                       "cta_net_yuan": realized, "fills": len(trades), "rejections": rejections})
    return {"checks": checks, "cases": len(checks), "max_net_error": 0.0}


def forecast(models, frame):
    result = frame.copy()
    for side, column in [(1, "predicted_long_net_yuan"), (-1, "predicted_short_net_yuan")]:
        result[column] = np.nan
        mask = result.feature_ready
        if mask.any():
            result.loc[mask, column] = models[side].predict(result.loc[mask, REGIME_FEATURES])
    return result


def outcome_metrics(events, prediction, baseline):
    samples = events[events.label_net_yuan.notna()].copy()
    scores = prediction.set_index("datetime")
    samples["predicted_net_yuan"] = [scores.loc[r.datetime, "predicted_long_net_yuan" if r.side == 1 else "predicted_short_net_yuan"]
                                      for r in samples.itertuples()]
    samples["baseline_net_yuan"] = [baseline[r.side] for r in samples.itertuples()]
    error = (samples.predicted_net_yuan-samples.label_net_yuan)**2
    base_error = (samples.baseline_net_yuan-samples.label_net_yuan)**2
    entry = prediction[prediction.entry_allowed & prediction.feature_ready]
    maximum = entry[["predicted_long_net_yuan", "predicted_short_net_yuan"]].max(axis=1)
    return {"observations_both_sides": len(samples), "days": int(samples.day.nunique()),
            "actual_profitable_fraction": float(samples.label_net_yuan.gt(0).mean()),
            "zero_fill_labels": int((~samples.entered).sum()),
            "rmse_net_yuan": float(np.sqrt(error.mean())),
            "training_mean_baseline_rmse_yuan": float(np.sqrt(base_error.mean())),
            "r2_vs_training_mean": float(1-error.mean()/base_error.mean()) if base_error.mean() > 0 else None,
            "max_predicted_long_net_yuan": float(entry.predicted_long_net_yuan.max()),
            "max_predicted_short_net_yuan": float(entry.predicted_short_net_yuan.max()),
            "candidate_times_above_gate": int(maximum.gt(NET_GATE_YUAN).sum())}


def train(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training_result.json").exists():
        raise FileExistsError("Use a new --output directory for another completed training run")
    raw, days = load_sources()
    development = make_regime_features(raw[raw.day.isin(days[:120])], include_labels=False)
    events = make_events(development)
    events.to_parquet(output / "development_labels.parquet", index=False)
    audit = audit_labels(development, events)
    write_json(output / "label_cta_audit.json", audit)
    print("label audit", audit["cases"], "matched", flush=True)
    complete = events[events.label_net_yuan.notna()].copy()
    folds, prediction_frames = [], []
    for number, start in enumerate([60, 80, 100], 1):
        training = complete[complete.day.isin(days[:start-1])].copy()
        validation = development[development.day.isin(days[start:start+20])]
        if not (training.label_end < validation.datetime.min()).all():
            raise ValueError("Training label end overlaps validation")
        weights = uniqueness_weights(training)
        models = {}
        model_files = {}
        for side, name in [(1, "long"), (-1, "short")]:
            side_rows = training[training.side.eq(side)]
            model = RandomForestRegressor(**PARAMETERS)
            model.fit(side_rows[REGIME_FEATURES], side_rows.label_net_yuan, sample_weight=weights.loc[side_rows.index])
            path = output / f"fold_{number}_{name}_model.json"
            write_json(path, export_forest(model))
            restored = JsonForest(json.loads(path.read_text(encoding="utf-8")))
            np.testing.assert_allclose(model.predict(side_rows[REGIME_FEATURES]), restored.predict(side_rows[REGIME_FEATURES]), atol=1e-10, rtol=0)
            models[side] = restored
            model_files[name] = path.name
        prediction = forecast(models, validation)
        prediction["fold"] = number
        prediction_frames.append(prediction)
        comparisons = []
        for product, frame in prediction.groupby("product"):
            product_events = events[events["product"].eq(product) & events.day.isin(days[start:start+20])]
            baseline = training[training["product"].eq(product)].groupby("side").label_net_yuan.mean().to_dict()
            diagnostic = outcome_metrics(product_events, frame, baseline)
            cost_runs, rejects = {}, {}
            for stress in [1, 2, 3]:
                daily, trades, rejected = simulate_outcomes(frame, stress)
                cost_runs[str(stress)] = metrics(daily, trades, stress)
                rejects[str(stress)] = rejected
                daily.to_csv(output / f"fold_{number}_{product}_cost{stress}_daily.csv")
                trades.to_csv(output / f"fold_{number}_{product}_cost{stress}_trades.csv", index=False)
                if stress == 1:
                    chunks = [float(daily.iloc[:10].net_pnl.sum()), float(daily.iloc[10:].net_pnl.sum())]
            eligible = (cost_runs["1"]["round_trips"] >= 10 and all(r["net_pnl"] > 0 for r in cost_runs.values())
                        and all(n > 0 for n in chunks))
            comparisons.append({"product": product, "prediction": diagnostic, "cost_runs": cost_runs,
                                "rejections": rejects, "chunk_pnl": chunks, "eligible": eligible})
        fold = {"fold": number, "training_days": int(training.day.nunique()), "training_rows_both_sides": len(training),
                "training_start": str(training.day.min().date()), "training_end": str(training.day.max().date()),
                "max_training_label_end": str(training.label_end.max()), "gap_day": str(pd.Timestamp(days[start-1]).date()),
                "validation_start": str(validation.day.min().date()), "validation_end": str(validation.day.max().date()),
                "model_files": model_files, "weight_min": float(weights.min()), "weight_max": float(weights.max()),
                "validation": comparisons}
        folds.append(fold)
        print("fold", json.dumps(fold), flush=True)
    # Preserve fold-3 weights as the final research model; no validation refit.
    for name in ["long", "short"]:
        (output / f"{name}_model.json").write_bytes((output / folds[-1]["model_files"][name]).read_bytes())
    pd.concat(prediction_frames, ignore_index=True).to_parquet(output / "walk_forward_predictions.parquet", index=False)
    metadata = {"algorithm": "two direction-specific RandomForestRegressors", "target": "net yuan per one-lot potential trade",
                "features": REGIME_FEATURES, "parameters": PARAMETERS, "sklearn_version": sklearn.__version__,
                "training_days": folds[-1]["training_days"], "training_rows_both_sides": folds[-1]["training_rows_both_sides"],
                "training_end": folds[-1]["training_end"], "net_entry_gate_yuan": NET_GATE_YUAN,
                "base_round_trip_cost_yuan": 44, "later_start": str(pd.Timestamp(days[120]).date()),
                "model_sha256": {name: sha(output / f"{name}_model.json") for name in ["long", "short"]},
                "source_sha256": {name: sha(HERE / name) for name in SOURCES},
                "data_sha256": {p: sha(HERE / f"data/edb_{p}/bars.parquet") for p in ["rb", "m"]}}
    eligible = [p for p in ["rb", "m"] if all(next(v for v in f["validation"] if v["product"] == p)["eligible"] for f in folds)]
    result = {"metadata": metadata, "folds": folds, "labels_total": len(events),
              "labels_censored": int(events.label_net_yuan.isna().sum()), "label_reasons": events.exit_reason.value_counts().to_dict(),
              "label_cta_audit_cases": audit["cases"], "development_eligible_products": eligible,
              "selected_product": "cash", "qualified_for_live": False,
              "development_data_previously_used": True, "later_period_evaluated": False}
    write_json(output / "model_metadata.json", metadata)
    write_json(output / "training_result.json", result)
    print("saved", output, "eligible products", eligible, flush=True)
    return result


def inference(directory, input_path, output):
    metadata = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
    for name, checksum in metadata["source_sha256"].items():
        if sha(HERE / name) != checksum:
            raise ValueError(f"Source changed since training: {name}")
    models = {}
    for side, name in [(1, "long"), (-1, "short")]:
        path = directory / f"{name}_model.json"
        if sha(path) != metadata["model_sha256"][name]:
            raise ValueError("Model checksum mismatch")
        models[side] = JsonForest(json.loads(path.read_text(encoding="utf-8")))
    frame = pd.read_parquet(input_path)
    if "product" not in frame:
        frame["product"] = frame.vt_symbol.str.extract(r"^([a-zA-Z]+)", expand=False).str.lower()
    if not frame["product"].isin(["rb", "m"]).all():
        raise ValueError("Only rb and m are supported")
    prediction = forecast(models, make_regime_features(frame, include_labels=False))
    output.parent.mkdir(parents=True, exist_ok=True)
    prediction[["datetime", "vt_symbol", "product", "predicted_long_net_yuan", "predicted_short_net_yuan",
                "entry_allowed"]].to_parquet(output, index=False)
    print("Saved research predictions", len(prediction), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--model-directory", type=Path, default=HERE / "output/outcome_forest_v1")
    args = parser.parse_args()
    if args.predict:
        inference(args.model_directory, args.predict, args.output or args.model_directory / "predictions.parquet")
    else:
        train(args.output or HERE / "output/outcome_forest_v1")
