"""Fixed regime forest with day-based purged walk-forward research."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

from regime_model import REGIME_FEATURES, JsonForest, export_forest, forecast, make_regime_features
from round2_research import metrics
from train_lgbm import HERE, load_sources, prediction_metrics, sampled, simulate
from train_ridge import sha, write_json

PARAMETERS = {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 50,
              "max_features": 0.8, "bootstrap": True, "random_state": 42, "n_jobs": 4}
SOURCES = ["train_regime.py", "regime_model.py", "vnpy_regime_forest.py", "build_regime_delivery.py",
           "train_lgbm.py", "train_ridge.py", "research_engine.py", "round2_research.py", "REGIME_STUDY.md"]


def walk_forward_splits(frame, days):
    for start in [60, 80, 100]:
        train = sampled(frame[frame.day.isin(days[:start-1])])
        validation = frame[frame.day.isin(days[start:start+20])].copy()
        if train.empty or validation.empty or not (train.label_end < validation.datetime.min()).all():
            raise ValueError("Empty split or training label overlaps validation")
        if train.day.max() >= pd.Timestamp(days[start-1]):
            raise ValueError("Isolation day leaked into training")
        yield start, train, validation


def train(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training_result.json").exists():
        raise FileExistsError("Use a new output directory for another run")
    data, days = load_sources()
    # No features, labels or predictions are generated on later days.
    dev = make_regime_features(data[data.day.isin(days[:120])])
    folds, predictions = [], []
    for number, (start, training, validation) in enumerate(walk_forward_splits(dev, days), 1):
        model = RandomForestRegressor(**PARAMETERS).fit(training[REGIME_FEATURES], training.label_bp)
        state = export_forest(model)
        write_json(output / f"fold_{number}_model.json", state)
        restored = JsonForest(json.loads((output / f"fold_{number}_model.json").read_text(encoding="utf-8")))
        np.testing.assert_allclose(model.predict(training[REGIME_FEATURES]), restored.predict(training[REGIME_FEATURES]),
                                   rtol=0, atol=1e-10)
        baseline = training.groupby("product").label_bp.mean().to_dict()
        validation = forecast(restored, validation, baseline)
        validation["fold"] = number
        predictions.append(validation)
        comparisons = []
        for product, frame in validation.groupby("product"):
            costs = {}
            for cost in [1, 2, 3]:
                daily, trades = simulate(frame, cost)
                costs[str(cost)] = metrics(daily, trades, cost)
                daily.to_csv(output / f"fold_{number}_{product}_cost{cost}_daily.csv")
                trades.to_csv(output / f"fold_{number}_{product}_cost{cost}_trades.csv", index=False)
                if cost == 1:
                    chunks = [float(daily.iloc[:10].net_pnl.sum()), float(daily.iloc[10:].net_pnl.sum())]
            eligible = (costs["1"]["round_trips"] >= 10 and all(c["net_pnl"] > 0 for c in costs.values())
                        and all(value > 0 for value in chunks))
            comparisons.append({"product": product, "prediction": prediction_metrics(frame),
                                "cost_runs": costs, "chunk_pnl": chunks, "eligible": eligible})
        fold = {"fold": number, "training_days": training.day.nunique(), "training_samples": len(training),
                "training_start": str(training.day.min().date()), "training_end": str(training.day.max().date()),
                "gap_day": str(pd.Timestamp(days[start-1]).date()),
                "validation_start": str(validation.day.min().date()), "validation_end": str(validation.day.max().date()),
                "label_end_max": str(training.label_end.max()), "validation": comparisons}
        folds.append(fold)
        print("fold", json.dumps(fold, default=int), flush=True)
    # Final saved research model is fold 3, not a refit using validation labels.
    write_json(output / "model.json", state)
    pd.concat(predictions, ignore_index=True).to_parquet(output / "walk_forward_predictions.parquet", index=False)
    metadata = {"algorithm": "RandomForestRegressor", "features": REGIME_FEATURES, "parameters": PARAMETERS,
                "sklearn_version": sklearn.__version__, "training_days": folds[-1]["training_days"],
                "training_samples": folds[-1]["training_samples"], "training_end": folds[-1]["training_end"],
                "training_product_mean_bp": baseline, "label_horizon_minutes": 30,
                "later_start": str(pd.Timestamp(days[120]).date()), "model_sha256": sha(output / "model.json"),
                "source_sha256": {name: sha(HERE / name) for name in SOURCES},
                "data_sha256": {p: sha(HERE / f"data/edb_{p}/bars.parquet") for p in ["rb", "m"]}}
    eligible = [p for p in ["rb", "m"] if all(next(x for x in fold["validation"] if x["product"] == p)["eligible"] for fold in folds)]
    result = {"metadata": metadata, "folds": folds, "development_eligible_products": eligible,
              "selected_product": "cash", "qualified_for_live": False,
              "development_data_previously_used": True, "later_period_evaluated": False}
    write_json(output / "model_metadata.json", metadata)
    write_json(output / "training_result.json", result)
    print("saved", output, "development_eligible_products", eligible, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "output/regime_forest_v1")
    train(parser.parse_args().output)
