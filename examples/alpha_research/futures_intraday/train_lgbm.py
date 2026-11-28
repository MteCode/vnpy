"""Train one pooled LightGBM model with a locked chronological research protocol."""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from vnpy.trader.constant import Offset
from vnpy_ctastrategy.template import CtaTemplate

from research_engine import FuturesEngine
from round2_research import SPEC, metrics

HERE = Path(__file__).parent
FEATURES = ["return_1", "return_5", "return_15", "return_30", "volatility_5", "volatility_20",
            "price_z_20", "price_z_60", "range_position", "volume_ratio", "oi_change_5",
            "volume_to_oi", "body", "upper_wick", "lower_wick", "atr_bp", "day_return",
            "vwap_distance", "time_sin", "time_cos", "product_id"]
PARAMETERS = {"objective": "regression", "n_estimators": 500, "learning_rate": 0.03,
              "max_depth": 3, "num_leaves": 7, "min_child_samples": 150, "reg_lambda": 20,
              "reg_alpha": 0.1, "colsample_bytree": 0.9, "random_state": 42, "n_jobs": 4,
              "deterministic": True, "force_col_wise": True, "verbosity": -1}


def entry_time_allowed(dt):
    clock = dt.strftime("%H:%M")
    finish = dt + pd.Timedelta(minutes=31)
    for start, end in [("09:01", "10:11"), ("10:31", "11:26"), ("13:31", "14:56")]:
        if start <= clock <= end:
            return finish.strftime("%H:%M") <= end and finish.date() == dt.date()
    return False


def make_features(data, include_labels=True):
    output = []
    for (product, _), day in data.groupby(["product", "day"], sort=True):
        day = day.sort_values("datetime").copy()
        close = day.close
        spread = (day.high - day.low).replace(0, np.nan)
        changes = close.pct_change()
        for n in [1, 5, 15, 30]:
            day[f"return_{n}"] = close.pct_change(n) * 10_000
        for n in [5, 20]:
            day[f"volatility_{n}"] = changes.rolling(n).std() * 10_000
        for n in [20, 60]:
            mean = close.rolling(n, min_periods=20).mean()
            std = close.rolling(n, min_periods=20).std().replace(0, np.nan)
            day[f"price_z_{n}"] = (close - mean) / std
        high, low = day.high.shift().rolling(20).max(), day.low.shift().rolling(20).min()
        day["range_position"] = (close - low) / (high - low).replace(0, np.nan)
        day["volume_ratio"] = day.volume / day.volume.shift().rolling(20).mean().replace(0, np.nan)
        oi = day.close_oi.replace(0, np.nan)
        day["oi_change_5"] = oi.pct_change(5, fill_method=None) * 10_000
        day["volume_to_oi"] = day.volume / oi
        day["body"] = ((close - day.open) / spread).fillna(0)
        day["upper_wick"] = ((day.high - day[["open", "close"]].max(axis=1)) / spread).fillna(0)
        day["lower_wick"] = ((day[["open", "close"]].min(axis=1) - day.low) / spread).fillna(0)
        tr = pd.concat([day.high - day.low, (day.high - close.shift()).abs(),
                        (day.low - close.shift()).abs()], axis=1).max(axis=1)
        day["atr"] = tr.rolling(20).mean()
        day["atr_bp"] = day.atr / close * 10_000
        day["day_return"] = (close / day.open.iloc[0] - 1) * 10_000
        typical = (day.high + day.low + close) / 3
        vwap = (typical * day.volume).cumsum() / day.volume.cumsum().replace(0, np.nan)
        day["vwap_distance"] = (close / vwap - 1) * 10_000
        minute = day.datetime.dt.hour * 60 + day.datetime.dt.minute - 9 * 60
        day["time_sin"], day["time_cos"] = np.sin(minute / 360 * 2*np.pi), np.cos(minute / 360 * 2*np.pi)
        day["product_id"] = 0 if product == "rb" else 1
        day["entry_allowed"] = [entry_time_allowed(dt) and dt.minute % 5 == 0 for dt in day.datetime]
        day["feature_ready"] = np.isfinite(day[FEATURES].to_numpy()).all(axis=1)
        if include_labels:
            entry_dt, exit_dt = day.datetime.shift(-1), day.datetime.shift(-31)
            valid = (entry_dt - day.datetime == pd.Timedelta(minutes=1)) & (
                exit_dt - entry_dt == pd.Timedelta(minutes=30)) & day.entry_allowed
            day["label_bp"] = ((day.open.shift(-31) / day.open.shift(-1) - 1) * 10_000).where(valid)
            day["label_end"] = exit_dt.where(valid)
        output.append(day)
    result = pd.concat(output, ignore_index=True)
    result["upper_limit"], result["lower_limit"] = np.nan, np.nan
    result["session_last"] = result.datetime.dt.strftime("%H:%M").isin(["10:15", "11:30", "15:00"])
    return result


def load_sources():
    pieces = []
    for product in ["rb", "m"]:
        frame = pd.read_parquet(HERE / f"data/edb_{product}/bars.parquet")
        frame["product"] = product
        pieces.append(frame)
    data = pd.concat(pieces, ignore_index=True)
    common = sorted(set(pieces[0].day.unique()).intersection(pieces[1].day.unique()))
    if len(common) < 160:
        raise ValueError("At least 160 common complete trading days are needed")
    return data[data.day.isin(common)], common


def sampled(frame):
    return frame[frame.feature_ready & frame.entry_allowed & frame.label_bp.notna()].copy()


def predict(model, frame, baseline_by_product=None):
    result = frame.copy()
    result["prediction_bp"] = np.nan
    valid = result.feature_ready
    if valid.any():
        result.loc[valid, "prediction_bp"] = model.predict(result.loc[valid, FEATURES])
    # The gate uses observable current prices, never labels or future opens.
    result["cost_bp"] = (24 + 20) / (result.close * 10) * 10_000
    result["baseline_bp"] = result["product"].map(baseline_by_product or {}).fillna(0.0)
    return result


class ModelStrategy(CtaTemplate):
    def on_init(self):
        self.day = None
        self.entries = 0
        self.cooldown = 0
        self.entry = 0
        self.held = 0
        self.planned_stop = 20
        self.stop_distance = 20

    def on_bar(self, bar):
        self.cancel_all()
        engine = self.cta_engine
        row = engine.frame.loc[bar.datetime]
        if self.day != bar.datetime.date():
            self.day, self.entries, self.cooldown = bar.datetime.date(), 0, 0
        self.cooldown = max(0, self.cooldown - 1)
        if self.pos:
            self.held += 1
            if (engine.must_flatten(bar.datetime) or engine.day_halted or self.held >= 30
                    or self.pos * (bar.close_price - self.entry) <= -self.stop_distance):
                if self.pos > 0:
                    self.sell(bar.close_price - 3, 1)
                else:
                    self.cover(bar.close_price + 3, 1)
            return
        if (self.entries >= 2 or self.cooldown or engine.day_halted or not row.entry_allowed
                or not np.isfinite(row.prediction_bp) or not np.isfinite(row.atr) or bar.volume <= 0):
            return
        self.planned_stop = min(20, max(8, math.ceil(2 * row.atr)))
        if row.prediction_bp > 1.5 * row.cost_bp:
            self.buy(bar.close_price + 3, 1)
        elif row.prediction_bp < -1.5 * row.cost_bp:
            self.short(bar.close_price - 3, 1)

    def on_trade(self, trade):
        if trade.offset == Offset.OPEN:
            self.entry, self.held, self.stop_distance = trade.price, 0, self.planned_stop
            self.entries += 1
        else:
            self.cooldown = 11


def simulate(frame, stress=1):
    spec = dict(SPEC, sessions=[["09:01", "10:15"], ["10:31", "11:30"], ["13:31", "15:00"]])
    engine = FuturesEngine(frame, {}, spec, cost_multiplier=stress)
    engine.add_strategy(ModelStrategy, {})
    daily, trades = engine.results()
    return daily, trades


def prediction_metrics(frame):
    valid = sampled(frame)
    if valid.empty:
        return {"observations": 0}
    error = valid.prediction_bp - valid.label_bp
    benchmark = float((valid.label_bp ** 2).mean())
    mean_benchmark = float(((valid.label_bp - valid.baseline_bp) ** 2).mean())
    ic = float(valid.prediction_bp.corr(valid.label_bp, method="spearman"))
    return {"observations": len(valid), "days": int(valid.day.nunique()),
            "rmse_bp": float(np.sqrt((error**2).mean())), "zero_prediction_rmse_bp": float(np.sqrt(benchmark)),
            "out_of_sample_r2_vs_zero": float(1 - (error**2).mean()/benchmark) if benchmark else None,
            "training_product_mean_rmse_bp": float(np.sqrt(mean_benchmark)),
            "r2_vs_training_product_mean": float(1 - (error**2).mean()/mean_benchmark) if mean_benchmark else None,
            "rank_ic": ic if np.isfinite(ic) else None,
            "prediction_abs_max_bp": float(valid.prediction_bp.abs().max()),
            "label_std_bp": float(valid.label_bp.std()), "median_cost_bp": float(valid.cost_bp.median()),
            "cost_gate_exceedances": int((valid.prediction_bp.abs() > 1.5 * valid.cost_bp).sum())}


def train(output):
    output.mkdir(parents=True, exist_ok=True)
    data, days = load_sources()
    # No later-period feature/label generation occurs during training/selection.
    development = make_features(data[data.day.isin(days[:120])])
    initial = sampled(development[development.day.isin(days[:80])])
    stopping = sampled(development[development.day.isin(days[81:100])])
    if len(initial) < 1000 or len(stopping) < 200:
        raise ValueError("Insufficient valid training / early-stopping observations")
    initial_model = lgb.LGBMRegressor(**PARAMETERS)
    evaluation = ({"eval_X": stopping[FEATURES], "eval_y": stopping.label_bp}
                  if "eval_X" in inspect.signature(initial_model.fit).parameters else
                  {"eval_set": [(stopping[FEATURES], stopping.label_bp)]})
    initial_model.fit(initial[FEATURES], initial.label_bp, **evaluation,
                      callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)])
    iterations = max(1, initial_model.best_iteration_)
    final_training = sampled(development[development.day.isin(days[:100])])
    baseline_by_product = final_training.groupby("product").label_bp.mean().to_dict()
    model = lgb.LGBMRegressor(**dict(PARAMETERS, n_estimators=iterations))
    model.fit(final_training[FEATURES], final_training.label_bp)
    model.booster_.save_model(str(output / "model.txt"))
    # Use native text serialization; no unsafe unpickling is required for inference.
    restored = lgb.Booster(model_file=str(output / "model.txt"))
    probe = final_training[FEATURES].iloc[:20]
    if not np.allclose(model.predict(probe), restored.predict(probe), rtol=0, atol=1e-10):
        raise AssertionError("Saved model predictions differ from fitted model")
    importance = pd.DataFrame({"feature": FEATURES,
                               "gain": model.booster_.feature_importance(importance_type="gain")}).sort_values("gain", ascending=False)
    importance.to_csv(output / "feature_importance.csv", index=False)
    metadata = {"algorithm": "LightGBM regressor", "features": FEATURES, "parameters": PARAMETERS,
                "best_iteration": iterations, "initial_samples": len(initial),
                "early_stopping_samples": len(stopping), "refit_samples": len(final_training),
                "training_first": str(pd.Timestamp(days[0]).date()),
                "initial_training_end": str(pd.Timestamp(days[79]).date()),
                "gap_day": str(pd.Timestamp(days[80]).date()),
                "early_stopping_start": str(pd.Timestamp(days[81]).date()),
                "refit_training_end": str(pd.Timestamp(days[99]).date()),
                "validation_start": str(pd.Timestamp(days[100]).date()),
                "validation_end": str(pd.Timestamp(days[119]).date()),
                "untouched_later_start": str(pd.Timestamp(days[120]).date()),
                "label_horizon_minutes": 30, "label_unit": "basis points of gross price return",
                "entry_cost_multiple": 1.5, "lightgbm_version": lgb.__version__,
                "training_product_mean_bp": baseline_by_product,
                "model_sha256": hashlib.sha256((output / "model.txt").read_bytes()).hexdigest(),
                "source_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                                  for name in ["train_lgbm.py", "research_engine.py", "MODEL_STUDY.md"]},
                "data_sha256": {product: hashlib.sha256((HERE / f"data/edb_{product}/bars.parquet").read_bytes()).hexdigest()
                                for product in ["rb", "m"]}}
    (output / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("trained", json.dumps(metadata, ensure_ascii=False), flush=True)
    validation = predict(restored, development[development.day.isin(days[100:120])], baseline_by_product)
    validation.to_parquet(output / "validation_predictions.parquet", index=False)
    comparisons = []
    for product, frame in validation.groupby("product"):
        daily, trades = simulate(frame)
        ordinary = metrics(daily, trades)
        stress_daily, stress_trades = simulate(frame, 2)
        stressed = metrics(stress_daily, stress_trades, 2)
        chunks = [float(daily.iloc[:10].net_pnl.sum()), float(daily.iloc[10:].net_pnl.sum())]
        row = {"product": product, "prediction": prediction_metrics(frame),
               "trading": ordinary, "stress": stressed, "chunk_pnl": chunks,
               "eligible": ordinary["round_trips"] >= 10 and ordinary["net_pnl"] > 0
                           and all(value > 0 for value in chunks) and stressed["net_pnl"] > 0}
        comparisons.append(row)
        daily.to_csv(output / f"validation_{product}_daily.csv")
        trades.to_csv(output / f"validation_{product}_trades.csv", index=False)
        print("validation", json.dumps(row), flush=True)
    eligible = sorted([r for r in comparisons if r["eligible"]], key=lambda r: r["trading"]["sharpe"], reverse=True)
    selection = {"selected_product": eligible[0]["product"] if eligible else "cash",
                 "gate_locked_before_later_period": True, "validation": comparisons,
                 "qualified_for_live": False}
    (output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    if eligible:
        product = selection["selected_product"]
        holdout = data[(data["product"] == product) & data.day.isin(days[120:])]
        frame = predict(restored, make_features(holdout), baseline_by_product)
        frame.to_parquet(output / "holdout_predictions.parquet", index=False)
        selection["holdout_prediction"] = prediction_metrics(frame)
        for cost, label in [(1, "holdout"), (2, "holdout_stress")]:
            daily, trades = simulate(frame, cost)
            selection[label] = metrics(daily, trades, cost)
            daily.to_csv(output / f"{label}_daily.csv")
            trades.to_csv(output / f"{label}_trades.csv", index=False)
        selection["holdout_previously_seen"] = product == "rb"
    else:
        selection["later_period_evaluated"] = False
    (output / "training_result.json").write_text(json.dumps({"metadata": metadata, "evaluation": selection}, indent=2), encoding="utf-8")
    print("result", json.dumps(selection, indent=2), flush=True)
    return metadata, selection


def inference(model_directory, data_path, output):
    metadata = json.loads((model_directory / "model_metadata.json").read_text(encoding="utf-8"))
    model_path = model_directory / "model.txt"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    if metadata["features"] != FEATURES:
        raise ValueError("Feature schema differs from the trained model")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != metadata["source_sha256"]["train_lgbm.py"]:
        raise ValueError("Feature/inference code differs from the trained model snapshot")
    frame = pd.read_parquet(data_path)
    if "product" not in frame:
        code = frame.vt_symbol.str.split(".").str[0].str.extract(r"^([a-zA-Z]+)", expand=False).str.lower()
        if not code.isin(["rb", "m"]).all():
            raise ValueError("Only rb and m are supported by this model")
        frame["product"] = code
    predictions = predict(lgb.Booster(model_file=str(model_path)), make_features(frame, include_labels=False),
                          metadata["training_product_mean_bp"])
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions[["datetime", "vt_symbol", "product", "prediction_bp", "cost_bp", "entry_allowed"]].to_parquet(output, index=False)
    print(f"Saved {len(predictions)} research predictions to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--model-directory", type=Path, default=HERE / "output/lgbm_v1")
    args = parser.parse_args()
    if args.predict:
        inference(args.model_directory, args.predict, args.output or args.model_directory / "predictions.parquet")
    else:
        train(args.output or HERE / "output/lgbm_v1")


if __name__ == "__main__":
    main()
