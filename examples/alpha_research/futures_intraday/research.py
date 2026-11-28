"""Causal intraday factors, rolling train/validation/test and vn.py replay.

Input contains ONE product and one actual execution contract per date.
All timestamps are minute END times in Asia/Shanghai, daytime sessions only.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research_engine import FuturesEngine

FEATURES = ["momentum_5", "momentum_20", "range_position", "volume_ratio", "volatility"]
CANDIDATES = ["momentum", "breakout", "reversal", "ridge"]


def validate_spec(spec):
    required = ["product", "exchange", "size", "pricetick", "margin_rate", "open_fixed", "open_rate",
                "close_today_fixed", "close_today_rate", "slippage_ticks", "stop_ticks", "sessions",
                "flatten_at", "max_margin_fraction", "risk_fraction", "daily_loss_fraction",
                "parameter_source", "verified_at"]
    missing = [k for k in required if k not in spec or spec[k] is None or spec[k] == ""]
    if missing:
        raise ValueError(f"Missing broker/product parameters: {missing}")
    if not re.fullmatch(r"[A-Za-z]+", spec["product"]):
        raise ValueError("product must be a futures product code")
    if spec["exchange"] not in {"SHFE", "DCE", "CZCE", "INE", "GFEX", "CFFEX"}:
        raise ValueError("Unsupported futures exchange")
    for name in ["size", "pricetick", "stop_ticks"]:
        if not math.isfinite(float(spec[name])) or spec[name] <= 0:
            raise ValueError(f"{name} must be positive")
    for name in ["margin_rate", "max_margin_fraction", "risk_fraction", "daily_loss_fraction"]:
        if not math.isfinite(float(spec[name])) or not 0 < spec[name] <= 1:
            raise ValueError(f"Invalid fraction: {name}")
    for name in ["open_fixed", "open_rate", "close_today_fixed", "close_today_rate", "slippage_ticks"]:
        if not math.isfinite(float(spec[name])) or spec[name] < 0:
            raise ValueError(f"Invalid cost: {name}")
    if spec["slippage_ticks"] < 1:
        raise ValueError("At least one tick per side is required for this research")
    if not spec["sessions"]:
        raise ValueError("Explicit daytime trading sessions are required")
    previous_end = "00:00"
    for start, end in spec["sessions"]:
        pd.to_datetime(start, format="%H:%M")
        pd.to_datetime(end, format="%H:%M")
        if not "08:00" < start < end <= "15:30" or start <= previous_end:
            raise ValueError("Sessions must be ordered daytime intervals")
        previous_end = end
    pd.to_datetime(spec["flatten_at"], format="%H:%M")
    pd.to_datetime(spec["verified_at"], errors="raise")


def prepare_data(frame, spec):
    """Reject ambiguous timing, continuous contracts, overlaps and incomplete sessions."""
    validate_spec(spec)
    needed = ["datetime", "vt_symbol", "selection_asof", "open", "high", "low", "close", "volume",
              "upper_limit", "lower_limit"]
    missing = set(needed) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = frame[needed].copy()
    data["datetime"] = pd.to_datetime(data.datetime, errors="raise")
    data["selection_asof"] = pd.to_datetime(data.selection_asof, errors="raise")
    for name in ["datetime", "selection_asof"]:
        if data[name].isna().any():
            raise ValueError("Missing timestamps")
        if data[name].dt.tz is not None:
            data[name] = data[name].dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    if data.empty or data.datetime.duplicated().any():
        raise ValueError("No data, duplicate timestamps, or multiple contracts at one timestamp")
    if not data.datetime.is_monotonic_increasing:
        raise ValueError("Input must already be sorted by datetime")
    if (data.datetime.dt.second.ne(0) | data.datetime.dt.microsecond.ne(0)).any():
        raise ValueError("Expected exact minute END timestamps")
    suffix = re.escape(spec["exchange"])
    product = re.escape(spec["product"])
    if not data.vt_symbol.str.fullmatch(product + r"\d{3,4}\." + suffix, case=False).all():
        raise ValueError("Only actual month contracts of the configured product are accepted")
    # Reject common main/index/continuous aliases even if the digits passed the regex.
    month = data.vt_symbol.str.split(".").str[0].str[-2:].astype(int)
    if not month.between(1, 12).all():
        raise ValueError("Continuous/index contracts cannot be used as execution contracts")
    numeric = needed[3:]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data[numeric].to_numpy()).all():
        raise ValueError("Nonfinite OHLC/volume/limits")
    bad = ((data.low <= 0) | (data.volume < 0) | (data.low > data[["open", "close"]].min(axis=1))
           | (data.high < data[["open", "close"]].max(axis=1)) | (data.low > data.high)
           | (data.upper_limit < data.high) | (data.lower_limit > data.low) | (data.lower_limit <= 0))
    if bad.any():
        raise ValueError("Invalid OHLC, volume or daily price limits")
    data["day"] = data.datetime.dt.normalize()
    if (data.selection_asof >= data.day).any():
        raise ValueError("Execution contract selection must be recorded before the test date")
    if data.groupby("day").vt_symbol.nunique().max() != 1:
        raise ValueError("One execution contract per day is required")
    if data.groupby("day").selection_asof.nunique().max() != 1:
        raise ValueError("Contract selection timestamp must be constant within each day")
    if data.groupby("day")[["upper_limit", "lower_limit"]].nunique().to_numpy().max() != 1:
        raise ValueError("Price limits must be constant within each daytime date")
    expected = []
    ends = []
    for start, end in spec["sessions"]:
        expected.extend(pd.date_range("2000-01-01 " + start, "2000-01-01 " + end, freq="min").strftime("%H:%M"))
        ends.append(end)
    for day, group in data.groupby("day"):
        if group.datetime.dt.strftime("%H:%M").tolist() != expected:
            raise ValueError(f"Incomplete/extra session bars on {day.date()}; require minute END times")
    data["session_last"] = data.datetime.dt.strftime("%H:%M").isin(ends)
    return data


def make_factors(data):
    pieces = []
    for _, day in data.groupby("day", sort=True):
        day = day.copy()
        close = day.close
        returns = close.pct_change()
        vol = returns.rolling(20, min_periods=20).std()
        scale = (vol * close).replace(0, np.nan)
        day["momentum_5"] = (close - close.shift(5)) / (scale * np.sqrt(5))
        day["momentum_20"] = (close - close.shift(20)) / (scale * np.sqrt(20))
        prior_high = day.high.shift(1).rolling(20).max()
        prior_low = day.low.shift(1).rolling(20).min()
        day["range_position"] = (close - (prior_high + prior_low) / 2) / (prior_high - prior_low).replace(0, np.nan)
        day["volume_ratio"] = day.volume / day.volume.shift(1).rolling(20).mean().replace(0, np.nan)
        day["volatility"] = vol
        # Approximate volume-weighted typical price, not tick-exact exchange VWAP.
        typical = (day.high + day.low + close) / 3
        vwap = (typical * day.volume).cumsum() / day.volume.cumsum().replace(0, np.nan)
        day["vwap_distance"] = (close - vwap) / scale
        day["breakout"] = np.where(close > prior_high, 1, np.where(close < prior_low, -1, 0))
        # Model label: next bar OPEN to five bars later OPEN; never used as a feature.
        future_time = day.datetime.shift(-6)
        uninterrupted = future_time - day.datetime == pd.Timedelta(minutes=6)
        day["label"] = (day.open.shift(-6) / day.open.shift(-1) - 1).where(uninterrupted)
        pieces.append(day)
    return pd.concat(pieces, ignore_index=True)


def targets(frame, candidate, model=None):
    valid = frame[FEATURES].notna().all(axis=1)
    if candidate == "momentum":
        signal = np.where(frame.momentum_20 > 1, 1, np.where(frame.momentum_20 < -1, -1, 0))
    elif candidate == "breakout":
        signal = frame.breakout.to_numpy()
    elif candidate == "reversal":
        signal = np.where(frame.vwap_distance > 2, -1, np.where(frame.vwap_distance < -2, 1, 0))
    elif candidate == "ridge":
        if model is None:
            raise ValueError("A model fitted only on the training window is required")
        prediction = np.zeros(len(frame))
        prediction[valid] = model.predict(frame.loc[valid, FEATURES])
        # Fixed threshold, declared before viewing validation/test results.
        signal = np.where(prediction > 0.0005, 1, np.where(prediction < -0.0005, -1, 0))
    else:
        raise ValueError(candidate)
    signal = np.where(valid, signal, 0)
    return dict(zip(frame.datetime, signal, strict=True))


def replay(frame, signal, spec, capital=50_000, stress=1):
    engine = FuturesEngine(frame, signal, spec, cost_multiplier=stress, capital=capital)
    daily, trades = engine.results()
    return engine, daily, trades


def score(daily):
    pnl = daily.net_pnl
    prior_equity = 50_000 + pnl.cumsum().shift(1, fill_value=0)
    returns = pnl / prior_equity
    if (len(pnl) < 2 or (prior_equity <= 0).any()
            or returns.std() <= 0 or daily.trade_count.sum() < 10):
        return -math.inf
    return float(returns.mean() / returns.std() * np.sqrt(240))


def rolling_research(data, spec, output, train_days=120, validation_days=40, test_days=40):
    if min(train_days, validation_days, test_days) <= 0:
        raise ValueError("Window lengths must be positive")
    data = make_factors(data)
    days = sorted(data.day.unique())
    needed = train_days + validation_days + test_days
    if len(days) < needed:
        raise ValueError(f"Need at least {needed} complete trading days, found {len(days)}")
    output.mkdir(parents=True, exist_ok=True)
    folds, validation_rows, all_daily, all_trades = [], [], [], []
    capital, stress_capital = 50_000.0, 50_000.0
    stress_days = []
    for start in range(0, len(days) - needed + 1, test_days):
        train = data[data.day.isin(days[start:start + train_days])]
        va_start = start + train_days
        validation = data[data.day.isin(days[va_start:va_start + validation_days])]
        te_start = va_start + validation_days
        test = data[data.day.isin(days[te_start:te_start + test_days])]
        fitted = train.dropna(subset=FEATURES + ["label"])
        if len(fitted) < 1000:
            raise ValueError("Not enough finite training observations")
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(fitted[FEATURES], fitted.label)
        model_state = {"features": FEATURES, "mean": model[0].mean_.tolist(),
                       "scale": model[0].scale_.tolist(), "coefficients": model[1].coef_.tolist(),
                       "intercept": float(model[1].intercept_)}
        (output / f"model_fold_{len(folds):03d}.json").write_text(
            json.dumps(model_state, indent=2), encoding="utf-8"
        )
        ranked = []
        for candidate in CANDIDATES:
            _, daily, _ = replay(validation, targets(validation, candidate, model), spec)
            sharpe = score(daily)
            # Cash is a real option. Never select the least bad losing candidate.
            eligible = daily.net_pnl.sum() > 0 and sharpe > 0
            ranked.append((sharpe if eligible else -math.inf, candidate))
            validation_rows.append({"fold": len(folds), "candidate": candidate,
                                    "net_pnl": daily.net_pnl.sum(), "sharpe": sharpe,
                                    "eligible": eligible})
        best_score, chosen = max(ranked)
        if not math.isfinite(best_score):
            chosen = "cash"
            signal = dict.fromkeys(test.datetime, 0)
        else:
            signal = targets(test, chosen, model)
        engine, daily, trades = replay(test, signal, spec, capital)
        stressed, stress_daily, _ = replay(test, signal, spec, stress_capital, stress=2)
        capital = engine.cash
        stress_capital = stressed.cash
        folds.append({"fold": len(folds), "training_end": str(train.day.max().date()),
                      "validation_end": str(validation.day.max().date()),
                      "test_start": str(test.day.min().date()), "test_end": str(test.day.max().date()),
                      "selected": chosen, "net_pnl": float(daily.net_pnl.sum()),
                      "stress_net_pnl": float(stress_daily.net_pnl.sum()),
                      "rejections": dict(engine.rejections), "max_margin": engine.max_margin})
        all_daily.append(daily)
        all_trades.append(trades)
        stress_days.append(stress_daily)
    pd.DataFrame(folds).to_json(output / "folds.json", orient="records", indent=2, force_ascii=False)
    pd.DataFrame(validation_rows).to_csv(output / "validation.csv", index=False)
    daily = pd.concat(all_daily)
    daily.to_csv(output / "out_of_sample_daily.csv")
    pd.concat(all_trades, ignore_index=True).to_csv(output / "out_of_sample_trades.csv", index=False)
    stress_daily = pd.concat(stress_days)
    stress_daily.to_csv(output / "stress_daily.csv")
    balance = 50_000 + daily.net_pnl.cumsum()
    peak = balance.cummax().clip(lower=50_000)
    drawdown = (balance / peak - 1).min()
    positive_folds = sum(f["net_pnl"] > 0 for f in folds)
    review = (len(daily) >= 240 and daily.trade_count.sum() >= 400
              and score(daily) >= 1 and capital > 50_000 and stress_capital > 50_000
              and drawdown >= -0.10 and positive_folds / len(folds) >= 2 / 3)
    report = {"status": "research_review_required" if review else "not_qualified",
              "deployment_approved": False, "capital": 50_000, "ending_equity": capital,
              "stress_ending_equity": stress_capital, "oos_days": len(daily),
              "fills": int(daily.trade_count.sum()), "max_drawdown_fraction": float(drawdown),
              "daily_sharpe": score(daily) if math.isfinite(score(daily)) else None,
              "folds": len(folds), "positive_folds": positive_folds,
              "unscored_tail_days": len(days) - train_days - validation_days - len(folds) * test_days,
              "note": "Passing this screen is not evidence of stable future profits or live readiness."}
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    frame = pd.read_parquet(args.data) if args.data.suffix == ".parquet" else pd.read_csv(args.data)
    prepared = prepare_data(frame, spec)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"input_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(), "spec": spec,
                "input": str(args.data.resolve()), "candidates": CANDIDATES,
                "window_days": [120, 40, 40], "rows": len(prepared),
                "first": str(prepared.datetime.min()), "last": str(prepared.datetime.max()),
                "source_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                  for name in ["research.py", "research_engine.py"]}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rolling_research(prepared, spec, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
