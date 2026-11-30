"""Eight prespecified factor families: causal features, censored labels and HAC/FDR."""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import bottleneck as bn
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from factor_library import FACTORS  # noqa: E402
from st_filter import require_st_periods  # noqa: E402

NAMES = ["return_20", "return_60", "volatility_20", "amplitude_20", "amount_20", "amihud_20", "volume_ratio", "real_price"]
PERIODS = {"direction_training": ("2016-01-04", "2018-12-31"), "development": ("2019-01-01", "2022-12-31"),
           "historical_validation": ("2023-01-01", "2025-12-31"), "recent_seen": ("2026-01-01", "2026-11-05")}


def shifted(x, n):
    result = np.full_like(x, np.nan)
    if n > 0:
        result[n:] = x[:-n]
    else:
        result[:n] = x[-n:]
    return result


def factor_value(name, data):
    close, volume = data["close"], data["volume"]
    ret = close/shifted(close, 1)-1
    amount = data["vwap"]*volume
    if name.startswith("return_"):
        return close/shifted(close, int(name.split("_")[-1]))-1
    if name == "volatility_20":
        return bn.move_std(ret, 20, min_count=20, axis=0, ddof=1)
    if name == "amplitude_20":
        return bn.move_mean((data["high"]-data["low"])/close, 20, min_count=20, axis=0)
    if name == "amount_20":
        return bn.move_sum(amount, 20, min_count=20, axis=0)
    if name == "amihud_20":
        return bn.move_sum(np.abs(ret), 20, min_count=20, axis=0)/bn.move_sum(amount, 20, min_count=20, axis=0)
    if name == "volume_ratio":
        return bn.move_mean(volume, 5, min_count=5, axis=0)/bn.move_mean(volume, 20, min_count=20, axis=0)
    if name == "real_price":
        return close/data["factor"]
    raise ValueError(name)


def ranks(values):
    ranked = bn.nanrankdata(values, axis=1)
    count = np.isfinite(values).sum(axis=1, keepdims=True)
    return (ranked-1)/np.maximum(count-1, 1)


def rank_ic(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    left, right = ranks(np.where(mask, a, np.nan)), ranks(np.where(mask, b, np.nan))
    left -= np.nanmean(left, axis=1, keepdims=True)
    right -= np.nanmean(right, axis=1, keepdims=True)
    denominator = np.sqrt(np.nansum(left*left, axis=1)*np.nansum(right*right, axis=1))
    return np.divide(np.nansum(left*right, axis=1), denominator, out=np.full(len(a), np.nan), where=denominator > 0)


def hac(values, lag=5):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return {"days": len(x), "mean_ic": None, "hac_t": None, "p_value": 1.0}
    mean = float(x.mean())
    centered = x-mean
    long_var = float(centered@centered/len(x))
    for k in range(1, min(lag+1, len(x))):
        long_var += 2*(1-k/(lag+1))*float(centered[k:]@centered[:-k]/len(x))
    t = mean/np.sqrt(max(long_var, 1e-15)/len(x))
    return {"days": len(x), "mean_ic": mean, "hac_t": float(t), "p_value": float(2*norm.sf(abs(t)))}


def bh_adjust(values):
    x = np.asarray(values, float)
    order = np.argsort(x)
    adjusted = np.minimum.accumulate((x[order]*len(x)/np.arange(1, len(x)+1))[::-1])[::-1]
    result = np.empty_like(x)
    result[order] = np.minimum(adjusted, 1)
    return result


def run(lab_path, panel_path, output):
    output.mkdir(parents=True, exist_ok=True)
    archive = np.load(panel_path, allow_pickle=False)
    dates, symbols = archive["dates"].astype(str), archive["symbols"].astype(str)
    data = {k: archive[k].astype(np.float64) for k in ["open", "high", "low", "close", "vwap", "volume", "factor"]}
    vt_symbols = [s[2:]+(".SSE" if s.startswith("SH") else ".SZSE") for s in symbols]
    d_index = {datetime.fromisoformat(d): i for i, d in enumerate(dates)}
    unmasked_open = np.full_like(data["open"], np.nan)
    daily_manifest = []
    # Label exits must not disappear merely because the stock becomes ST later.
    for j, symbol in enumerate(vt_symbols):
        path = Path(lab_path)/"daily"/f"{symbol}.parquet"
        if not path.exists():
            continue
        frame = pl.read_parquet(path, columns=["datetime", "open", "volume"])
        for dt, price, volume in frame.iter_rows():
            if dt in d_index and price and volume and volume > 0:
                unmasked_open[d_index[dt], j] = price
        daily_manifest.append({"symbol": symbol, "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns})
    label = shifted(unmasked_open, -6)/shifted(unmasked_open, -1)-1
    eligible = np.isfinite(data["close"]) & (data["volume"] > 0) & (data["vwap"]*data["volume"] >= 5e6)
    allowed = np.array([not s.startswith(("SH688", "SH689", "BJ")) for s in symbols])
    eligible &= allowed[None, :]
    symbol_index = {s: i for i, s in enumerate(vt_symbols)}
    periods = require_st_periods(lab_path)
    for symbol, first, last in periods.select("vt_symbol", "start", "end").iter_rows():
        if symbol in symbol_index:
            a, b = str(first)[:10], str(last)[:10]
            eligible[(dates >= a) & (dates <= b), symbol_index[symbol]] = False
    end_dates = np.r_[dates[6:], np.repeat("9999-12-31", 6)]
    masks = {name: (dates >= first) & (dates <= last) & (end_dates <= last) for name, (first, last) in PERIODS.items()}
    records, daily_frames, train_ranks = [], [], {}
    months = pd.to_datetime(dates).to_period("M")
    training_ix = np.flatnonzero(masks["direction_training"])
    monthly_ix = np.array([int(ix.iloc[-1]) for _, ix in pd.Series(training_ix, index=months[training_ix]).groupby(level=0)])
    for name in NAMES:
        with np.errstate(all="ignore"):
            factor = factor_value(name, data)
        factor[~eligible | ~np.isfinite(factor)] = np.nan
        ic = rank_ic(factor, label)
        train = hac(ic[masks["direction_training"]])
        sign = 1 if (train["mean_ic"] or 0) >= 0 else -1
        directed = factor*sign
        ranking = ranks(np.where(np.isfinite(label), directed, np.nan))
        top = np.nanmean(np.where(ranking >= 0.9, label, np.nan), axis=1)
        bottom = np.nanmean(np.where(ranking <= 0.1, label, np.nan), axis=1)
        pool = np.nanmean(np.where(np.isfinite(factor), label, np.nan), axis=1)
        daily_frames.append(pd.DataFrame({"date": dates, "factor": name, "directed_ic": ic*sign,
                                         "top_gross_return_5d": top, "bottom_gross_return_5d": bottom,
                                         "pool_gross_return_5d": pool}))
        train_ranks[name] = ranks(directed[monthly_ix]).reshape(-1)
        for period, mask in masks.items():
            stats = hac((ic*sign)[mask])
            positions = np.flatnonzero(mask)
            phases = []
            for phase in range(5):
                pick = positions[phase::5]
                phases.append(float(np.nanmean(top[pick]-pool[pick])))
            current = eligible[mask]
            available = np.isfinite(factor[mask])
            records.append({"factor": name, "period": period, "training_direction": sign, **stats,
                            "feature_coverage": float(available.sum()/max(current.sum(), 1)),
                            "forward_label_censored_fraction": float((available & ~np.isfinite(label[mask])).sum()/max(available.sum(), 1)),
                            "top_minus_pool_gross_5d_by_phase": phases,
                            "top_minus_bottom_gross_5d": float(np.nanmean((top-bottom)[mask]))})
        print("FACTOR COMPLETE", name, "direction", sign, flush=True)
    for period in PERIODS:
        rows = [r for r in records if r["period"] == period]
        for row, adjusted in zip(rows, bh_adjust([r["p_value"] for r in rows]), strict=True):
            row["bh_adjusted_p"] = float(adjusted)
    pd.DataFrame(train_ranks).corr().to_csv(output/"training_factor_rank_correlation.csv")
    pd.concat(daily_frames, ignore_index=True).to_parquet(output/"daily_factor_diagnostics.parquet", index=False)
    pd.DataFrame(records).to_csv(output/"factor_summary.csv", index=False)
    report = {"registered_factor_library_size": len(FACTORS), "recomputed_factors": NAMES, "periods": PERIODS,
              "label": "unmasked AlphaLab next-open to fifth following trading-day open; no cost",
              "panel_sha256": hashlib.sha256(Path(panel_path).read_bytes()).hexdigest(),
              "daily_file_stat_manifest_sha256": hashlib.sha256(json.dumps(daily_manifest, sort_keys=True).encode()).hexdigest(),
              "all_history_previously_used": True, "results": records}
    (output/"factor_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output/"label_data_manifest.json").write_text(json.dumps(daily_manifest, indent=2), encoding="utf-8")
    print("FACTOR AUDIT COMPLETE", len(records), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", default="D:/WorkSpace/alpha_lab/ashare10y_v2")
    parser.add_argument("--panel", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2/factor_lib/qlib_cn_v3/panel.npz"))
    parser.add_argument("--output", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v1/factors"))
    args = parser.parse_args()
    run(args.lab, args.panel, args.output)
