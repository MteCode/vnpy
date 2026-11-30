"""Partial rank IC after controlling for point-in-time float market value."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from factor_audit import NAMES, PERIODS, bh_adjust, factor_value, hac, ranks, shifted
from st_filter import require_st_periods


def partial_ic(factor, label, size):
    valid = np.isfinite(factor) & np.isfinite(label) & np.isfinite(size)
    arrays = [ranks(np.where(valid, values, np.nan)) for values in [factor, label, size]]
    arrays = [x-np.nanmean(x, axis=1, keepdims=True) for x in arrays]
    x = arrays[2]
    variance = np.nansum(x*x, axis=1, keepdims=True)
    residuals = [y-np.divide(np.nansum(y*x, axis=1, keepdims=True), variance,
                 out=np.zeros_like(variance), where=variance > 0)*x for y in arrays[:2]]
    a, b = residuals
    denominator = np.sqrt(np.nansum(a*a, axis=1)*np.nansum(b*b, axis=1))
    return np.divide(np.nansum(a*b, axis=1), denominator, out=np.full(len(factor), np.nan), where=denominator > 1e-12)


def run(lab_path, output):
    lab = Path(lab_path)
    panel_path = lab/"factor_lib/qlib_cn_v3/panel.npz"
    basic_path = lab/"factor_lib/qlib_cn_v3/basic.npz"
    panel = np.load(panel_path, allow_pickle=False)
    data = {key: panel[key].astype(float) for key in ["open", "high", "low", "close", "vwap", "volume", "factor"]}
    dates, symbols = panel["dates"].astype(str), panel["symbols"].astype(str)
    size = np.load(basic_path, allow_pickle=False)["circ_mv"].astype(float)
    if size.shape != data["close"].shape:
        raise ValueError("Market value panel shape differs from factor panel")
    vts = [s[2:]+(".SSE" if s.startswith("SH") else ".SZSE") for s in symbols]
    d_index = {datetime.fromisoformat(d): i for i, d in enumerate(dates)}
    opens = np.full_like(size, np.nan)
    for j, symbol in enumerate(vts):
        path = lab/"daily"/f"{symbol}.parquet"
        if path.exists():
            for dt, price, volume in pl.read_parquet(path, columns=["datetime", "open", "volume"]).iter_rows():
                if dt in d_index and price and volume and volume > 0:
                    opens[d_index[dt], j] = price
    label = shifted(opens, -6)/shifted(opens, -1)-1
    eligible = (data["vwap"]*data["volume"] >= 5e6) & (data["volume"] > 0)
    eligible &= np.array([not s.startswith(("SH688", "SH689", "BJ")) for s in symbols])[None, :]
    symbol_index = {s: i for i, s in enumerate(vts)}
    for symbol, start, end in require_st_periods(lab_path).select("vt_symbol", "start", "end").iter_rows():
        if symbol in symbol_index:
            eligible[(dates >= str(start)[:10]) & (dates <= str(end)[:10]), symbol_index[symbol]] = False
    report = json.loads((output/"factor_report.json").read_text(encoding="utf-8"))
    direction = {r["factor"]: r["training_direction"] for r in report["results"]}
    ends = np.r_[dates[6:], np.repeat("9999-12-31", 6)]
    records = []
    with np.errstate(all="ignore"):
        for name in NAMES:
            factor = np.where(eligible, factor_value(name, data)*direction[name], np.nan)
            ic = partial_ic(factor, label, np.where(size > 0, size, np.nan))
            for period, (start, end) in PERIODS.items():
                mask = (dates >= start) & (dates <= end) & (ends <= end)
                records.append({"factor": name, "period": period, "control": "float_market_value",
                                **hac(ic[mask])})
            print("SIZE AUDIT COMPLETE", name, flush=True)
    for period in PERIODS:
        all_rows = [r for r in report["results"]+records if r["period"] == period]
        for row, p_value in zip(all_rows, bh_adjust([r["p_value"] for r in all_rows]), strict=True):
            row["joint_raw_and_size_bh_p"] = float(p_value)
    pd.DataFrame(records).to_csv(output/"size_controlled_ic.csv", index=False)
    (output/"size_audit.json").write_text(json.dumps({"basic_sha256": hashlib.sha256(basic_path.read_bytes()).hexdigest(),
        "method": "partial Spearman correlation, controlling for daily float market-value ranks",
        "industry_neutralization_available": False, "industry_limit": "No point-in-time historical industry panel verified",
        "correction_family": "16 raw and size-controlled tests per period; does not erase prior 117-factor selection",
        "raw_results_with_joint_correction": report["results"], "results": records}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", default="D:/WorkSpace/alpha_lab/ashare10y_v2")
    parser.add_argument("--output", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v1/factors"))
    args = parser.parse_args()
    run(args.lab, args.output)
