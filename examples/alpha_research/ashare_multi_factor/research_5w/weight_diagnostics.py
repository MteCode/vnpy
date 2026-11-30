"""Refit annual IC weights with an explicit label embargo; diagnostics only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_audit import hac


def fit_yearly(daily, directions):
    frame = daily.copy()
    frame["date"] = pd.to_datetime(frame.date)
    dates = sorted(frame.date.unique())
    records = []
    for year in range(2019, 2027):
        first = next((i for i, d in enumerate(dates) if pd.Timestamp(d).year == year), None)
        if first is None or first < 7:
            continue
        cut = dates[first-7]
        last_label_end = dates[first-1]
        for mode in ["expanding", "rolling3y"]:
            start = pd.Timestamp("2016-01-01") if mode == "expanding" else pd.Timestamp(year-3, 1, 1)
            selected = frame[(frame.date >= start) & (frame.date <= cut)]
            rows = []
            for factor, group in selected.groupby("factor"):
                stats = hac(group.directed_ic)
                rows.append({"year": year, "mode": mode, "factor": factor,
                             "train_start": str(start.date()), "train_end": str(pd.Timestamp(cut).date()),
                             "last_label_end": str(pd.Timestamp(last_label_end).date()),
                             "raw_ic_weight": (stats["mean_ic"] or 0)*directions[factor], **stats})
            norm = sum(abs(row["raw_ic_weight"]) for row in rows)
            for row in rows:
                row["normalized_weight"] = row["raw_ic_weight"]/norm if norm else 0
            records.extend(rows)
    return pd.DataFrame(records)


def run(output):
    factor_report = json.loads((output/"factor_report.json").read_text(encoding="utf-8"))
    directions = {r["factor"]: r["training_direction"] for r in factor_report["results"]}
    daily = pd.read_parquet(output/"daily_factor_diagnostics.parquet")
    weights = fit_yearly(daily, directions)
    weights.to_csv(output/"annual_ic_weight_refits.csv", index=False)
    differences = []
    for year, group in weights.groupby("year"):
        table = group.pivot(index="factor", columns="mode", values="normalized_weight")
        differences.append({"year": int(year), "weight_l1_distance": float(np.abs(table["expanding"]-table["rolling3y"]).sum())})
    (output/"annual_weight_diagnostics.json").write_text(json.dumps({"refit_rows": len(weights),
         "prediction_years": sorted(weights.year.unique().astype(int).tolist()),
         "label_horizon_days": 5, "gap_rows": 6, "differences": differences,
         "diagnostics_only_not_added_to_46_strategy_trials": True}, indent=2), encoding="utf-8")
    print("Annual weight refits", len(weights), "rows; labels end before prediction year")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v1/factors"))
    run(parser.parse_args().output)
