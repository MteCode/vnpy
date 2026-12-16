"""Multi-exchange daily cross-sectional research. No order gateway."""

from functools import partial
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from qh_universe import OUT, save, build, archives, read_contract
from qh_ml import evaluation, splits
from qh_budget import verify
from qh_universe_report import report

MODELS = ("tree", "ridge", "ic_pool", "without_sn", "small", "reversal", "small_no_pg")


def daily_ic(x, columns):
    # Require cross-sectional breadth. A constant factor has no rank IC.
    d = x[x.filled].copy()
    d = d[d.groupby("day").symbol.transform("size") >= 10]
    ranks = d.groupby("day")[columns + ["target"]].rank()
    centered = ranks - ranks.groupby(d.day).transform("mean")
    z = centered / centered.groupby(d.day).transform("std").replace(0, np.nan)
    corr = z[columns].mul(z.target, axis=0)
    return corr.groupby(d.day).sum(min_count=2).div(d.groupby("day").size() - 1, axis=0)


def tree_fit(g, cols):
    return lgb.LGBMRegressor(
        n_estimators=70,
        learning_rate=0.035,
        num_leaves=7,
        min_child_samples=60,
        reg_lambda=15,
        random_state=42,
        deterministic=True,
        force_col_wise=True,
        n_jobs=3,
        verbosity=-1,
    ).fit(g[cols], g.target.clip(-150, 150))


def ranking(ic):
    return (
        ic.mean().where(ic.count() >= 25).dropna().sort_values(key=abs, ascending=False)
    )


def train(x, cal):
    cols = x.loc[:, "reverse":"channel_20"].columns.tolist()
    ic = daily_ic(x, cols)
    folds = []
    preds = []
    picks = []
    for month, g, test in splits(x, cal):
        train_ic = ic.loc[: g.day.max()]
        order = ranking(train_ic)
        top = order.head(8)
        if len(top) < 8:
            raise ValueError("Insufficient IC history")

        # Fit composite scaling on lagged cross-sectional ranks only.
        def weighted(data, weights=top):
            return (
                (data.groupby("day")[weights.index.tolist()].rank(pct=True) - 0.5)
                * np.sign(weights)
            ).mean(axis=1)

        signal = weighted(g)
        scale = signal.dot(g.target.clip(-150, 150)) / max(signal.dot(signal), 1e-9)
        test["ic_pool"] = weighted(test) * scale
        for f, v in top.items():
            picks.append(dict(month=month, factor=f, train_ic=v, scale=scale))
        small = g[g.mark * g.unit * 0.15 <= 25000]
        for name, subset in [
            ("tree", g),
            ("without_sn", g[g["product"] != "sn"]),
            ("small", small),
            ("small_no_pg", small[small["product"] != "pg"]),
        ]:
            model = tree_fit(subset, cols)
            path = OUT / f"{name}_{month}.txt"
            model.booster_.save_model(str(path))
            test[name] = model.predict(test[cols])
            np.testing.assert_allclose(
                test[name],
                lgb.Booster(model_file=str(path)).predict(test[cols], num_threads=2),
            )
        test.loc[test["product"] == "sn", "without_sn"] = np.nan
        test.loc[test.mark * test.unit * 0.15 > 25000, "small"] = np.nan
        test.loc[test.small.isna() | (test["product"] == "pg"), "small_no_pg"] = np.nan
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=500))
        ridge.fit(g[cols], g.target.clip(-150, 150))
        test["ridge"] = ridge.predict(test[cols])
        test["reversal"] = test.reverse * 10000
        test["month"] = month
        preds.append(test)
        folds.append(
            dict(
                month=month,
                train_start=g.day.min(),
                train_end=g.day.max(),
                train_n=len(g),
                test_start=test.day.min(),
                test_end=test.day.max(),
                test_n=len(test),
            )
        )
    pred = pd.concat(preds, ignore_index=True)
    save(pd.DataFrame(folds), "folds")
    save(pd.DataFrame(picks), "selected")
    save(pred, "predictions")
    save(ic.reset_index(), "daily_ic")
    oos = ic.loc[pred.day.min() :]
    result = pd.DataFrame(
        dict(
            days=oos.count(),
            mean_ic=oos.mean(),
            std_ic=oos.std(),
            positive_days=(oos > 0).sum(),
            initial_ic=ic.loc[: folds[0]["train_end"]].mean(),
        )
    )
    result["same_direction"] = result.mean_ic * result.initial_ic > 0
    result["aligned_ic"] = result.mean_ic * np.sign(result.initial_ic)
    result["selected_folds"] = (
        pd.Series([r["factor"] for r in picks])
        .value_counts()
        .reindex(cols, fill_value=0)
    )
    monthly = oos.groupby(oos.index.to_period("M")).mean()
    save(monthly.reset_index(), "monthly_ic")
    save(
        result.sort_values("aligned_ic", ascending=False)
        .rename_axis("factor")
        .reset_index(),
        "factor_scores",
    )
    stats = []
    for name in MODELS:
        z = pred[pred[name].notna() & pred.filled]
        a = daily_ic(z, [name])[name]
        stats.append(
            dict(
                model=name,
                n=len(z),
                rank_ic=a.mean(),
                direction=(np.sign(z[name]) == np.sign(z.target)).mean(),
            )
        )
    save(pd.DataFrame(stats), "diagnostics")
    final = tree_fit(x[x.filled], cols).booster_
    final.save_model(str(OUT / "research_only.txt"))
    tree_fit(x[x.filled & (x.mark * x.unit * 0.15 <= 25000)], cols).booster_.save_model(
        str(OUT / "small_research_only.txt")
    )
    save(
        pd.DataFrame(dict(feature=cols, gain=final.feature_importance("gain"))),
        "features",
    )
    print("Factors", len(cols), "OOS", len(pred), "days", pred.day.nunique())
    return pred


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    root = args.root or next(Path("D:/QH-QMT").glob("*/datadir"))
    if args.reuse:
        x = pd.read_csv(
            OUT / "samples.csv", parse_dates=["day"], float_precision="round_trip"
        )
        cal = pd.DatetimeIndex(
            pd.read_csv(OUT / "calendar.csv", parse_dates=["day"]).day
        )
    else:
        x, cal = build(root)
    pred = train(x, cal)
    old, _ = archives()

    def reader(path):
        return read_contract(path) if path.exists() else old[path.stem]

    evaluation(root, pred, cal, MODELS, save, partial(verify, reader=reader))
    report()


if __name__ == "__main__":
    run()
