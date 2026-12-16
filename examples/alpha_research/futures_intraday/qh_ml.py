"""Offline pooled intraday forecast, walk-forward portfolio and vn.py fill replay."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qh_budget import BUDGETS, verify
from qh_ml_data import FEATURES, OUT, build, save
from qh_ml_report import report

MARGIN = 0.15
CAP = 0.50
MAX_POSITIONS = 2
START = "2026-08"
MODELS = ("lgb", "ridge", "reversal", "without_sn")


def fit(train):
    y = train.target.clip(-150, 150)
    tree = lgb.LGBMRegressor(
        n_estimators=60,
        learning_rate=0.04,
        num_leaves=7,
        min_child_samples=45,
        reg_lambda=10,
        random_state=42,
        n_jobs=2,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=100))
    return [m.fit(train[FEATURES], y) for m in (tree, ridge)]


def splits(x, calendar):
    for month, test in x.groupby(x.day.dt.to_period("M")):
        if month < pd.Period(START):
            continue
        past = calendar[calendar < month.start_time]
        if len(past) < 61:
            continue
        train = x[(x.day < past[-1]) & x.filled]
        if train.day.nunique() >= 60:
            yield str(month), train, test.copy()


def walk_forward(x, calendar):
    folds, predictions = [], []
    for month, train, test in splits(x, calendar):
        tree, ridge = fit(train)
        tree.booster_.save_model(str(OUT / f"lgb_{month}.txt"))
        test["lgb"] = tree.predict(test[FEATURES])
        test["ridge"] = ridge.predict(test[FEATURES])
        test["reversal"] = test.reverse * 10000
        reduced = train[train["product"] != "sn"]
        control = fit(reduced)[0]
        control.booster_.save_model(str(OUT / f"without_sn_{month}.txt"))
        test["without_sn"] = control.predict(test[FEATURES])
        test.loc[test["product"] == "sn", "without_sn"] = np.nan
        test["month"] = month
        predictions.append(test)
        folds.append(
            dict(
                month=month,
                train_start=train.day.min(),
                train_end=train.day.max(),
                train_n=len(train),
                test_start=test.day.min(),
                test_end=test.day.max(),
                test_n=len(test),
            )
        )
    if not predictions:
        raise ValueError("Not enough days for out-of-sample evaluation")
    save(pd.DataFrame(folds), "folds")
    pred = pd.concat(predictions, ignore_index=True)
    save(pred, "predictions")
    # Separate full-history artifact for future research. Never use for replay.
    final = fit(x[x.filled])[0].booster_
    final.save_model(str(OUT / "lgb_research.txt"))
    save(
        pd.DataFrame(
            dict(feature=FEATURES, gain=final.feature_importance("gain"))
        ).sort_values("gain", ascending=False),
        "importance",
    )
    return pred


def rank_candidates(batch, model):
    ranked = batch.dropna(subset=[model]).copy()
    ranked["margin"] = ranked.mark * ranked.unit * MARGIN
    ranked["edge"] = ranked[model].abs() - (2 + 20000 * ranked.tick / ranked.mark)
    ranked["side"] = np.sign(ranked[model]).astype(int)
    return ranked[ranked.edge > 0].sort_values(
        ["edge", "symbol"], ascending=[False, True]
    )


def pick(batch, model, budget):
    chosen = []
    for r in rank_candidates(batch, model).itertuples():
        if r.margin <= budget:
            chosen.append(r)
            budget -= r.margin
        if len(chosen) == MAX_POSITIONS:
            break
    return chosen


def simulate(pred, calendar, model, capital):
    days, trades = [], []
    equity = high = capital
    stress = stress_high = capital
    groups = dict(tuple(pred.groupby("day")))
    for day in calendar:
        if day < pd.Period(pred.month.min()).start_time or day > pred.day.max():
            continue
        chosen = (
            pick(groups[day], model, CAP * min(equity, capital))
            if day in groups
            else []
        )
        gross = fees = margin = 0.0
        for r in chosen:
            if not r.filled:
                raise ValueError(
                    f"Unverified fill for {day} {r.symbol}. Inspect source bars."
                )
            pnl = r.side * r.gross
            gross += pnl
            fees += r.cost
            margin += r.margin
            trades.append(
                dict(
                    model=model,
                    capital=capital,
                    day=day,
                    market=r.market,
                    product=r.product,
                    symbol=r.symbol,
                    side=r.side,
                    entry=r.entry,
                    exit=r.exit,
                    unit=r.unit,
                    tick=r.tick,
                    margin=r.margin,
                    score=getattr(r, model),
                    gross=pnl,
                    cost=r.cost,
                    net=pnl - r.cost,
                )
            )
        equity += gross - fees
        stress += gross - 2 * fees
        high, stress_high = max(high, equity), max(stress_high, stress)
        days.append(
            dict(
                model=model,
                capital=capital,
                day=day,
                trades=len(chosen),
                margin=margin,
                net=gross - fees,
                equity=equity,
                drawdown=equity / high - 1,
                stress=stress,
                stress_dd=stress / stress_high - 1,
            )
        )
    return pd.DataFrame(days), pd.DataFrame(trades)


def evaluation(root, pred, calendar, models=MODELS, writer=save, replay=verify):
    stats, curves, orders = [], [], []
    for model in models:
        for capital in BUDGETS:
            d, t = simulate(pred, calendar, model, capital)
            curves.append(d)
            if not t.empty:
                orders.append(t)
            stats.append(
                dict(
                    model=model,
                    capital=capital,
                    trades=len(t),
                    active_days=(d.trades > 0).sum(),
                    win_rate=(t.net > 0).mean() if len(t) else np.nan,
                    gross=t.gross.sum() if len(t) else 0,
                    cost=t.cost.sum() if len(t) else 0,
                    net=d.net.sum(),
                    return_pct=d.net.sum() / capital * 100,
                    dd_pct=d.drawdown.min() * 100,
                    stress_pct=(d.stress.iloc[-1] / capital - 1) * 100,
                    stress_dd_pct=d.stress_dd.min() * 100,
                )
            )
    daily = pd.concat(curves)
    writer(daily, "equity")
    month = daily.groupby(
        ["model", "capital", daily.day.dt.strftime("%Y-%m").rename("month")]
    )[["net", "trades"]].sum()
    writer(month.reset_index(), "monthly")
    t = pd.concat(orders, ignore_index=True)
    writer(t, "trades")
    by = t.groupby(["model", "capital", "product"]).agg(
        trades=("net", "size"), net=("net", "sum"), cost=("cost", "sum")
    )
    writer(by.reset_index(), "by_product")
    # One replay per distinct (contract, date, direction). Costs are charged separately.
    distinct = t.drop_duplicates(["day", "symbol", "side"]).sort_values(
        ["symbol", "day"]
    )
    checked = sum(replay(root, g, ["side"]) for _, g in distinct.groupby("side"))
    if checked != len(distinct):
        raise ValueError("vn.py replay count mismatch")
    writer(distinct, "vnpy_verified")
    print("vn.py verified round trips", checked)
    results = pd.DataFrame(stats)
    writer(results, "performance")
    print(results.round(3).to_string(index=False))


def diagnostics(pred):
    rows = []
    for model in MODELS:
        for group, g in [
            ("all", pred),
            *pred.groupby("market"),
            *pred.groupby("month"),
        ]:
            g = g[g.filled & g[model].notna()]
            scores = [
                s[model].rank().corr(s.target.rank())
                for _, s in g.groupby("day")
                if len(s) >= 4 and s[model].nunique() > 1 and s.target.nunique() > 1
            ]
            rows.append(
                dict(
                    model=model,
                    group=group,
                    n=len(g),
                    ic_days=len(scores),
                    rank_ic=np.mean(scores) if scores else np.nan,
                    direction_hit=(np.sign(g[model]) == np.sign(g.target)).mean(),
                )
            )
    save(pd.DataFrame(rows), "diagnostics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--reuse", action="store_true", help="Use the last local sample snapshot"
    )
    args = parser.parse_args()
    root = args.root or next(Path("D:/QH-QMT").glob("*/datadir"))
    x = (
        pd.read_csv(OUT / "samples.csv", parse_dates=["day"])
        if args.reuse
        else build(root)
    )
    calendar = pd.DatetimeIndex(pd.read_csv(OUT / "days.csv", parse_dates=["day"]).day)
    pred = walk_forward(x, calendar)
    diagnostics(pred)
    evaluation(root, pred, calendar)
    report(root)


if __name__ == "__main__":
    main()
