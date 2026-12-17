"""Cost-aware small-account research. Read-only market data and offline CTA replay."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from qh_universe import BASE, archives, build, read_contract, sessions
from qh_mine import daily_ic, tree_fit
from qh_ml import splits
from qh_budget import BUDGETS, verify
from qh_selective_report import report
from qh_universe_report import adjusted

OUT = BASE / "output" / "selective"
SECTORS = {
    "oils": "a b m p y OI RM",
    "farm": "c cs jd lh AP CJ PK SR",
    "chem": "bz eb eg l pg pp v MA PF PL PR PX TA SH UR",
    "energy": "bu fu",
    "ferrous": "hc i j jm rb SF SM ss",
    "materials": "FG SA lg sp op",
    "rubber": "br ru",
    "metal": "ag al ao ni pb zn ad cu sn au",
    "fiber": "CF CY",
}
GROUP = {k: g for g, ks in SECTORS.items() for k in ks.split()}
MODELS = ["core", "extended", "context", "chem", "turn"]


def save(x, name):
    OUT.mkdir(parents=True, exist_ok=True)
    x.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def context(d, cal):
    # Historical metrics end yesterday, intraday metrics at 10:05.
    def bar(clock):
        z = d.at_time(clock).copy()
        z.index = z.index.normalize()
        return z.reindex(cal)

    a, b, c, e = map(bar, ["10:00", "10:05", "10:10", "14:55"])
    g = d.groupby(d.index.normalize())
    z = pd.DataFrame(index=cal)
    z["order_price"] = b.close
    z["adv"] = g.volume.sum().reindex(cal).shift().rolling(20, min_periods=5).mean()
    z["depth"] = pd.concat(
        [v.volume.shift().rolling(5).median() for v in (c, e)], axis=1
    ).min(axis=1)
    z["last_move"] = b.close / a.close - 1
    z["last_pressure"] = (b.close - b.low) / (b.high - b.low).replace(0, np.nan) - 0.5
    z["last_volume"] = b.volume / (b.volume.shift().rolling(5).median() + 1)
    z["last_oi"] = (b.oi - a.oi) / b.volume.replace(0, np.nan)
    z["open_break"] = (b.close - a.high).clip(lower=0) / a.close + (
        b.close - a.low
    ).clip(upper=0) / a.close
    z["rejection"] = z.last_pressure * z.last_volume.clip(upper=5)
    lag = (e.open / c.open - 1).where((c.volume > 0) & (e.volume > 0)).shift()
    z["prev_intraday"] = lag
    z["prev_close_bias"] = (g.close.last() - g.low.min()).div(
        (g.high.max() - g.low.min()).replace(0, np.nan)
    ).reindex(cal).shift() - 0.5
    z["prev_range"] = (
        ((g.high.max() - g.low.min()) / g.close.last()).reindex(cal).shift()
    )
    z["open_vs_prev"] = b.close / g.close.last().reindex(cal).shift() - 1
    z["oi_vs_prev"] = b.oi / g.oi.last().replace(0, np.nan).reindex(cal).shift() - 1
    z["volume_share"] = (
        d.between_time("09:05", "10:05").groupby(lambda ts: ts.normalize()).volume.sum()
        / z.adv
    )
    for n in [5, 10, 20]:
        h = lag.rolling(n, min_periods=max(4, n // 2))
        z[f"session_bias_{n}"] = h.mean()
        z[f"session_risk_{n}"] = h.std()
        z[f"session_ratio_{n}"] = h.mean() / h.std().replace(0, np.nan)
        z[f"range_ratio_{n}"] = z.prev_range / z.prev_range.rolling(n).mean().replace(
            0, np.nan
        )
    return z.replace([np.inf, -np.inf], np.nan)


def prepare(x, cal, reader, root):
    x = x[x.unit * x.mark * 0.15 <= 25000].copy()
    samples = []
    for sym, g in x.groupby("symbol"):
        p = g.iloc[0]
        d = sessions(
            reader(root / p.market / "300" / (sym + ".DAT")), p["product"], p.market
        )
        z = context(d, cal)
        samples.append(g.join(z, on="day"))
    x = pd.concat(samples).sort_values(["day", "symbol"]).reset_index(drop=True)
    x = x[(x.adv >= 1000) & (x.depth >= 20) & (x.order_price > 0)].copy()
    x["sector"] = x["product"].map(GROUP).fillna(x["product"])
    x["margin"] = x.unit * x.order_price * 0.15
    # One lot. Impact per side in basis points, estimated from historical range and participation.
    x["impact_bp"] = 0.1 * x.prev_range.fillna(0.02) * 10000 / np.sqrt(x.adv)
    x["cost_bp"] = 2 + 20000 * x.tick / x.order_price + 2 * x.impact_bp
    x["fee"] = (x.entry + x.exit) * x.unit * 0.0001
    x["slip"] = 2 * x.tick * x.unit
    x["impact"] = (x.entry + x.exit) * x.unit * x.impact_bp / 10000
    x["charge"] = x.fee + x.slip + x.impact
    return x


def relative(x):
    x = x.copy()
    for col in ["open_vs_prev", "open_move", "last_move", "volume_share", "oi_vs_prev"]:
        by = x.groupby(["day", "sector"])[col]
        center = by.transform("median").where(
            by.transform("count") >= 3, x.groupby("day")[col].transform("median")
        )
        x["relative_" + col] = x[col] - center
    x["sector_breadth"] = (
        np.sign(x.open_vs_prev).groupby([x.day, x.sector]).transform("mean")
    )
    x["contrarian"] = x.relative_open_vs_prev * x.last_pressure
    x["flow_confirmation"] = x.open_move * np.sign(x.oi_vs_prev)
    return x


def forecast(panel, cal, exclude=False):
    suffix = "_no_pg" if exclude else ""
    x = relative(panel[panel["product"] != "pg"] if exclude else panel)
    original = x.loc[:, "reverse":"channel_20"].columns.tolist()
    new = (
        x.loc[:, "last_move":"range_ratio_20"].columns.tolist()
        + x.loc[:, "relative_open_vs_prev":"flow_confirmation"].columns.tolist()
    )
    if not exclude:
        save(pd.DataFrame({"factor": original + new}), "columns")
        ic = daily_ic(x, original + new)
        test = ic[ic.index >= pd.Timestamp("2026-08-01")]
        save(
            pd.DataFrame(
                {"mean_ic": test.mean(), "n": test.count(), "q": adjusted(test)}
            )
            .rename_axis("factor")
            .reset_index(),
            "factor_tests",
        )
    pred = []
    for month, train, test in splits(x, cal):
        for name, cols in [
            ("core", original),
            ("extended", original + new),
            ("context", new),
        ]:
            model = tree_fit(train, cols)
            file = OUT / f"{name}{suffix}_{month}.txt"
            model.booster_.save_model(str(file))
            test[name + suffix] = model.predict(test[cols])
            np.testing.assert_allclose(
                lgb.Booster(model_file=str(file)).predict(test[cols], num_threads=2),
                test[name + suffix],
            )
        test["chem" + suffix] = test["extended" + suffix].where(
            (test.market == "DF") & (test.sector == "chem")
        )
        # Exploratory standalone reversal signal, magnitude in basis points.
        test["turn" + suffix] = test.F015 * 10000
        test["month"] = month
        test["train_end"] = train.day.max()
        pred.append(test)
    return pd.concat(pred, ignore_index=True)


def orders(g, model, available):
    return choose_rows(g.itertuples(), model, available)


def choose_rows(rows, model, available):
    chosen = []
    sectors = set()
    for r in rows:
        if r.sector in sectors or r.margin > available:
            continue
        chosen.append((r, 1 if getattr(r, model) > 0 else -1))
        sectors.add(r.sector)
        available -= r.margin
        if len(chosen) == 2:
            break
    return chosen


def rank(pred, model):
    x = pred[pred[model].abs() >= 2.5 * pred.cost_bp].copy()
    x["score"] = x[model].abs() - x.cost_bp
    return x.sort_values(["day", "score", "symbol"], ascending=[True, False, True])


def simulate(ranked, days, model, capital, mult):
    equity = peak = capital
    curve = []
    fills = []
    for day in days:
        start = equity
        if day in ranked:
            for r, side in orders(ranked[day], model, min(capital, start) * 0.5):
                if not r.filled:
                    raise ValueError(f"Unverified {day} {r.symbol}")
                net = side * r.gross - r.charge * mult
                equity += net
                fills.append(
                    dict(
                        day=day,
                        model=model,
                        capital=capital,
                        mult=mult,
                        market=r.market,
                        product=r.product,
                        symbol=r.symbol,
                        sector=r.sector,
                        side=side,
                        entry=r.entry,
                        exit=r.exit,
                        unit=r.unit,
                        tick=r.tick,
                        margin=r.margin,
                        forecast=getattr(r, model),
                        cost_bp=r.cost_bp,
                        adv=r.adv,
                        depth=r.depth,
                        gross=side * r.gross,
                        cost=r.charge * mult,
                        net=net,
                    )
                )
        peak = max(equity, peak)
        curve.append(
            dict(
                model=model,
                capital=capital,
                mult=mult,
                day=day,
                net=equity - start,
                equity=equity,
                drawdown=equity / peak - 1,
            )
        )
    return pd.DataFrame(curve), pd.DataFrame(fills)


def evaluate(preds, cal, root, reader):
    curves = []
    trades = []
    scores = []
    for suffix, pred in preds.items():
        days = cal[(cal >= pred.day.min()) & (cal <= pred.day.max())]
        for base in MODELS:
            model = base + suffix
            ranked = dict(tuple(rank(pred, model).groupby("day")))
            for capital in BUDGETS:
                for mult in [1, 2, 3]:
                    d, t = simulate(ranked, days, model, capital, mult)
                    curves.append(d)
                    if len(t):
                        trades.append(t)
                    scores.append(
                        dict(
                            model=model,
                            capital=capital,
                            mult=mult,
                            n=len(t),
                            active=(d.net != 0).sum(),
                            win=100 * (t.net > 0).mean() if len(t) else np.nan,
                            gross=t.gross.sum() if len(t) else 0,
                            cost=t.cost.sum() if len(t) else 0,
                            net=d.net.sum(),
                            ret=d.net.sum() / capital * 100,
                            dd=d.drawdown.min() * 100,
                        )
                    )
    all_trades = pd.concat(trades, ignore_index=True)
    save(all_trades, "trades")
    save(pd.concat(curves), "equity")
    sample = all_trades.drop_duplicates(["symbol", "day", "side"]).sort_values(
        ["symbol", "day"]
    )
    checked = sum(
        verify(root, g, ["side"], reader=reader) for _, g in sample.groupby("side")
    )
    if checked != len(sample):
        raise ValueError("Replay count mismatch")
    save(sample, "verified")
    stats = pd.DataFrame(scores)
    save(stats, "performance")
    print("Verified", checked)
    print(stats[stats.capital == 50000].round(3).to_string(index=False))


def minute_check(root):
    records = []
    for sym, g in read("verified").groupby("symbol"):
        path = root / g.market.iloc[0] / "60" / (sym + ".DAT")
        one = read_contract(path) if path.exists() else None
        for r in g.itertuples():
            for field, minute in [("entry", 606), ("exit", 891)]:
                price = None
                if one is not None:
                    start = pd.Timestamp(r.day) + pd.Timedelta(minutes=minute)
                    w = one.reindex(pd.date_range(start, periods=5, freq="min"))
                    if w.volume.notna().all() and w.volume.sum() > 0:
                        price = w[w.volume > 0].open.iloc[0]
                records.append(
                    dict(
                        day=r.day,
                        symbol=sym,
                        side=r.side,
                        field=field,
                        five=getattr(r, field),
                        one=price,
                    )
                )
    save(pd.DataFrame(records), "minute_check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--extra-session",
        default="20261215",
        help="One verified session immediately after the local calendar (YYYYMMDD)",
    )
    args = parser.parse_args()
    root = args.root or next(Path("D:/QH-QMT").glob("*/datadir"))
    if args.reuse:
        x = read("samples")
        x.day = pd.to_datetime(x.day)
        cal = pd.DatetimeIndex(read("calendar").day)
    else:
        x, cal = build(root, writer=save, extra_session=args.extra_session)
    old, _ = archives()

    def reader(path):
        return read_contract(path) if path.exists() else old[path.stem]

    panel = prepare(x, cal, reader, root)
    preds = {"": forecast(panel, cal), "_no_pg": forecast(panel, cal, True)}
    for suffix, p in preds.items():
        save(p, "predictions" + suffix)
    evaluate(preds, cal, root, reader)
    minute_check(root)
    report(OUT)


if __name__ == "__main__":
    main()
