"""Explore alternative intraday signals on a fixed QH snapshot, using the vn.py engine."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from qh_universe import BASE, archives, sessions, read_contract
from qh_selective import prepare, read
from qh_mine import daily_ic, tree_fit
from qh_universe_report import adjusted
from qh_robust import engine_cache
from qh_budget import BUDGETS

OUT = BASE / "output" / "windows"
TIMES = (640, 670, 825, 855)
VALID = pd.Timestamp("2026-09-01")
TEST = pd.Timestamp("2026-11-01")
METHODS = ("single", "basket", "tree")


def save(x, name):
    OUT.mkdir(parents=True, exist_ok=True)
    x.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")


def window_data(d, minute, cal):
    # Every feature is computed on completed bars at or before the decision.
    hh = d.index.hour * 60 + d.index.minute
    past = d[hh <= minute].copy()
    day = past.index.normalize()
    past["flow"] = np.sign(past.close - past.open) * past.volume
    past["pv"] = past.close * past.volume
    past["body"] = (past.close - past.open).abs()
    g = past.groupby(day)

    def at(t):
        z = d[hh == t].copy()
        z.index = z.index.normalize()
        return z.reindex(cal)

    end = at(minute)
    out = pd.DataFrame(index=cal)
    out["ref"] = end.close
    out["available"] = end.volume.gt(0)
    # Estimate liquidity of the entry slot from prior sessions only.
    entry = at(minute + 5)
    out["depth5"] = entry.volume.shift().rolling(5).min()
    close = at(895)
    out["open_px"] = entry.open
    out["end_px"] = close.open
    out["filled"] = (entry.volume > 0) & (close.volume > 0)
    out["target"] = ((close.open - entry.open) / end.close * 10000).where(out.filled)
    out["move"] = end.close / g.open.first() - 1
    out["position_now"] = (end.close - g.low.min()) / (
        g.high.max() - g.low.min()
    ).replace(0, np.nan) - 0.5
    out["trend_efficiency"] = (end.close - g.open.first()) / g.body.sum().replace(
        0, np.nan
    )
    out["gap_vwap"] = end.close * g.volume.sum() / g.pv.sum() - 1
    out["from_ten"] = end.close / at(600).close - 1
    out["reversal"] = out.from_ten * (np.sign(out.from_ten) != np.sign(out.move))
    out["open_interest"] = (end.oi - g.oi.first()) / g.volume.sum().replace(0, np.nan)
    out["oi_interaction"] = out.move * np.sign(out.open_interest)
    out["participation"] = g.volume.sum() / g.volume.sum().shift().rolling(
        5, min_periods=3
    ).median().replace(0, np.nan)
    out["surprise"] = out.move * out.participation.clip(upper=4)
    gap = (
        at(815).open / at(690).close - 1
        if minute >= 815
        else at(635).open / at(615).close - 1
    )
    out["break_gap"] = gap
    resume = 815 if minute >= 815 else 635
    out["resumption"] = end.close / at(resume).open - 1
    out["gap_follow"] = out.resumption * np.sign(gap)
    for n in (2, 4, 8):
        recent = g.tail(n)
        h = recent.groupby(recent.index.normalize())
        out[f"roc{n}"] = end.close / h.open.first() - 1
        out[f"flow{n}"] = h.flow.sum() / h.volume.sum().replace(0, np.nan)
        out[f"exhaustion{n}"] = out[f"roc{n}"] - out.move * n / g.size()
        out[f"oi_divergence{n}"] = out[f"roc{n}"] * np.sign(end.oi - h.oi.first())
        out[f"wick{n}"] = (2 * end.close - h.high.max() - h.low.min()) / end.close
        out[f"volume_trend{n}"] = out[f"roc{n}"] * end.volume / (h.volume.mean() + 1)
    return out.replace([np.inf, -np.inf], np.nan)


def make_panels(panel, cal, reader, root):
    frames = {t: [] for t in TIMES}
    for sym, g in panel.groupby("symbol"):
        row = g.iloc[0]
        d = sessions(
            reader(root / row.market / "300" / (sym + ".DAT")),
            row["product"],
            row.market,
        )
        base = g[
            [
                "day",
                "symbol",
                "market",
                "product",
                "sector",
                "unit",
                "tick",
                "adv",
                "impact_bp",
            ]
        ]
        for t in TIMES:
            frames[t].append(base.join(window_data(d, t, cal), on="day"))
    for t, parts in frames.items():
        x = (
            pd.concat(parts, ignore_index=True)
            .sort_values(["day", "symbol"])
            .reset_index(drop=True)
        )
        x["margin"] = x.ref * x.unit * 0.15
        x = x[x.available & (x.depth5 >= 10) & (x.margin <= 25000)].copy()
        x["cost_bp"] = 2 + 2 * x.impact_bp + 20000 * x.tick / x.ref
        for f in [
            "move",
            "gap_vwap",
            "break_gap",
            "resumption",
            "open_interest",
            "flow4",
        ]:
            h = x.groupby(["day", "sector"])[f]
            sector = h.transform("median").where(
                h.transform("count") >= 3, x.groupby("day")[f].transform("median")
            )
            x["excess_" + f] = x[f] - sector
        cols = list(x.loc[:, "move":"volume_trend8"]) + [
            k for k in x if k.startswith("excess_")
        ]
        x[cols] = x[cols].fillna(0)
        yield t, x, cols


def screen(x, cols, cal):
    # No fitted coefficients or factor choice depend on validation or final labels.
    train = x[(x.day < cal[cal < VALID][-1]) & x.filled].copy()
    ic = daily_ic(train, cols)
    scores = (ic.mean() / ic.std()).where(ic.count() >= 30).dropna()
    ranked = scores.sort_values(key=abs, ascending=False)
    keep = []
    ranks = train[cols].rank().corr().abs()
    for k in ranked.index:
        if not keep or ranks.loc[k, keep].max() < 0.75:
            keep.append(k)
        if len(keep) == 5:
            break
    if not keep:
        raise ValueError("Insufficient train IC")
    result = pd.DataFrame(dict(train_ic=ic.mean(), ic_days=ic.count(), score=scores))
    result["selected"] = [keep.index(k) + 1 if k in keep else 0 for k in result.index]

    def raw(z, n):
        chosen = keep[:n]
        r = z.groupby("day")[chosen].rank(pct=True)
        r = r - r.groupby(z.day).transform("mean")
        return (r * np.sign(ranked[chosen])).mean(axis=1)

    pred = x[x.day >= VALID].copy()
    for name, n in [("single", 1), ("basket", 5)]:
        v = raw(train, n)
        slope = v.dot(train.target.clip(-150, 150)) / max(v.dot(v), 1e-8)
        pred[name] = raw(pred, n) * max(0, slope)
    model = tree_fit(train, cols)
    pred["tree"] = model.predict(pred[cols])
    return result.rename_axis("factor").reset_index(), pred, model, ic


def candidates(pred, model):
    # One lot of the best positive net signal. No fills are consulted to rank.
    z = pred[pred[model].abs() >= 2.5 * pred.cost_bp].copy()
    z["edge"] = z[model].abs() - z.cost_bp
    return {
        day: tuple(g.itertuples())
        for day, g in z.sort_values(
            ["day", "edge", "symbol"], ascending=[True, False, True]
        ).groupby("day")
    }


def simulate(ranked, cal, minute, method, capital, mult, delay, exclude, execute):
    equity = peak = capital
    curve = []
    trades = []
    misses = 0
    for day in cal:
        start = equity
        r = next(
            (
                v
                for v in ranked.get(day, ())
                if v.margin <= min(equity, capital) * 0.5 and v.product != exclude
            ),
            None,
        )
        if r is not None:
            side = int(np.sign(getattr(r, method)))
            fill = execute(
                r.symbol, r.market, day, r.unit, r.tick, side, "time", 0, delay, minute
            )
            if fill is None:
                misses += 1
            else:
                a, p, b, q, _ = fill
                if not delay and (
                    not np.isclose(p, r.open_px) or not np.isclose(q, r.end_px)
                ):
                    raise ValueError(f"Fill mismatch {day} {r.symbol}")
                cost = (
                    mult * (2 * r.tick + (p + q) * (1 + r.impact_bp) / 10000) * r.unit
                )
                net = side * (q - p) * r.unit - cost
                equity += net
                trades.append(
                    dict(
                        day=day,
                        symbol=r.symbol,
                        product=r.product,
                        market=r.market,
                        entry_bar=a,
                        exit_bar=b,
                        entry=p,
                        exit=q,
                        side=side,
                        cost=cost,
                        net=net,
                    )
                )
        peak = max(peak, equity)
        curve.append(
            dict(day=day, net=equity - start, equity=equity, dd=equity / peak - 1)
        )
    d = pd.DataFrame(curve)
    t = pd.DataFrame(trades)
    stats = dict(
        n=len(t),
        misses=misses,
        net=equity - capital,
        ret=100 * (equity / capital - 1),
        dd=100 * d.dd.min(),
        products=t["product"].nunique() if len(t) else 0,
        cost=t.cost.sum() if len(t) else 0,
        win=100 * (t.net > 0).mean() if len(t) else np.nan,
        profit_months=(d.groupby(d.day.dt.to_period("M")).net.sum() > 0).sum(),
    )
    return stats, d, t


def gates(p, omit):
    s = (
        p[(p.capital == 50000) & (p.mult == 1) & ~p.delay]
        .set_index(["period", "minute", "method"])
        .copy()
    )
    for col, m, delay in [
        ("double", 2, False),
        ("triple", 3, False),
        ("late", 1, True),
    ]:
        s[col] = (
            p[(p.capital == 50000) & (p.mult == m) & (p.delay == delay)]
            .set_index(["period", "minute", "method"])
            .ret
        )
    s["worst_exclusion"] = omit.groupby(["period", "minute", "method"]).ret.min()
    s["pass_gate"] = (
        (s.n >= 15)
        & (s.products >= 5)
        & (s.ret > 0)
        & (s.double > 0)
        & (s.late > 0)
        & (s.worst_exclusion > 0)
        & (s.dd >= -10)
    )
    return s.reset_index()


def evaluate(signals, cal, execute):
    scores = []
    equities = []
    trades = []
    omits = []
    for period, days in [
        ("validation", cal[(cal >= VALID) & (cal < TEST)]),
        ("test", cal[cal >= TEST]),
        ("all", cal[cal >= VALID]),
    ]:
        for minute, pred in signals.items():
            for method in METHODS:
                batches = candidates(pred, method)
                for capital in BUDGETS:
                    for mult, delay in [(1, False), (2, False), (3, False), (1, True)]:
                        params = dict(
                            period=period,
                            minute=minute,
                            method=method,
                            capital=capital,
                            mult=mult,
                            delay=delay,
                        )
                        args = (batches, days, minute, method, capital, mult, delay)
                        stat, d, t = simulate(*args, None, execute)
                        scores.append({**params, **stat})
                        equities.append(d.assign(**params))
                        if t.empty:
                            continue
                        trades.append(t.assign(**params))
                        if not delay and mult == 1 and capital == 50000:
                            for product in t["product"].unique():
                                alt = simulate(*args, product, execute)[0]
                                omits.append({**params, "excluded": product, **alt})
        if period == "validation":
            save(pd.DataFrame(scores), "validation")
            save(pd.DataFrame(omits), "validation_exclusions")
            save(gates(pd.DataFrame(scores), pd.DataFrame(omits)), "initial_gate")
    p = pd.DataFrame(scores)
    save(p, "performance")
    save(gates(p, pd.DataFrame(omits)), "gates")
    save(pd.concat(equities), "equity")
    save(pd.concat(trades), "trades")
    save(pd.DataFrame(omits), "exclude_one")
    print(
        p.query("capital==50000 and mult==1 and not delay")[
            ["period", "minute", "method", "n", "ret", "dd"]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(execute.cache_info())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    root = args.root or next(Path("D:/QH-QMT").glob("*/datadir"))
    old, _ = archives()

    def reader(path):
        return read_contract(path) if path.exists() else old[path.stem]

    cal = pd.DatetimeIndex(read("calendar").day)
    signals = {}
    if args.reuse:
        for t in TIMES:
            signals[t] = pd.read_csv(
                OUT / f"pred_{t}.csv", parse_dates=["day"], float_precision="round_trip"
            )
    else:
        x = read("samples")
        x.day = pd.to_datetime(x.day)
        panel = prepare(x, cal, reader, root)
        details = []
        ics = []
        for t, frame, cols in make_panels(panel, cal, reader, root):
            result, pred, model, ic = screen(frame, cols, cal)
            signals[t] = pred
            details.append(result.assign(minute=t))
            ics.append(ic.add_prefix(str(t) + "_"))
            save(pred, f"pred_{t}")
            model.booster_.save_model(str(OUT / f"model_{t}.txt"))
        factors = pd.concat(details)
        q = adjusted(pd.concat(ics, axis=1))
        factors["q"] = (factors.minute.astype(str) + "_" + factors.factor).map(q)
        save(factors, "screen")
    evaluate(signals, cal, engine_cache(reader, root))


if __name__ == "__main__":
    main()
