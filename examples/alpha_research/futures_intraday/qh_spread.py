"""Two-leg calendar spreads, with prior-volume selection and independent CTA fills."""

import argparse
import re
from pathlib import Path
import pandas as pd
import numpy as np
from qh_universe import SPECS, BASE, sessions, expiry, read_contract
from qh_robust import engine_cache
from qh_selective import read
from qh_budget import BUDGETS
from qh_mine import tree_fit

OUT = BASE / "output" / "spread"
FEATURES = [
    "gap",
    "first",
    "late",
    "day_move",
    "dislocation",
    "spread",
    "carry",
    "flow",
    "oi",
    "volume_ratio",
    "underlying",
    "breadth",
    "distance",
    "interaction",
    "volatility",
]
RULES = ["converge", "extend", "model"]


def save(x, key):
    OUT.mkdir(parents=True, exist_ok=True)
    x.to_csv(OUT / (key + ".csv"), index=False, encoding="utf-8-sig")


def snapshot(d, cal):
    def at(t):
        y = d.at_time(t).copy()
        y.index = y.index.normalize()
        return y.reindex(cal)

    g = d.groupby(d.index.normalize())
    morning = d.between_time("09:05", "10:00")
    a = morning.groupby(morning.index.normalize())
    prior = g.volume.sum().where(g.size() == 45).reindex(cal).shift()
    z = pd.DataFrame(index=cal)
    z["prev_vol"] = prior
    z["adv"] = prior.rolling(20, min_periods=5).mean()
    z["prior"] = g.close.last().reindex(cal).shift()
    z["range"] = ((g.high.max() - g.low.min()) / g.close.last()).reindex(cal).shift()
    z["open"] = at("09:05").open
    z["mid"] = at("09:30").close
    z["price"] = at("10:00").close
    z["ref"] = at("10:05").close
    z["vol"] = a.volume.sum()
    z["oi"] = (a.oi.last() - a.oi.first()) / z.vol.replace(0, np.nan)
    z["rv"] = z.vol / prior
    z["sigma"] = (a.high.max() - a.low.min()) / z.price
    entry = at("10:10")
    end = at("14:55")
    z["eligible"] = (
        (prior >= 3000)
        & (at("10:05").volume >= 20)
        & (a.size() == 12)
        & (a.volume.min() > 0)
        & (z.adv > 0)
        & (z.prior > 0)
    )
    for bars in (entry, end):
        z["eligible"] &= bars.volume.shift().rolling(5).min() >= 10
    z["future"] = (end.open - entry.open).where((entry.volume > 0) & (end.volume > 0))
    return z


def panel(root, cal):
    records = []
    for m in ["DF", "SF", "ZF"]:
        for path in sorted((root / m / "300").glob("*.DAT")):
            match = re.fullmatch(r"([a-zA-Z]+)([0-9]{3,4})", path.stem)
            if not match or match[2] == "001" or match[1] not in SPECS:
                continue
            k = match[1]
            d = sessions(read_contract(path), k, m)
            if not (d.volume > 0).any():
                continue
            z = snapshot(d, cal)
            z = z[z.eligible].copy()
            if z.empty:
                continue
            z["delivery"] = [expiry(path.stem, day) for day in z.index]
            z = z[z.delivery > z.index.year * 100 + z.index.month]
            records.append(
                z.assign(symbol=path.stem, product=k, market=m)
                .rename_axis("day")
                .reset_index()
            )
    x = pd.concat(records, ignore_index=True)
    rows = []
    for (day, k), g in x.groupby(["day", "product"]):
        if len(g) < 2:
            continue
        near, far = (
            g.sort_values(["prev_vol", "symbol"], ascending=[False, True])
            .head(2)
            .sort_values("delivery")
            .itertuples()
        )
        unit, tick = SPECS[k]
        # Same instrument, different deliveries. Scale spread returns by near notional.
        opening = near.open - far.open
        prev = near.prior - far.prior
        mid = near.mid - far.mid
        now = near.price - far.price
        months = (
            (far.delivery // 100 - near.delivery // 100) * 12
            + far.delivery % 100
            - near.delivery % 100
        )
        imp1 = 0.1 * near.range / np.sqrt(near.adv)
        imp2 = 0.1 * far.range / np.sqrt(far.adv)
        est = 4 * tick + 2 * ((0.0001 + imp1) * near.ref + (0.0001 + imp2) * far.ref)
        spot = near.price
        if spot <= 0 or months <= 0:
            continue
        rows.append(
            dict(
                day=day,
                market=near.market,
                product=k,
                near=near.symbol,
                far=far.symbol,
                tick=tick,
                unit=unit,
                impact1=imp1,
                impact2=imp2,
                margin=(near.ref + far.ref) * unit * 0.15,
                cost_bp=est * 10000 / spot,
                target=(near.future - far.future) * 10000 / spot,
                gap=(opening - prev) / spot,
                first=(mid - opening) / spot,
                late=(now - mid) / spot,
                day_move=(now - opening) / spot,
                dislocation=(now - prev) / spot,
                spread=now / spot,
                carry=now / spot / months,
                flow=near.rv - far.rv,
                oi=near.oi - far.oi,
                volume_ratio=np.log(near.vol / far.vol),
                underlying=near.price / near.open - 1,
                breadth=near.sigma - far.sigma,
                distance=months,
                interaction=(now - opening) / spot * np.sign(near.oi - far.oi),
                volatility=near.sigma + far.sigma,
            )
        )
    return pd.DataFrame(rows).sort_values(["day", "product"]).reset_index(drop=True)


def forecasts(x, cal):
    split = pd.Timestamp("2026-09-01")
    train = x[(x.day < cal[cal < split][-1]) & x.target.notna()]
    z = x[x.day >= split].copy()
    model = tree_fit(train, FEATURES)
    model.booster_.save_model(str(OUT / "spread.txt"))
    z["model"] = model.predict(z[FEATURES])
    # Opposite-direction controls use the same amplitude, eligibility and costs.
    z["extend"] = z.dislocation * 10000
    z["converge"] = -z.extend
    print("Spread train/test", len(train), len(z), z["product"].nunique())
    return z


def settle(r, sign, execute, delay):
    legs = []
    for symbol, side, impact in [(r.near, sign, r.impact1), (r.far, -sign, r.impact2)]:
        result = execute(
            symbol, r.market, r.day, r.unit, r.tick, side, "time", 0, delay
        )
        if result is None:
            continue
        tin, a, tout, b, _ = result
        cost = r.unit * (2 * r.tick + (a + b) * (0.0001 + impact))
        legs.append(
            dict(
                symbol=symbol,
                side=side,
                start=tin,
                end=tout,
                entry=a,
                exit=b,
                cost=cost,
                gross=side * (b - a) * r.unit,
            )
        )
    # Preserve any unhedged outcome, and flag it separately.
    return legs


def run_pair(batches, days, capital, mult, delay, exclude, execute):
    equity = peak = capital
    curve = []
    legs = []
    partial = 0
    unfilled = 0
    for day in days:
        start = equity
        pick = next(
            (
                r
                for r in batches.get(day, ())
                if r.margin <= min(equity, capital) * 0.5 and r.product != exclude
            ),
            None,
        )
        if pick is not None:
            fills = settle(pick, int(pick.sign), execute, delay)
            if not fills:
                unfilled += 1
            if len(fills) == 1:
                partial += 1
            for leg in fills:
                net = leg["gross"] - mult * leg["cost"]
                equity += net
                legs.append(
                    dict(
                        day=day,
                        product=pick.product,
                        near=pick.near,
                        far=pick.far,
                        net=net,
                        **leg,
                    )
                )
        peak = max(peak, equity)
        curve.append(
            dict(day=day, net=equity - start, equity=equity, dd=equity / peak - 1)
        )
    t = pd.DataFrame(legs)
    d = pd.DataFrame(curve)
    stats = dict(
        n=t.day.nunique() if len(t) else 0,
        legs=len(t),
        partial=partial,
        unfilled=unfilled,
        products=t["product"].nunique() if len(t) else 0,
        net=equity - capital,
        ret=100 * (equity / capital - 1),
        dd=d.dd.min() * 100,
        cost=t.cost.sum() * mult if len(t) else 0,
    )
    return stats, d, t


def evaluate(z, cal, execute):
    stats = []
    curves = []
    fills = []
    omits = []
    for name in RULES:
        z = z.assign(sign=np.sign(z[name]), edge=z[name].abs() - z.cost_bp)
        # Predictive model uses the economic filter, controls use one cost unit of observed divergence.
        threshold = 2.5 if name == "model" else 1.0
        selected = z[z[name].abs() >= threshold * z.cost_bp].sort_values(
            ["day", "edge", "product"], ascending=[True, False, True]
        )
        batches = {day: tuple(g.itertuples()) for day, g in selected.groupby("day")}
        for period, ds in [
            ("validation", cal[(cal >= "2026-09-01") & (cal < "2026-11-01")]),
            ("test", cal[cal >= "2026-11-01"]),
            ("all", cal[cal >= "2026-09-01"]),
        ]:
            for capital in BUDGETS:
                for mult, delay in [(1, False), (2, False), (3, False), (1, True)]:
                    params = dict(
                        rule=name,
                        period=period,
                        capital=capital,
                        mult=mult,
                        delay=delay,
                    )
                    stat, d, t = run_pair(
                        batches, ds, capital, mult, delay, None, execute
                    )
                    stats.append({**params, **stat})
                    curves.append(d.assign(**params))
                    if len(t):
                        fills.append(t.assign(**params))
                        if capital == 50000 and mult == 1 and not delay:
                            for k in t["product"].unique():
                                alt = run_pair(
                                    batches, ds, capital, mult, delay, k, execute
                                )[0]
                                omits.append(
                                    dict(rule=name, period=period, excluded=k, **alt)
                                )
    p = pd.DataFrame(stats)
    save(p, "performance")
    save(pd.concat(curves), "equity")
    save(pd.concat(fills), "legs")
    save(pd.DataFrame(omits), "exclude_one")
    print(
        p.query("capital==50000 and mult==1 and not delay")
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
    cal = pd.DatetimeIndex(read("calendar").day)
    if args.reuse:
        x = pd.read_csv(
            OUT / "pairs.csv", parse_dates=["day"], float_precision="round_trip"
        )
    else:
        x = panel(root, cal)
        save(x, "pairs")
    z = forecasts(x, cal)
    save(z, "forecasts")
    evaluate(z, cal, engine_cache(read_contract, root))


if __name__ == "__main__":
    main()
