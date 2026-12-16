"""Offline day-session panel from QH and archived 1-minute bars."""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from qh_panel import read_contract
from qh_wide import inputs, UNITS
from shfe_gaps import schedule

BASE = Path(__file__).resolve().parent
OUT = BASE / "output" / "universe"
# Research assumptions from the local turnover/volume ratios and price increments.
SPECS = {
    **UNITS,
    **dict(
        a=(10, 1),
        b=(10, 1),
        bb=(500, 0.05),
        bz=(30, 1),
        c=(10, 1),
        cs=(10, 1),
        eb=(5, 1),
        eg=(10, 1),
        fb=(10, 0.5),
        i=(100, 0.5),
        j=(100, 0.5),
        jd=(10, 1),
        jm=(60, 0.5),
        l=(5, 1),
        lg=(90, 0.5),
        lh=(16, 5),
        m=(10, 1),
        p=(10, 1),
        pg=(20, 1),
        pp=(5, 1),
        rr=(10, 1),
        v=(5, 1),
        y=(10, 1),
        AP=(10, 1),
        CF=(5, 5),
        CJ=(5, 5),
        CY=(5, 5),
        FG=(20, 1),
        MA=(10, 1),
        OI=(10, 1),
        PF=(5, 2),
        PK=(5, 2),
        PL=(20, 1),
        PR=(15, 2),
        PX=(5, 2),
        RM=(10, 1),
        RS=(10, 1),
        SA=(20, 1),
        SF=(5, 2),
        SH=(30, 1),
        SM=(5, 2),
        SR=(10, 1),
        TA=(5, 2),
        UR=(20, 1),
    ),
}
BONDS = {"T", "TF", "TS", "TL"}


def save(x, name):
    OUT.mkdir(exist_ok=True, parents=True)
    x.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")


def archives():
    frames, leaders = {}, {}
    for k in ("rb", "m"):
        x = pd.read_parquet(BASE / "data" / ("edb_" + k) / "bars.parquet")
        dates = x.datetime.dt.normalize()
        if not (x.selection_asof < dates).all() or x.datetime.duplicated().any():
            raise ValueError("Check archive chronology")
        leaders[k] = dict(zip(dates, x.vt_symbol.str.split(".").str[0], strict=True))
        for vt, g in x.groupby("vt_symbol"):
            sym = vt.split(".")[0]
            group = g.set_index("datetime").resample(
                "5min", label="right", closed="right"
            )
            frame = group.agg(
                dict(
                    open="first",
                    high="max",
                    low="min",
                    close="last",
                    volume="sum",
                    close_oi="last",
                )
            )
            frames[sym] = frame[group.size() == 5].rename(columns={"close_oi": "oi"})
    return frames, leaders


def expiry(sym, day):
    digits = re.search(r"\d+$", sym)[0]
    if len(digits) == 3:
        year = day.year // 10 * 10 + int(digits[0])
        if year < day.year - 4:
            year += 10
        if year > day.year + 5:
            year -= 10
    else:
        year = 2000 + int(digits[:2])
    return year * 100 + int(digits[-2:])


def sessions(d, k, market):
    m = d.index.hour * 60 + d.index.minute
    if market == "IF":
        mask = ((m > 570) & (m <= 690)) | (
            (m > 780) & (m <= (915 if k in BONDS else 900))
        )
    else:
        mask = (
            ((m > 540) & (m <= 615))
            | ((m > 630) & (m <= 690))
            | ((m > 810) & (m <= 900))
        )
    return d[mask & (m % 5 == 0) & (d.index.second == 0)]


def features(d, k, market):
    # inputs uses uppercase names for CFFEX. CZCE uses commodity hours.
    volume, f = inputs(d, k if market == "IF" else k.lower())
    if f.empty:
        return volume, f
    morning = d.between_time("09:05", "10:00")
    g = morning.groupby(morning.index.normalize())
    f = f[g.size().reindex(f.index).eq(6 if market == "IF" else 12)].copy()
    if f.empty:
        return volume, f
    hi, lo = g.high.max(), g.low.min()
    last = g.close.last()
    f["range_bp"] = (hi - lo) * 10000 / last
    f["position"] = (last - lo) / (hi - lo).replace(0, np.nan) - 0.5
    f["open_move"] = last / g.open.first() - 1
    f["oi_growth"] = g.oi.last() / g.oi.first().replace(0, np.nan) - 1
    f["turnover"] = g.volume.sum() / g.oi.last().replace(0, np.nan)
    for n in [2, 3, 6]:
        z = g.tail(n).copy()
        z["pv"] = z.close * z.volume
        z["direction"] = np.sign(z.close - z.open) * z.volume
        z["squared"] = ((z.close - z.open) / z.open) ** 2
        w = z.groupby(z.index.normalize())
        v = w.volume.sum()
        f[f"vwap_gap_{n}"] = last * v / w.pv.sum() - 1
        f[f"pressure_{n}"] = w.direction.sum() / v
        f[f"volatility_{n}"] = np.sqrt(w.squared.sum())
        f[f"impulse_{n}"] = (last / w.open.first() - 1) / f[f"volatility_{n}"].replace(
            0, np.nan
        )
        f[f"volume_surge_{n}"] = w.volume.last() * n / v - 1
        f[f"oi_change_{n}"] = (w.oi.last() - w.oi.first()) / v
        f[f"momentum_{n}"] = last / w.open.first() - 1
    daily = d.groupby(d.index.normalize())
    prev = daily.close.last().where(volume.notna()).shift()
    f["overnight"] = g.open.first() / prev - 1
    f["since_close"] = last / prev - 1
    for n in [3, 5, 10, 20]:
        lag = prev.rolling(n, min_periods=n)
        f[f"trend_{n}"] = last / lag.mean() - 1
        f[f"dispersion_{n}"] = lag.std() / lag.mean()
        f[f"relative_volume_{n}"] = (
            g.volume.sum()
            / g.volume.sum().shift().rolling(n).median().replace(0, np.nan)
            - 1
        )
        f[f"channel_{n}"] = (last - lag.min()) / (lag.max() - lag.min()).replace(
            0, np.nan
        ) - 0.5
    return volume, f.replace([np.inf, -np.inf], np.nan).fillna(0)


def liquid(d, cal):
    # Only prior days. Require ten lots at both intended fills on each day.
    v = []
    for clock in ("10:10", "14:55"):
        s = d.at_time(clock).volume.copy()
        s.index = s.index.normalize()
        v.append(s.reindex(cal).shift().rolling(5).min().ge(10))
    return v[0] & v[1]


def build(root, *, writer=save, extra_session=None):
    frames, leaders = archives()
    hist = BASE / "data" / "shfe_history"
    daily = pd.read_parquet(hist / "daily.parquet")
    calendar = pd.read_csv(hist / "calendar.csv", dtype=str)
    if extra_session and extra_session > calendar.cal_date.max():
        previous = calendar.cal_date.max()
        if previous != daily.trade_date.max():
            raise ValueError("Daily archive does not cover the previous session")
        calendar = pd.concat(
            [
                calendar,
                pd.DataFrame([dict(cal_date=extra_session, pretrade_date=previous)]),
            ],
            ignore_index=True,
        )
    ref = schedule(daily, calendar)
    ref["day"] = pd.to_datetime(ref.cal_date)
    cal = pd.DatetimeIndex(ref.day.unique()).sort_values()
    cal = cal[cal >= "2025-12-01"]
    for k, g in ref.groupby("product"):
        leaders[k.lower()] = dict(
            zip(g.day, g.ts_code.str.split(".").str[0].str.lower(), strict=True)
        )
    files = {}
    for market in ["SF", "IF", "DF", "ZF"]:
        for p in sorted((root / market / "300").glob("*.DAT")):
            match = re.fullmatch(r"([A-Za-z]+)(\d{3,4})", p.stem)
            if match and match[2] != "001":
                files.setdefault((market, match[1]), {})[p.stem] = p
    for sym in frames:
        k = re.sub(r"\d", "", sym)
        files[("SF" if k == "rb" else "DF", k)].setdefault(sym, None)
    rows, coverage = [], []
    for (market, k), paths in sorted(files.items()):
        cache, vs = {}, {}
        for sym, path in paths.items():
            d = sessions(read_contract(path) if path else frames[sym], k, market)
            if d.empty or not (d.volume > 0).any():
                continue
            if k not in SPECS:
                raise ValueError("Unspecified: " + k)
            vs[sym], sig = features(d, k, market)
            cache[sym] = (d, sig, liquid(d, cal))
        lag = pd.DataFrame(vs).reindex(cal).shift()
        count = 0
        for day, v in lag.iterrows():
            eligible = {
                s: n
                for s, n in v.items()
                if n >= 1000 and expiry(s, day) > day.year * 100 + day.month
            }
            required = leaders.get(k, {}).get(day)
            sym = (
                required
                if required is not None
                else max(eligible, key=eligible.get, default=None)
            )
            if sym not in eligible:
                continue
            d, sig, ok = cache[sym]
            if day not in sig.index:
                continue
            w = d.reindex(day + pd.to_timedelta([605, 610, 890, 895], unit="min"))
            if not w.volume.iloc[0] > 0:
                continue
            unit, tick = SPECS[k]
            entry, exit_ = w.open.iloc[[1, 3]]
            fill = bool((w.volume > 0).all() and (w.low > 0).all())
            rows.append(
                dict(
                    day=day,
                    market=market,
                    product=k,
                    symbol=sym,
                    source="QH" if paths[sym] else "EDB",
                    unit=unit,
                    tick=tick,
                    entry=entry,
                    exit=exit_,
                    liquid=ok.loc[day],
                    filled=fill,
                    **sig.loc[day].to_dict(),
                )
            )
            count += 1
        coverage.append(
            dict(
                market=market,
                product=k,
                files=len(paths),
                active_contracts=len(vs),
                signals=count,
            )
        )
    x = pd.DataFrame(rows).sort_values(["day", "symbol"]).reset_index(drop=True)
    x["gross"] = (x.exit - x.entry) * x.unit
    x["cost"] = (2 * x.tick + 0.0001 * (x.entry + x.exit)) * x.unit
    x["target"] = ((x.exit - x.entry) * 10000 / x.mark).where(x.filled)
    writer(x, "before_liquidity")
    x = x[x.liquid].copy()
    cov = pd.DataFrame(coverage)
    cov["used"] = cov["product"].map(x["product"].value_counts()).fillna(0).astype(int)
    writer(cov, "coverage")
    writer(x, "samples")
    writer(pd.DataFrame({"day": cal}), "calendar")
    print(
        x.groupby("market").agg(
            products=("product", "nunique"),
            signals=("day", "size"),
            filled=("filled", "sum"),
            start=("day", "min"),
            end=("day", "max"),
        )
    )
    print(x[~x.filled][["symbol", "day"]].head(10))
    return x, cal


if __name__ == "__main__":
    build(next(Path("D:/QH-QMT").glob("*/datadir")))
