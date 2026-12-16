"""Audit real delivery contracts in QH. Never send requests to the terminal."""

from pathlib import Path

import numpy as np
import pandas as pd

from qh_open import audit
from qh_panel import read_contract
from qh_wide import FACTORS, UNITS, inputs
from shfe_gaps import complete_days, schedule

BASE = Path(__file__).resolve().parent
OUT = BASE / "output" / "qh_ml"
HISTORY = BASE / "data" / "shfe_history"
INDEX = {"IF", "IC", "IH", "IM"}
FEATURES = [*FACTORS, "reverse", "range_bp", "oi_growth", "volume_ratio", "index_flag"]


def save(df, name):
    df.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")


def inventory(root):
    a = audit(root)
    a["product"] = a.contract.str.extract(r"^([A-Za-z]+)")
    a["group"] = a.market.mask((a.market == "IF") & ~a["product"].isin(INDEX), "bond")
    save(a, "files")
    groups = a.groupby(["group", "period"]).agg(
        files=("contract", "size"),
        bars=("bars", "sum"),
        first=("first", "min"),
        last=("last", "max"),
        invalid=("invalid", "sum"),
        unordered=("unordered", "sum"),
        zero_volume=("zero_volume", "sum"),
    )
    save(groups.reset_index(), "inventory")
    print(groups.to_string())
    return a


def reference(root):
    """Independent check of prior-volume leaders from the four-product daily archive."""
    cal = pd.read_csv(HISTORY / "calendar.csv", dtype=str)
    d = pd.read_parquet(HISTORY / "daily.parquet")
    r = schedule(d, cal)
    r["symbol"] = r.ts_code.str.split(".").str[0].str.lower()
    r["product"] = r["product"].str.lower()
    for step in (1, 5):
        label = f"qh_{step}m"
        r[label] = False
        for sym, g in r.groupby("symbol"):
            p = root / "SF" / str(step * 60) / (sym + ".DAT")
            if p.exists():
                try:
                    covered = complete_days(read_contract(p).index, step)
                except (OSError, ValueError):
                    continue
                r.loc[g.index, label] = g.cal_date.isin(covered)
    save(r, "leader_calendar")
    save(r[~r.qh_5m], "missing_leaders_5m")
    requests = []
    for step in (1, 5):
        missing = r[~r[f"qh_{step}m"] & r.symbol.notna()]
        by_symbol = missing.groupby(["product", "symbol"]).cal_date.agg(
            ["min", "max", "size"]
        )
        requests.append(by_symbol.reset_index().assign(minutes=step))
    save(
        pd.concat(requests).sort_values(["minutes", "max"], ascending=False),
        "download_ranges",
    )
    print(
        r.groupby("product").agg(
            days=("cal_date", "size"),
            full_1m=("qh_1m", "sum"),
            full_5m=("qh_5m", "sum"),
        )
    )
    r["day"] = pd.to_datetime(r.cal_date)
    return r


def transform(d, product):
    # Keep the timestamps of completed regular bars only.
    m = d.index.hour * 60 + d.index.minute
    if product in INDEX:
        good = ((m > 570) & (m <= 690)) | ((m > 780) & (m <= 900))
        expected = 48
    else:
        good = (
            ((m > 540) & (m <= 615))
            | ((m > 630) & (m <= 690))
            | ((m > 810) & (m <= 900))
        )
        expected = 45
    d = d[good & (m % 5 == 0) & (d.index.second == 0)]
    volumes, signals = inputs(d, product)
    first = d.between_time("09:35", "10:00")
    g = first.groupby(first.index.normalize())
    signals["range_bp"] = (g.high.max() - g.low.min()) * 10000 / signals.mark
    signals["oi_growth"] = (g.oi.last() - g.oi.first()) / g.oi.first().clip(lower=1)
    v = g.volume.sum()
    signals["volume_ratio"] = v / v.shift().rolling(10, min_periods=5).median().clip(
        lower=1
    )
    signals["index_flag"] = int(product in INDEX)
    # Require an observed opening and continuous morning history up to the signal.
    early = d.between_time("09:05", "10:00")
    counts = early.groupby(early.index.normalize()).size()
    signals = signals.loc[counts.reindex(signals.index).eq(6 if expected == 48 else 12)]
    return volumes, signals.fillna(1), d


def choose(volumes, days, required=None):
    """Never substitute a different contract after looking at the current session."""
    lag = pd.DataFrame(volumes).reindex(days).shift(1)
    for day, row in lag.iterrows():
        eligible = {
            s: v for s, v in row.items() if v >= 1000 and s[-4:] > day.strftime("%y%m")
        }
        if required is not None:
            sym = required.get(day)
        else:
            sym = max(eligible, key=eligible.get, default=None)
        if sym in eligible:
            yield day, sym


def panel(root, files, ref):
    a = files[(files.period == "300") & (files.group.isin(["SF", "IF"]))].copy()
    end = min(
        pd.Timestamp(s).normalize() - pd.Timedelta(days=int(pd.Timestamp(s).hour < 15))
        for s in a.groupby("group")["last"].max()
    )
    calendar = pd.DatetimeIndex(ref.day.unique()).sort_values()
    if end > calendar.max():
        print("WARNING: QH exceeds daily reference; calendar capped at", calendar.max())
    rows, coverage = [], []
    for product, group in a.groupby("product"):
        market = group.market.iloc[0]
        if product not in UNITS:
            raise ValueError("Check contract unit: " + product)
        unit, tick = UNITS[product]
        vols, cache = {}, {}
        for r in group.sort_values("contract").itertuples():
            if r.invalid != 0 or r.unordered != 0 or not r.bars:
                continue
            frame = read_contract(root / market / "300" / (r.contract + ".DAT"))
            vols[r.contract], sig, bars = transform(frame, product)
            cache[r.contract] = sig, bars
        full = pd.DataFrame(vols).dropna(how="all").index
        subset = ref[ref["product"] == product]
        leader = None if subset.empty else subset.set_index("day").symbol.to_dict()
        days = calendar[
            (calendar >= pd.Timestamp(group["first"].min()).normalize())
            & (calendar <= end)
        ]
        info = dict(
            product=product,
            files=len(group),
            first_full=full.min(),
            last_full=full.max(),
            source="prior_cache" if leader is None else "prior_daily",
            full_days=len(full.intersection(days)),
            selected=0,
            signals=0,
            no_fill=0,
        )
        for day, sym in choose(vols, days, leader):
            info["selected"] += 1
            sig, d = cache[sym]
            if day not in sig.index:
                continue
            window = d.reindex(day + pd.to_timedelta([605, 610, 890, 895], unit="min"))
            # At order time the 10:05 bar is known. Do not look ahead to choose a replacement.
            if not window.volume.iloc[0] > 0:
                continue
            info["signals"] += 1
            filled = bool((window.volume > 0).all() and (window.low > 0).all())
            info["no_fill"] += int(not filled)
            entry, close = window.open.iloc[[1, 3]] if filled else (np.nan, np.nan)
            rows.append(
                dict(
                    day=day,
                    symbol=sym,
                    product=product,
                    market=market,
                    unit=unit,
                    tick=tick,
                    entry=entry,
                    exit=close,
                    filled=filled,
                    **sig.loc[day].to_dict(),
                )
            )
        coverage.append(info)
    c = pd.DataFrame(coverage)
    save(c, "coverage")
    print(c.to_string(index=False))
    x = pd.DataFrame(rows).sort_values(["day", "symbol"]).reset_index(drop=True)
    x["target"] = (x.exit - x.entry) / x.mark * 10000
    x["gross"] = (x.exit - x.entry) * x.unit
    x["cost"] = (2 * x.tick + 0.0001 * (x.entry + x.exit)) * x.unit
    save(x, "samples")
    save(pd.DataFrame({"day": calendar[calendar <= end]}), "days")
    return x


def build(root):
    OUT.mkdir(parents=True, exist_ok=True)
    return panel(root, inventory(root), reference(root))


if __name__ == "__main__":
    build(next(Path("D:/QH-QMT").glob("*/datadir")))
