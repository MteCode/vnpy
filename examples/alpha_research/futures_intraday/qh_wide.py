"""QH cross-product intraday screen. Reads the local cache only."""

import re
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
from qh_panel import read_contract

# Empirical contract units and price grids from QH volume, turnover and prices.
# Scenarios only. Production specs and fees require broker confirmation.
UNITS = dict(
    ad=(10, 5),
    ag=(15, 1),
    al=(5, 5),
    ao=(20, 1),
    au=(1000, 0.02),
    br=(5, 5),
    bu=(10, 1),
    cu=(5, 10),
    fu=(10, 1),
    hc=(10, 1),
    ni=(1, 10),
    op=(40, 2),
    pb=(5, 5),
    rb=(10, 1),
    ru=(10, 5),
    sn=(1, 10),
    sp=(10, 2),
    ss=(5, 5),
    wr=(10, 1),
    zn=(5, 5),
    IC=(200, 0.2),
    IF=(300, 0.2),
    IH=(300, 0.2),
    IM=(200, 0.2),
    T=(10000, 0.005),
    TF=(10000, 0.005),
    TL=(10000, 0.01),
    TS=(20000, 0.002),
)
OUT = Path(__file__).resolve().parent / "output" / "wide"
FACTORS = {
    "F011": "量加权收盘位置",
    "F012": "影线不平衡",
    "F013": "放量冲高回落或探底回升",
    "F014": "趋势效率",
    "F015": "尾段加速反转",
    "F016": "增仓趋势确认",
    "F017": "减仓偏离回归",
    "F018": "最大量柱跟随",
    "F019": "突破前日区间",
    "F020": "开盘跳空回补",
}
BOUNDARIES = ["2026-09-01", "2026-11-01", "2026-12-15"]
SEGMENTS = ["train", "valid", "test", "new"]


def inputs(d, product):
    # same real contract for lagged levels and today's signals
    session = d.between_time("09:05", "15:15")
    g = session.groupby(session.index.normalize())
    n = 51 if product in ("TS", "TF", "T", "TL") else (48 if product.isupper() else 45)
    prior = g.agg({"high": "max", "low": "min", "volume": "sum", "close": "last"})
    prior.loc[g.size() != n, :] = np.nan
    x = d.between_time("09:35", "10:00").copy()
    day = x.index.normalize()
    group = x.groupby(day)
    span = x.high - x.low
    x["pressure"] = (2 * x.close - x.high - x.low) / span.replace(0, np.nan) * x.volume
    x["wick"] = (
        x[["open", "close"]].min(axis=1)
        - x.low
        - x.high
        + x[["open", "close"]].max(axis=1)
    ) * x.volume
    x["body"] = x.close - x.open
    x["path"] = x.body.abs()
    x["peak"] = x.body.where(group.volume.rank(method="first", ascending=False) == 1, 0)
    start = group.open.first()
    end = group.close.last()
    move = end - start
    oi = group.oi.last() - group.oi.first()
    vol = group.volume.sum()
    mid = x.at_time(time(9, 45)).close
    mid.index = mid.index.normalize()
    f = pd.DataFrame(index=end.index)
    f["mark"] = end
    f["reverse"] = -move / end
    f["F011"] = group.pressure.sum() / vol
    f["F012"] = group.wick.sum() / (vol * end)
    f["F013"] = ((group.high.max() + group.low.min() - 2 * end) / end).where(
        vol >= 1.5 * vol.shift().rolling(10).median(), 0
    )
    f["F014"] = (move / end).where(move.abs() >= 0.6 * group.path.sum(), 0)
    f["F015"] = (2 * mid - start - end) / end
    f["F016"] = (move / end).where((oi > 0) & (group.oi.min() > 0), 0)
    f["F017"] = (-move / end).where((oi < 0) & (group.oi.min() > 0), 0)
    f["F018"] = group.peak.sum() / end
    prev = prior.shift().reindex(f.index)
    f["F019"] = ((end - prev.high).clip(lower=0) + (end - prev.low).clip(upper=0)) / end
    opening = g.open.first().reindex(f.index)
    gap = opening - prev.close
    f["F020"] = (-gap / prev.close).where(gap * (end - prev.close) > 0, 0)
    ok = (
        (group.size() == 6)
        & (group.volume.min() > 0)
        & (vol >= 500)
        & (group.low.min() > 0)
    )
    return prior.volume, f[ok].fillna(0).round(12)


def prior_choice(volumes):
    v = pd.DataFrame(volumes).sort_index().shift()
    for day, row in v.iterrows():
        live = {
            sym: v
            for sym, v in row.items()
            if v >= 1000 and sym[-4:] > day.strftime("%y%m")
        }
        if live:
            yield day, max(live, key=live.get)


def panel(root):
    rows = []
    audit = []
    for product, (unit, tick) in UNITS.items():
        market = "IF" if product.isupper() else "SF"
        vols, cache = {}, {}
        for p in sorted((root / market / "300").glob(product + "????.DAT")):
            if not re.fullmatch(re.escape(product) + r"\d{4}", p.stem):
                continue
            try:
                d = read_contract(p)
            except (ValueError, OSError):
                audit.append((product, p.stem, "unreadable", 0))
                continue
            if d.empty:
                continue
            vols[p.stem], sig = inputs(d, product)
            cache[p.stem] = (d, sig)
        counts = dict(selected=0, signal=0, missing_execution=0, used=0)
        for day, sym in prior_choice(vols):
            counts["selected"] += 1
            d, sig = cache[sym]
            if day not in sig.index:
                continue
            counts["signal"] += 1
            keys = [day + pd.Timedelta(minutes=i) for i in (605, 610, 890, 895)]
            window = d.reindex(keys)
            if (
                window.volume.isna().any()
                or (window.volume <= 0).any()
                or (window.low <= 0).any()
            ):
                counts["missing_execution"] += 1
                continue
            entry, exit_ = window.open.iloc[[1, 3]]
            r = dict(
                day=day,
                product=product,
                symbol=sym,
                market=market,
                entry=entry,
                exit=exit_,
                unit=unit,
                tick=tick,
                cost=2 * tick * unit + 0.0001 * (entry + exit_) * unit,
                gross=(exit_ - entry) * unit,
                **sig.loc[day].to_dict(),
            )
            rows.append(r)
            counts["used"] += 1
        audit.extend((product, "", k, v) for k, v in counts.items())
    x = pd.DataFrame(rows).sort_values(["product", "day"])
    x["segment"] = pd.cut(
        x.day,
        [pd.Timestamp.min, *map(pd.Timestamp, BOUNDARIES), pd.Timestamp.max],
        labels=SEGMENTS,
        right=False,
    )
    x["budget"] = x.mark * x.unit * 0.15 <= 25000
    return x, pd.DataFrame(audit, columns=["product", "contract", "status", "days"])


def summarize(x):
    rows = []
    for prod, group in x.groupby("product"):
        for name in FACTORS:
            strategy = group.loc[group[name] != 0].copy()
            strategy["side"] = np.sign(strategy[name])
            strategy["net"] = strategy.side * strategy.gross - strategy.cost
            strategy["stress"] = strategy.net - strategy.cost
            row = dict(product=prod, factor=name)
            for k in SEGMENTS:
                g = strategy[strategy.segment == k]
                row[k + "_n"] = len(g)
                row[k] = g.net.sum()
                row[k + "_stress"] = g.stress.sum()
                row[k + "_budget"] = g.budget.mean()
                row[k + "_exbest"] = g.net.sum() - max(0, g.net.max())
                if len(g):
                    eq = np.r_[0, g.net.cumsum()]
                    row[k + "_drawdown"] = float((eq - np.maximum.accumulate(eq)).min())
            rows.append(row)
    metrics = pd.DataFrame(rows)
    metrics["candidate"] = (
        (metrics.train_n >= 30)
        & (metrics.valid_n >= 15)
        & (metrics.train_stress > 0)
        & (metrics.valid_stress > 0)
        & (metrics.train_exbest > 0)
        & (metrics.valid_exbest > 0)
    )
    metrics["passed"] = (
        metrics.candidate
        & (metrics.test_n >= 15)
        & (metrics.test_stress > 0)
        & (metrics.test_exbest > 0)
    )
    metrics["fits_50k"] = (
        metrics[["train_budget", "valid_budget", "test_budget"]].eq(1).all(axis=1)
    )
    return metrics


def main(root=None):
    OUT.mkdir(parents=True, exist_ok=True)
    if root is None:
        root = next(Path("D:/QH-QMT").glob("*/datadir"))
    x, audit = panel(root)
    x.to_csv(OUT / "features.csv", index=False)
    audit.to_csv(OUT / "coverage.csv", index=False)
    metrics = summarize(x)
    from qh_budget import compare

    compare(x, root, OUT, FACTORS)
    metrics.to_csv(OUT / "metrics.csv", index=False, float_format="%.4f")
    print(x.groupby("product").day.agg(["size", "min", "max"]))
    print(metrics[["candidate", "passed", "fits_50k"]].sum())
    print(
        metrics.loc[
            metrics.candidate,
            [
                "product",
                "factor",
                "train_n",
                "valid_n",
                "test_n",
                "train",
                "valid",
                "test",
                "test_stress",
                "fits_50k",
            ],
        ]
        .round(1)
        .to_string(index=False)
    )
    return metrics


if __name__ == "__main__":
    main()
