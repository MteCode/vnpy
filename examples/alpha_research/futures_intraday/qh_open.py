"""Read-only QH cache audit and fixed RB opening momentum experiment. No broker API."""

import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "output" / "qh_open"
TZ = timezone(timedelta(hours=8))
SYMBOL = "rb2701"


def raw(path):
    data = path.read_bytes()
    if len(data) < 8 or (len(data) - 8) % 64:
        raise ValueError("partial DAT")
    return np.frombuffer(data, dtype="<i4", offset=8).reshape(-1, 16)


def stamp(t):
    return datetime.fromtimestamp(int(t), TZ).strftime("%Y-%m-%d %H:%M")


def audit(root):
    rows = []
    for market in ("SF", "IF", "DF", "ZF", "INE", "GF"):
        for period in ("60", "300", "86400"):
            for path in (root / market / period).glob("*.DAT"):
                if path.stem.endswith("001") or not re.fullmatch(
                    r"[A-Za-z]+[0-9]{3,4}", path.stem
                ):
                    continue
                row = dict(market=market, period=period, contract=path.stem)
                try:
                    a = raw(path)
                    if not len(a):
                        raise ValueError("empty")
                    row.update(
                        bars=len(a),
                        first=stamp(a[0, 0]),
                        last=stamp(a[-1, 0]),
                        zero_volume=int((a[:, 6] <= 0).sum()),
                        unordered=int((np.diff(a[:, 0]) <= 0).sum()),
                        invalid=int(
                            (
                                (a[:, 1:5].min(axis=1) <= 0)
                                | (a[:, 2] != a[:, 1:5].max(axis=1))
                                | (a[:, 3] != a[:, 1:5].min(axis=1))
                            ).sum()
                        ),
                    )
                except (OSError, ValueError) as exc:
                    row["error"] = type(exc).__name__
                rows.append(row)
    return pd.DataFrame(rows)


def bars(root, period):
    a = raw(root / "SF" / period / (SYMBOL + ".DAT"))
    idx = pd.to_datetime(a[:, 0], unit="s") + pd.Timedelta(hours=8)
    if not idx.is_monotonic_increasing or not idx.is_unique:
        raise ValueError("time disorder")
    frame = pd.DataFrame(
        a[:, 1:5] / 1000, index=idx, columns=["open", "high", "low", "close"]
    )
    frame["volume"] = a[:, 6]
    return frame


def aggregate_rb(one):
    # QMT includes the separate auction print in the FIRST completed bar.
    ts = one.index
    auction = (ts.minute == 0) & ts.hour.isin([9, 21])
    moved = one.copy()
    moved.index = ts + pd.to_timedelta(auction.astype(int), unit="s")
    g = moved.resample("5min", label="right", closed="right")
    ref = g.agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
    # Auction prints must not substitute for a missing regular minute.
    n = one.loc[~auction].resample("5min", label="right", closed="right").size()
    return ref.loc[n.index[n.eq(5)]]


def cross_check(one, five):
    ref = aggregate_rb(one)
    idx = ref.index.intersection(five.index)
    matches = ref.loc[idx] == five.loc[idx]
    return dict(
        overlap=len(idx),
        ohlc_matches=int(matches.iloc[:, :4].all(axis=1).sum()),
        volume_matches=int(matches.volume.sum()),
    )


def signals(five):
    records = []
    for date, frame in five.groupby(five.index.normalize()):
        session = frame.copy()
        session.index = session.index.strftime("%H:%M")
        keys = ["09:05", "09:10", "09:15", "09:20", "09:25", "09:30"]
        if not set(keys).issubset(session.index):
            continue
        opening = session.loc[keys]
        if (
            (opening.volume <= 0).any()
            or opening.volume.sum() < 1000
            or (opening.low <= 0).any()
        ):
            continue
        factor = opening.close.iloc[-1] / opening.open.iloc[0] - 1
        # The 09:40 bar starts at 09:35, leaving five minutes after the signal.
        record = dict(
            date=date,
            factor=factor,
            direction=int(np.sign(factor)),
            opening_volume=opening.volume.sum(),
        )
        for tm, name in [("09:40", "entry"), ("14:55", "exit")]:
            record[name] = (
                session.loc[tm, "open"]
                if tm in session.index and session.loc[tm, "volume"] > 0
                else np.nan
            )
        records.append(record)
    x = pd.DataFrame(
        records,
        columns=["date", "factor", "direction", "opening_volume", "entry", "exit"],
    )
    x["date"] = pd.to_datetime(x.date)
    x["period"] = np.where(
        x.date < pd.Timestamp("2026-10-01"), "development", "holdout"
    )
    x["forward"] = x.exit / x.entry - 1
    x["gross"] = (x.exit - x.entry) * x.direction * 10
    for cost in (0, 30, 50):
        x[f"net{cost}"] = x.gross - cost * x.direction.abs()
    return x


def metrics(x):
    v = x.dropna(subset=["forward"])
    t = v[v.direction != 0]
    eq = 50000 + np.r_[0, t.net30.cumsum()]
    return dict(
        days=len(x),
        missing=len(x) - len(v),
        trades=len(t),
        rank_ic=round(v.factor.rank().corr(v.forward.rank()), 4)
        if len(v) > 2
        else None,
        gross=float(t.gross.sum()),
        net30=float(t.net30.sum()),
        net50=float(t.net50.sum()),
        win_rate=float((t.net30 > 0).mean()) if len(t) else None,
        max_drawdown=float((eq / np.maximum.accumulate(eq) - 1).min()),
    )


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    root = next(Path("D:/QH-QMT").glob("*/datadir"))
    refresh = {"status": "user_managed"}
    from qh_wide import main as run_wide

    run_wide(root)
    coverage = audit(root)
    coverage.to_csv(OUT / "coverage.csv", index=False)
    print(coverage.groupby(["market", "period"])["last"].agg(["size", "min", "max"]))
    five = bars(root, "300")
    one = bars(root, "60")
    check = cross_check(one, five)
    alt = aggregate_rb(one)
    if one.empty:
        raise ValueError("No 1m data")
    x = signals(five)
    if not alt.empty and len(alt.between_time("09:05", "09:30")) >= 6:
        test = signals(alt).dropna(subset=["forward"])
        paired = x.merge(test, on="date", suffixes=("_5", "_1"))
        check["paired_days"] = len(paired)
        check["direction_diff"] = int((paired.direction_5 != paired.direction_1).sum())
        check["fill_diff"] = int(
            (
                (paired.entry_5 != paired.entry_1) | (paired.exit_5 != paired.exit_1)
            ).sum()
        )
    x.to_csv(OUT / "daily.csv", index=False)
    summary = dict(
        run=datetime.now(TZ).isoformat(),
        download=refresh,
        symbol=SYMBOL,
        last_bar=str(five.index[-1]),
        cross_check=check,
        stale=five.index[-1].date() < datetime.now(TZ).date(),
        research_only=True,
        results={k: metrics(v) for k, v in x.groupby("period")},
    )
    from qh_panel import run_panel

    summary["panel"] = run_panel(root, OUT)
    selected = coverage[
        (coverage.market == "SF")
        & coverage.contract.str.match(r"^(rb|hc|bu|fu)[0-9]{4}$")
    ]
    today = datetime.now(TZ).strftime("%Y-%m-%d")
    summary["updated_today"] = {
        str(k): {"total": len(v), "updated": int(v["last"].str.startswith(today).sum())}
        for k, v in selected.groupby("period")
    }
    text = json.dumps(summary, indent=2)
    print(text)
    (OUT / "summary.json").write_text(text, encoding="utf8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    if sys.stdout is None or sys.stderr is None:
        sys.stdout = sys.stderr = (OUT / "task.log").open("a", encoding="utf8")
    main()
