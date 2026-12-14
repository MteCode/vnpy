"""Ten independent 1-lot factor experiments. Offline only. 5-minute bars labelled by end time."""

from collections import defaultdict
from datetime import time

import numpy as np
import pandas as pd
from vnpy_ctastrategy import CtaTemplate
from vnpy_ctastrategy.backtesting import BacktestingEngine

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData

PRODUCTS = ("rb", "hc", "bu", "fu")
FACTORS = tuple(f"F{i:03d}" for i in range(1, 11))
FORWARD = pd.Timestamp("2026-12-11")
CUT = pd.Timestamp("2026-10-01")


def read_contract(path):
    from qh_open import raw

    a = raw(path)
    idx = pd.to_datetime(a[:, 0], unit="s") + pd.Timedelta(hours=8)
    if not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError(path.name)
    df = pd.DataFrame(
        a[:, 1:5] / 1000, index=idx, columns=["open", "high", "low", "close"]
    )
    df["volume"] = a[:, 6]
    df["amount"] = a[:, 8:10].copy().view("<i8").ravel()
    df["oi"] = a[:, 10]
    return df


def select(dfs):
    # Only prior observed session volume is visible. Never rank on signal-day volume.
    volumes = {}
    for sym, d in dfs.items():
        g = d.volume.groupby(d.index.normalize())
        volumes[sym] = g.sum().where(g.size() == 45)
    v = pd.DataFrame(volumes).sort_index().shift()
    for day, row in v.iterrows():
        eligible = {
            s: x for s, x in row.items() if x > 0 and s[-4:] > day.strftime("%y%m")
        }
        if eligible:
            yield day, max(eligible, key=eligible.get)


def night_reversal(d):
    # Use the immediately preceding observed session date, including Friday for Monday.
    dates = d.between_time("09:05", "15:00").index.normalize().unique()
    if dates.empty:
        return pd.Series(dtype=float)
    night = d.between_time("21:05", "23:00")
    g = night.groupby(night.index.normalize())
    ok = (g.size() == 24) & (g.volume.min() > 0) & (g.low.min() > 0)
    values = np.sign(g.open.first() - g.close.last()).where(ok)
    previous = pd.Series(dates, index=dates).shift()
    lag = previous.index.to_series() - previous
    return previous.map(values).where(lag.dt.days.isin([1, 3]))


def features(d):
    x = d.between_time("09:05", "09:30").copy()
    g = x.groupby(x.index.normalize())
    f = pd.DataFrame(
        {
            "start": g.open.first(),
            "end": g.close.last(),
            "volume": g.volume.sum(),
            "amount": g.amount.sum(),
        }
    )
    f["baseline"] = f.volume.shift().rolling(10, min_periods=10).median()
    f = f[
        (g.size() == 6) & (g.volume.min() > 0) & (f.volume >= 1000) & (g.low.min() > 0)
    ]
    f["F001"] = np.sign(f.end - f.start)
    f["F002"] = -f.F001
    f["F003"] = f.F001.where((f.volume >= 1.5 * f.baseline) & (f.baseline > 0), 0)
    vwap = f.amount / (10 * f.volume)
    f["F006"] = np.sign(vwap - f.end).where(
        vwap.between(g.low.min().loc[f.index] - 0.01, g.high.max().loc[f.index] + 0.01),
        0,
    )
    f["return30"] = f.end / f.start - 1
    f["F010"] = 0
    if "oi" in x:
        oi_delta = (g.oi.last() - g.oi.first()).where(g.oi.min() > 0).reindex(f.index)
        f["oi_change"] = oi_delta
        f["F004"] = np.sign(oi_delta).fillna(0)
        f["F005"] = f.F002.where(oi_delta < 0, 0)
    else:
        f["F004"] = f["F005"] = 0
    first = x.between_time("09:05", "09:20")
    box = first.groupby(first.index.normalize())
    width = (box.high.max() - box.low.min()) / box.open.first()
    quiet = width < width.shift().rolling(10).median()
    long = f.end > box.high.max().reindex(f.index)
    short = f.end < box.low.min().reindex(f.index)
    f["F007"] = (long.astype(int) - short.astype(int)).where(quiet.reindex(f.index), 0)
    f["F008"] = night_reversal(d).reindex(f.index).fillna(0)
    for m in (15, 25):
        prior = x.at_time(time(9, m)).close
        prior.index = prior.index.normalize()
        f[f"leg{30 - m}"] = np.sign(f.end - prior.reindex(f.index))
    f["F009"] = f.F001.where((f.F001 == f.leg5) & (f.F001 == f.leg15), 0)
    return f


def strength(returns):
    # Cross-sectional universe must be complete. No arbitrary tie breaks.
    valid = returns.notna().all(axis=1)
    scores = returns.rank(axis=1, method="average")
    sides = (scores == len(returns.columns)).astype(int) - (scores == 1).astype(int)
    sides.loc[~valid | (sides.abs().sum(axis=1) != 2), :] = 0
    return sides


class Replay(CtaTemplate):
    """The signal tape is generated only from the opening window and prior days."""

    def on_init(self):
        pass

    def on_bar(self, bar):
        self.cancel_all()
        ts = bar.datetime
        if ts.time() == time(9, 35):
            side = self.tape.get(ts.date(), 0)
            if side > 0:
                self.buy(bar.close_price * 1.03, 1)
            elif side < 0:
                self.short(bar.close_price * 0.97, 1)
        if ts.time() == time(14, 50):
            if self.pos > 0:
                self.sell(bar.close_price * 0.97, 1)
            elif self.pos < 0:
                self.cover(bar.close_price * 1.03, 1)


def replay(sym, bars, tape):
    e = BacktestingEngine()
    e.output = lambda *_: None
    e.set_parameters(
        sym + ".SHFE",
        Interval.MINUTE,
        bars[0].datetime,
        0,
        0,
        10,
        1,
        50000,
        bars[-1].datetime,
    )
    e.add_strategy(Replay, {})
    e.strategy.tape = tape
    e.history_data = bars
    e.run_backtesting()
    trades = list(e.trades.values())
    if e.strategy.pos or len(trades) != 2 * sum(v != 0 for v in tape.values()):
        raise ValueError("Incomplete CTA fills for " + sym)
    out = {}
    for entry, exit_ in zip(trades[::2], trades[1::2]):
        day = entry.datetime.date()
        if (
            day != exit_.datetime.date()
            or entry.datetime.time() != time(9, 40)
            or exit_.datetime.time() != time(14, 55)
        ):
            raise ValueError("Unexpected execution clock")
        out[day] = (entry.price, exit_.price)
    return out


def prepare(root, prod, skips):
    folder = root / "SF" / "300"
    dfs = {
        p.stem: read_contract(p)
        for p in sorted(folder.glob(prod + "[0-9][0-9][0-9][0-9].DAT"))
    }
    pools = defaultdict(list)
    for day, sym in select(
        {k: v.between_time("09:05", "15:00") for k, v in dfs.items()}
    ):
        pools[sym].append(day)
    for sym, days in pools.items():
        d = dfs[sym]
        f = features(d)
        for day in days:
            if day not in f.index:
                skips.append((day, sym, "opening filter"))
        chosen = f.loc[f.index.isin(days)].copy()
        if len(chosen):
            chosen["contract"] = sym
            chosen["product"] = prod
            yield sym, d, chosen


def evaluate(prepared, skips):
    for sym, d, f in prepared:
        prod = f["product"].iloc[0]
        days = f.index
        active = {}
        bars = []
        for day in days:
            session = d.loc[day : day + pd.Timedelta(hours=15)]
            keys = [day + pd.Timedelta(minutes=n) for n in (575, 580, 890, 895)]
            if (
                not all(k in session.index for k in keys)
                or (session.loc[keys, "volume"] <= 0).any()
            ):
                skips.append((day, sym, "missing or zero-volume execution window"))
                continue
            active[day] = f.loc[day]
            for r in session.itertuples():
                bars.append(
                    BarData(
                        symbol=sym,
                        exchange=Exchange.SHFE,
                        datetime=r.Index.to_pydatetime(),
                        gateway_name="QH_CACHE",
                        interval=Interval.MINUTE,
                        open_price=r.open,
                        high_price=r.high,
                        low_price=r.low,
                        close_price=r.close,
                        volume=r.volume,
                    )
                )
        if not bars:
            continue
        for factor in FACTORS:
            tape = {day.date(): int(row[factor]) for day, row in active.items()}
            pairs = replay(sym, bars, tape)
            for day, (entry, exit_) in pairs.items():
                direction = tape[day]
                gross = (exit_ - entry) * direction * 10
                yield dict(
                    product=prod,
                    contract=sym,
                    day=pd.Timestamp(day),
                    factor=factor,
                    direction=direction,
                    entry=entry,
                    exit=exit_,
                    gross=gross,
                    net30=gross - 30,
                    net50=gross - 50,
                )


def run_panel(root, out):
    skips = []
    prepared = [item for prod in PRODUCTS for item in prepare(root, prod, skips)]
    signals = pd.concat([item[2] for item in prepared])
    returns = signals.pivot(columns="product", values="return30").reindex(
        columns=PRODUCTS
    )
    sides = strength(returns)
    for sym, d, f in prepared:
        f["F010"] = sides.loc[f.index, f["product"].iloc[0]]
    signals = pd.concat([item[2] for item in prepared]).sort_index()
    signals.to_csv(out / "factor_signals.csv", index_label="day")
    data = pd.DataFrame(list(evaluate(prepared, skips)))
    if data.empty:
        raise ValueError("No eligible contracts")
    data = data.sort_values(["product", "factor", "day"])
    data["sample"] = np.select(
        [data.day < CUT, data.day < FORWARD], ["early", "late"], default="forward"
    )
    if data.duplicated(["product", "factor", "day"]).any():
        raise ValueError("Duplicate fill day")
    data.to_csv(out / "vnpy_trades.csv", index=False)
    pd.DataFrame(skips, columns=["day", "contract", "reason"]).to_csv(
        out / "skipped.csv", index=False
    )
    rows = []
    for key, g in data.groupby(["product", "factor", "sample"]):
        eq = 50000 + np.r_[0, g.net30.cumsum()]
        rows.append(
            (
                *key,
                len(g),
                g.gross.sum(),
                g.net30.sum(),
                g.net50.sum(),
                (g.net30 > 0).mean(),
                (eq / np.maximum.accumulate(eq) - 1).min(),
            )
        )
    result = pd.DataFrame(
        rows,
        columns=[
            "product",
            "factor",
            "sample",
            "trades",
            "gross",
            "net30",
            "net50",
            "win_rate",
            "max_dd",
        ],
    )
    result.to_csv(out / "vnpy_metrics.csv", index=False)
    from qh_report import scorecard

    scorecard(result, out, data, signals)
    return dict(
        trades_across_scenarios=len(data),
        first=str(data.day.min()),
        last=str(data.day.max()),
        skipped=len(skips),
    )
