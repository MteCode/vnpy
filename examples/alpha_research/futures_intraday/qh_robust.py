"""Frozen risk rules on monthly walk-forward signals, offline only."""

import argparse
from dataclasses import dataclass
from datetime import time
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from vnpy_ctastrategy import CtaTemplate
from vnpy_ctastrategy.backtesting import BacktestingEngine
from vnpy.trader.constant import Direction, Exchange, Interval
from vnpy.trader.object import BarData

from qh_budget import BUDGETS
from qh_mine import tree_fit
from qh_selective import prepare, read, rank, choose_rows
from qh_universe import BASE, archives, read_contract

OUT = BASE / "output" / "robust"
EXCHANGE = {
    "SF": Exchange.SHFE,
    "DF": Exchange.DCE,
    "ZF": Exchange.CZCE,
    "IF": Exchange.CFFEX,
}
REGIME = ["range_z", "vol_z", "liquidity_z", "trend_strength", "breadth", "dispersion"]
START = pd.Timestamp("2026-08-01")


def save(frame, name):
    OUT.mkdir(exist_ok=True, parents=True)
    frame.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")


def add_regime(x):
    # Inputs below are already lagged in qh_selective.context. No current-day outcome.
    x = x.sort_values(["symbol", "day"]).copy()
    for raw, key in [
        ("prev_range", "range_z"),
        ("session_risk_5", "vol_z"),
        ("adv", "liquidity_z"),
    ]:
        g = x.groupby("symbol")[raw]
        lag = g.shift().groupby(x.symbol).rolling(20, min_periods=8)
        mean = lag.mean().droplevel(0)
        std = lag.std().droplevel(0).replace(0, np.nan)
        x[key] = ((x[raw] - mean) / std).clip(-4, 4)
    x["trend_strength"] = x.session_ratio_10.abs().clip(0, 4)
    x["breadth"] = np.sign(x.prev_intraday).groupby(x.day).transform("mean")
    x["dispersion"] = x.groupby("day").prev_intraday.transform("std")
    return x.sort_values(["day", "symbol"])


def consensus(core, state):
    # Only trade the smaller of two same-direction forecasts.
    return np.sign(core) * np.minimum(core.abs(), state.abs()).where(
        core * state > 0, 0.0
    )


def fit(panel, cal):
    original = panel.loc[:, "reverse":"channel_20"].columns.tolist()
    outputs = []
    folds = []
    for suffix, z in [("", panel), ("_no_pg", panel[panel["product"] != "pg"])]:
        x = add_regime(z)
        monthly = []
        for period, test in x.groupby(x.day.dt.to_period("M")):
            if period < pd.Period("2026-05"):
                continue
            gap = cal[cal < period.start_time][-1]
            train = x[(x.day < gap) & x.filled]
            if train.day.nunique() < 60:
                continue
            test = test.copy()
            for key, columns in [("core", original), ("state", original + REGIME)]:
                model = tree_fit(train, columns)
                test[key] = model.predict(test[columns])
                model.booster_.save_model(str(OUT / f"{key}{suffix}_{period}.txt"))
            test["agree"] = consensus(test.core, test.state)
            if not suffix:
                test["transfer"] = np.nan
                for m, part in test.groupby("market"):
                    # Exclude the whole target market, including from training features.
                    other = train[train.market != m]
                    if len(other) >= 200:
                        test.loc[part.index, "transfer"] = tree_fit(
                            other, original
                        ).predict(part[original])
            test["train_end"] = train.day.max()
            folds.append(
                dict(
                    month=str(period),
                    exclude_pg=bool(suffix),
                    train_end=train.day.max(),
                    train_n=len(train),
                    test_start=test.day.min(),
                    test_n=len(test),
                )
            )
            monthly.append(test)
        pred = pd.concat(monthly, ignore_index=True)
        save(pred, "signals" + suffix)
        outputs.append(pred)
    save(pd.DataFrame(folds), "folds")
    return outputs


def stop_distance(row):
    # Fixed at order time. One historical session standard deviation, at least 3 ticks.
    risk = row.session_risk_10
    if not np.isfinite(risk) or risk <= 0:
        risk = row.prev_range / 2
    if not np.isfinite(risk) or risk <= 0:
        risk = 0.01
    return max(3, np.ceil(row.order_price * risk / row.tick)) * row.tick


class LiquidEngine(BacktestingEngine):
    def cross_limit_order(self):
        if self.bar.volume > 0:
            super().cross_limit_order()


class RiskReplay(CtaTemplate):
    def on_init(self):
        self.reason = ""
        self.anchor = None
        self.pending = False

    def on_trade(self, trade):
        if self.pos:
            self.anchor = trade.price

    def on_bar(self, b):
        clock = b.datetime.time()
        p = b.close_price
        if clock == self.submit:
            if self.side > 0:
                self.buy(p * 1.03, 1)
            else:
                self.short(p * 0.97, 1)
            return
        self.cancel_all()
        if not self.pos:
            return
        if self.exit_rule == "trail":
            self.anchor = self.side * max(self.anchor * self.side, p * self.side)
        if not self.pending:
            if clock >= time(14, 50):
                self.reason = "time"
            elif (
                self.exit_rule != "time"
                and (self.anchor - p) * self.side >= self.distance
            ):
                self.reason = self.exit_rule
            else:
                return
            self.pending = True
        if self.pos > 0:
            self.sell(p * 0.97, 1)
        else:
            self.cover(p * 1.03, 1)


def replay(
    bars,
    market,
    symbol,
    unit,
    tick,
    side,
    exit_rule,
    distance,
    delay,
    submit_minute=605,
):
    engine = LiquidEngine()
    engine.output = lambda *_: None
    engine.set_parameters(
        symbol + "." + EXCHANGE[market].value,
        Interval.MINUTE,
        bars[0].datetime,
        0,
        0,
        float(unit),
        float(tick),
        50000,
        bars[-1].datetime,
    )
    engine.add_strategy(RiskReplay, {})
    strat = engine.strategy
    strat.side = side
    strat.exit_rule = exit_rule
    strat.distance = distance
    strat.submit = time(*divmod(submit_minute + 5 * int(delay), 60))
    engine.history_data = bars
    engine.run_backtesting()
    fills = list(engine.trades.values())
    if engine.datetime != bars[-1].datetime:
        raise ValueError(f"CTA stopped early: {symbol}")
    if not fills:
        return None
    if (
        len(fills) != 2
        or strat.pos
        or (fills[0].direction == Direction.LONG) != (side > 0)
        or fills[0].direction == fills[1].direction
    ):
        raise ValueError(f"Unclosed or incorrect trade: {symbol} {bars[0].datetime}")
    return (
        fills[0].datetime,
        fills[0].price,
        fills[1].datetime,
        fills[1].price,
        strat.reason,
    )


def engine_cache(reader, root):
    @cache
    def data(sym, market):
        return reader(root / market / "300" / (sym + ".DAT"))

    @cache
    def session(sym, market, day):
        d = (
            data(sym, market)
            .loc[day.strftime("%Y-%m-%d")]
            .between_time("10:05", "15:00")
        )
        return [
            BarData(
                symbol=sym,
                exchange=EXCHANGE[market],
                gateway_name="QH",
                interval=Interval.MINUTE,
                datetime=r.Index.to_pydatetime(),
                open_price=r.open,
                high_price=r.high,
                low_price=r.low,
                close_price=r.close,
                volume=r.volume,
            )
            for r in d.itertuples()
        ]

    @cache
    def execute(
        sym, market, day, unit, tick, side, rule, distance, delay, submit_minute=605
    ):
        return replay(
            session(sym, market, day),
            market,
            sym,
            unit,
            tick,
            side,
            rule,
            distance,
            delay,
            submit_minute,
        )

    return execute


@dataclass(frozen=True)
class Rule:
    name: str
    model: str = "core"
    cap: bool = False
    exit: str = "time"
    delay: bool = False
    risk_cap: float = 0.0


RULES = [
    Rule("baseline"),
    Rule("limit", cap=True),
    Rule("stop", exit="stop"),
    Rule("trail", exit="trail"),
    Rule("combined", cap=True, exit="trail"),
    Rule("state", "state"),
    Rule("state_combined", "state", True, "trail"),
    Rule("delayed", delay=True),
    Rule("transfer", "transfer"),
    Rule("agree", "agree"),
    Rule("risk", "agree", risk_cap=0.015),
    Rule("risk_late", "agree", risk_cap=0.015, delay=True),
    Rule("risk_stop", "agree", risk_cap=0.015, exit="stop"),
]


def simulate(days, batches, rule, capital, mult, execute, omit=None):
    equity = high = capital
    curve = []
    fills = []
    used = {}
    misses = 0
    for i, day in enumerate(days):
        start = equity
        if day in batches:
            blocked = {omit}
            if rule.cap:
                blocked.update(
                    k for k, v in used.items() if len(v) >= 2 and i - v[-2] < 10
                )
            eligible = (
                r
                for r in batches[day]
                if r.product not in blocked
                and (
                    not rule.risk_cap
                    or stop_distance(r) * r.unit <= rule.risk_cap * min(start, capital)
                )
            )
            for r, side in choose_rows(
                eligible, rule.model, min(capital, equity) * 0.5
            ):
                dist = stop_distance(r)
                result = execute(
                    r.symbol,
                    r.market,
                    day,
                    r.unit,
                    r.tick,
                    side,
                    rule.exit,
                    dist,
                    rule.delay,
                )
                if result is None:
                    misses += 1
                    continue
                tin, entry, tout, exit_, reason = result
                if not rule.delay and (
                    not np.isclose(entry, r.entry)
                    or (reason == "time" and not np.isclose(exit_, r.exit))
                ):
                    raise ValueError(f"Changed source or fill {day} {r.symbol}")
                cost = (
                    (2 * r.tick + (entry + exit_) * (0.0001 + r.impact_bp / 10000))
                    * r.unit
                    * mult
                )
                net = (exit_ - entry) * r.unit * side - cost
                equity += net
                used.setdefault(r.product, []).append(i)
                fills.append(
                    dict(
                        day=day,
                        product=r.product,
                        symbol=r.symbol,
                        side=side,
                        entry=entry,
                        exit=exit_,
                        entry_bar=tin,
                        exit_bar=tout,
                        reason=reason,
                        distance=dist,
                        net=net,
                        cost=cost,
                        sector=r.sector,
                        margin=r.margin,
                    )
                )
        high = max(high, equity)
        curve.append(
            dict(day=day, equity=equity, net=equity - start, dd=equity / high - 1)
        )
    d = pd.DataFrame(curve)
    t = pd.DataFrame(fills)
    stat = dict(
        trades=len(t),
        misses=misses,
        stops=(t.reason != "time").sum() if len(t) else 0,
        net=equity - capital,
        ret=100 * (equity / capital - 1),
        dd=100 * d.dd.min(),
        win=(t.net > 0).mean() * 100 if len(t) else np.nan,
        positive_months=(d.groupby(d.day.dt.to_period("M")).net.sum() > 0).sum(),
        max_share=t["product"].value_counts(normalize=True).max() * 100
        if len(t)
        else 0,
    )
    return stat, d, t


def evaluate(preds, cal, execute):
    stats = []
    curves = []
    trades = []
    omitted = []
    for no_pg, pred in enumerate(preds):
        ranked = {
            model: {
                day: tuple(g.itertuples())
                for day, g in rank(pred, model).groupby("day")
            }
            for model in ("core", "state", "transfer", "agree")
            if model in pred
        }
        for period, days in [
            ("early", cal[(cal >= pred.day.min()) & (cal < START)]),
            ("main", cal[(cal >= START) & (cal <= pred.day.max())]),
            ("full", cal[(cal >= pred.day.min()) & (cal <= pred.day.max())]),
        ]:
            if days.empty:
                continue
            for rule in RULES:
                if rule.model not in ranked:
                    continue
                for capital in BUDGETS:
                    for mult in (1, 2, 3):
                        params = dict(
                            period=period,
                            model=rule.name,
                            no_pg=no_pg,
                            capital=capital,
                            mult=mult,
                        )
                        args = (days, ranked[rule.model], rule, capital, mult, execute)
                        stat, d, t = simulate(*args)
                        stats.append({**params, **stat})
                        curves.append(d.assign(**params))
                        if t.empty:
                            continue
                        trades.append(t.assign(**params))
                        if (
                            period in ("main", "full")
                            and not no_pg
                            and capital == 50000
                            and mult == 1
                            and rule.name
                            in (
                                "baseline",
                                "limit",
                                "combined",
                                "state",
                                "stop",
                                "trail",
                                "agree",
                                "risk",
                                "risk_stop",
                            )
                        ):
                            for k in sorted(t["product"].unique()):
                                alt = simulate(*args, omit=k)[0]
                                omitted.append(
                                    dict(
                                        period=period,
                                        model=rule.name,
                                        excluded=k,
                                        **alt,
                                    )
                                )
    perf = pd.DataFrame(stats)
    save(perf, "performance")
    save(pd.concat(curves, ignore_index=True), "equity")
    save(pd.concat(trades, ignore_index=True), "trades")
    save(pd.DataFrame(omitted), "exclude_one")
    print("Replay", execute.cache_info())
    print(
        perf.query("capital==50000 and mult==1 and no_pg==0")
        .round(2)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    root = args.root or next(Path("D:/QH-QMT").glob("*/datadir"))
    x = read("samples")
    x.day = pd.to_datetime(x.day)
    cal = pd.DatetimeIndex(read("calendar").day)
    old, _ = archives()

    def reader(path):
        return read_contract(path) if path.exists() else old[path.stem]

    OUT.mkdir(exist_ok=True, parents=True)
    panel = prepare(x, cal, reader, root)
    preds = fit(panel, cal)
    evaluate(preds, cal, engine_cache(reader, root))


if __name__ == "__main__":
    main()
