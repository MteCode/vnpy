"""Confirm simulated fills in vn.py, then apply independent capital scenarios."""

from datetime import time

import numpy as np
import pandas as pd
from qh_panel import read_contract
from vnpy_ctastrategy import CtaTemplate
from vnpy_ctastrategy.backtesting import BacktestingEngine

from vnpy.trader.constant import Direction, Exchange, Interval
from vnpy.trader.object import BarData

BUDGETS = (50000, 100000, 150000)


class Verify(CtaTemplate):
    def on_init(self):
        pass

    def on_bar(self, bar):
        self.cancel_all()
        now = bar.datetime.time()
        if now == time(10, 5):
            side = self.sides[bar.datetime.date()]
            if side > 0:
                self.buy(bar.close_price * 1.03, 1)
            if side < 0:
                self.short(bar.close_price * 0.97, 1)
        if now == time(14, 50) and self.pos:
            if self.pos > 0:
                self.sell(bar.close_price * 0.97, 1)
            else:
                self.cover(bar.close_price * 1.03, 1)


def verify(root, x, factors, reader=read_contract):
    checked = 0
    for sym, g in x.groupby("symbol"):
        meta = g.iloc[0]
        exchange = {
            "IF": Exchange.CFFEX,
            "SF": Exchange.SHFE,
            "DF": Exchange.DCE,
            "ZF": Exchange.CZCE,
        }[meta.market]
        d = reader(root / meta.market / "300" / (sym + ".DAT"))
        d = d[d.index.normalize().isin(g.day)].between_time("10:05", "14:55")
        bars = [
            BarData(
                symbol=sym,
                exchange=exchange,
                datetime=r.Index.to_pydatetime(),
                gateway_name="QH_CACHE",
                interval=Interval.MINUTE,
                open_price=r.open,
                high_price=r.high,
                low_price=r.low,
                close_price=r.close,
                volume=r.volume,
            )
            for r in d.itertuples()
        ]
        for factor in factors:
            expected = g[g[factor] != 0]
            if expected.empty:
                continue
            e = BacktestingEngine()
            e.output = lambda *_: None
            e.set_parameters(
                sym + "." + exchange.value,
                Interval.MINUTE,
                bars[0].datetime,
                0,
                0,
                float(meta.unit),
                float(meta.tick),
                150000,
                bars[-1].datetime,
            )
            e.add_strategy(Verify, {})
            e.strategy.sides = dict(zip(g.day.dt.date, np.sign(g[factor])))
            e.history_data = bars
            e.run_backtesting()
            trades = list(e.trades.values())
            if e.strategy.pos or len(trades) != 2 * len(expected):
                raise ValueError("incomplete " + sym + factor)
            for start, end, r in zip(trades[::2], trades[1::2], expected.itertuples()):
                if (
                    start.datetime.date() != r.day.date()
                    or end.datetime.date() != r.day.date()
                    or start.datetime.time() != time(10, 10)
                    or end.datetime.time() != time(14, 55)
                    or not np.allclose(
                        [start.price, end.price], [r.entry, r.exit], rtol=0, atol=1e-7
                    )
                    or (start.direction == Direction.LONG) != (getattr(r, factor) > 0)
                ):
                    raise ValueError("fill mismatch " + sym + factor)
                checked += 1
    return checked


def simulate(signals, capital, cost_scale=1):
    equity = capital
    high = capital
    worst = 0
    profit = np.zeros(len(signals))
    eligible = np.zeros(len(signals), dtype=bool)
    for j, (margin, pnl, cost) in enumerate(signals):
        if margin > min(capital, equity) * 0.5:
            continue
        eligible[j] = True
        profit[j] = pnl - cost * cost_scale
        equity += profit[j]
        high = max(high, equity)
        worst = min(worst, equity / high - 1)
    return eligible, profit, worst


def compare(x, root, out, factors):
    count = verify(root, x, factors)
    print("CTA trades verified", count)
    results = []
    tracks = []
    for product, g in x.groupby("product"):
        for factor in [*factors, "reverse"]:
            t = g[g[factor] != 0]
            base = np.column_stack(
                [t.mark * t.unit * 0.15, t.gross * np.sign(t[factor]), t.cost]
            )
            segments = t.segment.to_numpy()
            for cap in BUDGETS:
                take, p, dd = simulate(base, cap)
                stressed, loss, _ = simulate(base, cap, 2)
                if take.any() and factor != "reverse":
                    trades = t.loc[
                        take, ["day", "symbol", "entry", "exit", "cost", "segment"]
                    ].copy()
                    trades["capital"] = cap
                    trades["factor"] = factor
                    trades["side"] = np.sign(t.loc[take, factor])
                    trades["net"] = p[take]
                    trades["equity"] = cap + p[take].cumsum()
                    tracks.append(trades)
                r = dict(
                    product=product,
                    factor=factor,
                    capital=cap,
                    n=take.sum(),
                    best=p.max(initial=0),
                    exbest=p.sum() - p.max(initial=0),
                    wins=(p > 0).sum(),
                    skipped=len(t) - take.sum(),
                    net=p.sum(),
                    stress=loss.sum(),
                    drawdown=dd,
                    return_pct=100 * p.sum() / cap,
                )
                for s in ["train", "valid", "test", "new"]:
                    ps = p[take & (segments == s)]
                    r[s + "_n"] = len(ps)
                    r[s] = ps.sum()
                    r[s + "_stress"] = loss[segments == s].sum()
                    r[s + "_stress_n"] = (stressed & (segments == s)).sum()
                    r[s + "_exbest"] = ps.sum() - max(0, ps.max(initial=0))
                r["pass"] = all(
                    min(r[s + "_n"], r[s + "_stress_n"]) >= min_n
                    and min(r[s], r[s + "_stress"], r[s + "_exbest"]) > 0
                    for s, min_n in [("train", 30), ("valid", 15), ("test", 15)]
                )
                results.append(r)
    b = pd.DataFrame(results)
    if tracks:
        pd.concat(tracks).to_csv(out / "trades.csv", index=False, float_format="%.5f")
    from qh_dashboard import dashboard

    dashboard(x, b[b.factor != "reverse"], out, factors, count)
    b.to_csv(out / "budgets.csv", index=False, float_format="%.4f")
    print(
        b[b.factor != "reverse"]
        .groupby("capital")
        .agg(active=("n", lambda v: sum(v > 0)), passed=("pass", "sum"))
    )
    print(
        b.loc[
            b["pass"],
            ["product", "factor", "capital", "n", "net", "stress", "drawdown"],
        ].to_string(index=False)
    )
    return b
