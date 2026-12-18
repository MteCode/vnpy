"""Offline multi-contract replay of the frozen QH monthly models."""

from dataclasses import dataclass
from datetime import time, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from vnpy.trader.constant import Interval, Offset
from vnpy.trader.object import BarData
from vnpy_portfoliostrategy import BacktestingEngine, StrategyTemplate
from vnpy_portfoliostrategy.backtesting import PortfolioDailyResult

from qh_robust import EXCHANGE, OUT, REGIME, RULES, consensus, stop_distance
from qh_selective import choose_rows, rank
from qh_universe import BASE, archives, read_contract

OUTPUT = BASE / "output" / "portfolio"
OPTIONS = {r.name: r for r in RULES if r.model != "transfer"}
CALENDAR = BASE / "output" / "selective" / "calendar.csv"


def predictions(start=None, end=None, no_pg=False):
    """Use only decision-time features. Never read previous fills or scores."""
    suffix = "_no_pg" if no_pg else ""
    path = OUT / f"signals{suffix}.csv"
    features = [
        "reverse",
        *(f"F{i:03}" for i in range(11, 21)),
        "range_bp",
        "position",
        "open_move",
        "oi_growth",
        "turnover",
    ]
    features += [
        f"{key}_{period}"
        for period in (2, 3, 6)
        for key in (
            "vwap_gap",
            "pressure",
            "volatility",
            "impulse",
            "volume_surge",
            "oi_change",
            "momentum",
        )
    ]
    features += ["overnight", "since_close"]
    features += [
        f"{key}_{period}"
        for period in (3, 5, 10, 20)
        for key in ("trend", "dispersion", "relative_volume", "channel")
    ]
    meta = (
        "day train_end product symbol market source unit tick sector "
        "order_price prev_range session_risk_10 adv"
    ).split()
    x = pd.read_csv(
        path,
        usecols=meta + features + REGIME,
        float_precision="round_trip",
        parse_dates=["day", "train_end"],
    )
    start, end = pd.Timestamp(start or x.day.min()), pd.Timestamp(end or x.day.max())
    if start < x.day.min() or end > x.day.max() or start > end:
        raise ValueError(f"可回放日期 {x.day.min().date()} 至 {x.day.max().date()}")
    x = x[x.day.between(start, end)].copy()
    cal = pd.DatetimeIndex(pd.read_csv(CALENDAR).day)
    days = cal[(cal >= start) & (cal <= end)]
    if (
        x.empty
        or set(x.day) != set(days)
        or x.duplicated(["day", "market", "symbol"]).any()
    ):
        raise ValueError("信号覆盖不全、重复或所选区间无交易日")
    if (
        not x.source.isin(["EDB", "QH"]).all()
        or (x[["unit", "order_price", "tick", "adv"]] <= 0).any().any()
    ):
        raise ValueError("合约参数或数据来源无效")
    for month, group in x.groupby(x.day.dt.to_period("M")):
        if not (group.train_end < cal[cal < month.start_time][-1]).all():
            raise ValueError(f"{month} 训练截止日期未留隔离日")
        for name, cols in [("core", features), ("state", features + REGIME)]:
            model = lgb.Booster(model_file=str(OUT / f"{name}{suffix}_{month}.txt"))
            if model.feature_name() != cols:
                raise ValueError(f"{month} {name} 模型特征不一致")
            x.loc[group.index, name] = model.predict(group[cols], num_threads=1)
    x["agree"] = consensus(x.core, x.state)
    x["margin"] = x.unit * x.order_price * 0.15
    x["impact_bp"] = 0.1 * x.prev_range.fillna(0.02) * 10000 / np.sqrt(x.adv)
    x["cost_bp"] = 2 + 20000 * x.tick / x.order_price + 2 * x.impact_bp
    x["vt"] = [
        s + "." + EXCHANGE[m].value for s, m in zip(x.symbol, x.market, strict=True)
    ]
    if not np.isfinite(x[["margin", "cost_bp", "core", "state"]]).all().all():
        raise ValueError("模型分数或成本无效")
    return x


@dataclass
class Universe:
    signals: pd.DataFrame
    history: dict
    dts: set
    sizes: dict
    ticks: dict


def load(start=None, end=None, root=None, no_pg=False, log=print):
    log("正在按月加载 LightGBM 模型并重新评分")
    x = predictions(start, end, no_pg)
    root = Path(root) if root else next(Path("D:/QH-QMT").glob("*/datadir"), None)
    if not root:
        raise FileNotFoundError("找不到 QH-QMT 的 datadir，请用 --root 指定")
    old = archives()[0] if x.source.eq("EDB").any() else {}
    history, dts, sizes, ticks = {}, set(), {}, {}
    log(f"读取 {x.vt.nunique()} 个真实合约的 5 分钟行情")
    for vt, group in x.groupby("vt"):
        first = group.iloc[0]
        if group.unit.nunique() != 1 or group.tick.nunique() != 1:
            raise ValueError(f"{vt} 合约规格发生变化")
        sizes[vt], ticks[vt] = float(first.unit), float(first.tick)
        for src, part in group.groupby("source"):
            raw = (
                old[first.symbol]
                if src == "EDB"
                else read_contract(
                    root / first.market / "300" / (first.symbol + ".DAT")
                )
            )
            frame = raw.between_time("10:05", "15:00")
            frame = frame.loc[frame.index.normalize().isin(part.day)]
            for row in frame.itertuples():
                dt = row.Index.to_pydatetime()
                bar = BarData(
                    symbol=first.symbol,
                    exchange=EXCHANGE[first.market],
                    gateway_name=src,
                    interval=Interval.MINUTE,
                    datetime=dt,
                    open_price=row.open,
                    high_price=row.high,
                    low_price=row.low,
                    close_price=row.close,
                    volume=row.volume,
                    open_interest=row.oi,
                )
                history[dt, vt] = bar
                dts.add(dt)
    for r in x.itertuples():
        bar = history.get((r.day.replace(hour=10, minute=5), r.vt))
        if not bar or abs(bar.close_price - r.order_price) > 1e-6:
            raise ValueError(
                f"{r.day.date()} {r.vt} 10:05 信号与行情不符，请重新生成因子"
            )
    return Universe(x, history, dts, sizes, ticks)


class DayResult(PortfolioDailyResult):
    """Include the per-contract impact estimate in native slippage."""

    def __init__(self, day, closes, impacts):
        super().__init__(day, closes)
        self.impacts = impacts

    def calculate_pnl(self, pre_closes, start_poses, sizes, rates, slippages):
        adjusted = slippages.copy()
        for vt, result in self.contract_results.items():
            if result.trades:
                volume = sum(t.volume for t in result.trades)
                vwap = sum(t.volume * t.price for t in result.trades) / volume
                adjusted[vt] += vwap * self.impacts[vt]
        super().calculate_pnl(pre_closes, start_poses, sizes, rates, adjusted)


class QHBacktester(BacktestingEngine):
    def new_bars(self, dt):
        if self.daily_results and dt.date() != self.datetime.date():
            self.settle()
        # The standard engine otherwise carries stale quotes across sessions.
        self.bars.clear()
        super().new_bars(dt)
        self.last_completed = dt

    def cross_limit_order(self):
        skipped = {}
        for key, order in list(self.active_limit_orders.items()):
            bar = self.bars.get(order.vt_symbol)
            if bar is None or not bar.volume > 0:
                skipped[key] = self.active_limit_orders.pop(key)
        try:
            super().cross_limit_order()
        finally:
            self.active_limit_orders.update(skipped)

    def update_daily_close(self, bars, dt):
        day = dt.date()
        if day not in self.daily_results:
            self.daily_results[day] = DayResult(day, {}, self.impacts[day])
        super().update_daily_close(bars, dt)

    def settle(self):
        # Preview the same native settlement for tomorrow's shared budget.
        if any(self.strategy.pos_data.values()) or self.active_limit_orders:
            raise ValueError(f"{self.datetime} 收盘仍有持仓或挂单，终止回测")
        day = self.datetime.date()
        preview = DayResult(
            day, self.daily_results[day].close_prices.copy(), self.impacts[day]
        )
        for trade in self.strategy.fills:
            preview.add_trade(trade)
        preview.calculate_pnl({}, {}, self.sizes, self.rates, self.slippages)
        self.balance += preview.net_pnl
        self.equity[day] = self.balance
        self.strategy.fills.clear()


class QHIntraday(StrategyTemplate):
    """One account, max two sectors, one lot per order, offline only."""

    def on_init(self):
        engine = self.strategy_engine
        if not isinstance(engine, QHBacktester):
            raise RuntimeError("仅用于离线组合回测")
        self.rule = engine.rule
        self.fills, self.used, self.positions = [], {}, {}
        self.max_positions = 0
        self.selections = {}

    def update_trade(self, trade):
        super().update_trade(trade)
        self.fills.append(trade)
        vt = trade.vt_symbol
        if trade.offset == Offset.OPEN:
            self.positions[vt] = trade.price
            self.used.setdefault(self.selected[vt].product, []).append(self.day_number)
            self.max_positions = max(self.max_positions, len(self.positions))
        else:
            del self.positions[vt]

    def on_bars(self, bars):
        self.cancel_all()
        e, rule = self.strategy_engine, self.rule
        day, clock = e.datetime.date(), e.datetime.time()
        if clock == time(10, 5):
            i = self.day_number = len(e.equity)
            budget = min(e.capital, e.balance)
            eligible = []
            for r in e.batches.get(day, []):
                last = self.used.get(r.product, [])
                if rule.cap and len(last) >= 2 and i - last[-2] < 10:
                    continue
                if rule.risk_cap and stop_distance(r) * r.unit > rule.risk_cap * budget:
                    continue
                eligible.append(r)
            self.selected = {
                r.vt: r for r, _ in choose_rows(eligible, rule.model, budget * 0.5)
            }
            self.selections[day] = sum(r.margin for r in self.selected.values())
            self.pending = set()
        if clock == time(10, 10 if rule.delay else 5):
            for vt, row in self.selected.items():
                if vt in bars:
                    p = bars[vt].close_price
                    if getattr(row, rule.model) > 0:
                        self.buy(vt, p * 1.03, 1)
                    else:
                        self.short(vt, p * 0.97, 1)
            return
        for vt, anchor in self.positions.items():
            if vt not in bars:
                continue
            p, side = bars[vt].close_price, self.pos_data[vt]
            if rule.exit == "trail" and (p - anchor) * side > 0:
                self.positions[vt] = anchor = p
            if clock >= time(14, 50) or (
                rule.exit != "time"
                and (anchor - p) * side >= stop_distance(self.selected[vt])
            ):
                self.pending.add(vt)
            if vt in self.pending:
                if side > 0:
                    self.sell(vt, p * 0.97, 1)
                else:
                    self.cover(vt, p * 1.03, 1)


def replay(data, capital=50000, model="baseline", mult=1, log=print):
    if capital <= 0 or mult <= 0:
        raise ValueError("本金与成本倍数必须为正")
    e = QHBacktester()
    e.rule, e.balance, e.equity = OPTIONS[model], capital, {}
    e.output = log
    e.impacts = {
        d.date(): dict(zip(g.vt, g.impact_bp * mult / 10000, strict=True))
        for d, g in data.signals.groupby("day")
    }
    e.batches = {
        d.date(): list(g.itertuples())
        for d, g in rank(data.signals, e.rule.model).groupby("day")
    }
    e.set_parameters(
        vt_symbols=list(data.sizes),
        interval=Interval.MINUTE,
        start=min(data.dts),
        end=max(data.dts),
        capital=capital,
        rates={s: 0.0001 * mult for s in data.sizes},
        slippages={s: t * mult for s, t in data.ticks.items()},
        sizes=data.sizes,
        priceticks=data.ticks,
    )
    e.history_data, e.dts = data.history, data.dts
    e.datetime = min(data.dts) - timedelta(days=1)
    e.add_strategy(QHIntraday, {})
    e.run_backtesting()
    if getattr(e, "last_completed", None) != max(data.dts) or set(
        e.daily_results
    ) != set(e.impacts):
        raise RuntimeError("组合回放提前终止，请检查日志")
    e.settle()
    df = e.calculate_result()
    if df is None:
        df = pd.DataFrame(
            0.0,
            index=pd.Index(e.equity, name="date"),
            columns="trade_count turnover commission slippage trading_pnl holding_pnl total_pnl net_pnl".split(),
        )
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = e.calculate_statistics(df, output=False)
    np.testing.assert_allclose(df.balance, list(e.equity.values()), rtol=0, atol=1e-6)
    df["margin_estimate"] = pd.Series(e.strategy.selections)
    df["nav"] = df.balance / capital
    # Include the initial deposit when measuring drawdown, even for a one-day loss.
    df["highlevel"] = df.highlevel.clip(lower=capital)
    df["drawdown"] = df.balance - df.highlevel
    df["ddpercent"] = 100 * df.drawdown / df.highlevel
    low = df.drawdown.idxmin()
    high = df.highlevel.loc[low]
    peak = df.loc[:low].balance
    since = peak.idxmax() if peak.max() >= high else df.index[0]
    stats["max_drawdown_duration"] = (low - since).days
    stats["return_drawdown_ratio"] = (
        -df.net_pnl.sum() / df.drawdown.min() if df.drawdown.min() else 0
    )
    stats.update(
        max_ddpercent=df.ddpercent.min(),
        max_drawdown=df.drawdown.min(),
        max_positions=e.strategy.max_positions,
        contracts=len(data.sizes),
        bars=len(data.history),
        model=model,
        cost_multiple=mult,
    )
    return e, df, stats
