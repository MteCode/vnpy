"""Research-only vn.py CTA execution: next minute open, explicit fees and capital limits."""
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd

from vnpy.trader.constant import Direction, Exchange, Interval, Offset, Status
from vnpy.trader.object import BarData, TradeData
from vnpy_ctastrategy.backtesting import BacktestingEngine
from vnpy_ctastrategy.base import EngineType
from vnpy_ctastrategy.template import CtaTemplate


class SignalStrategy(CtaTemplate):
    """Replay causal targets computed by research.py. Not a live trading strategy."""

    def on_init(self):
        if self.get_engine_type() != EngineType.BACKTESTING:
            raise RuntimeError("This signal replay strategy requires a backtesting engine")

    def on_bar(self, bar):
        self.cancel_all()
        engine = self.cta_engine
        target = int(engine.targets.get(bar.datetime, 0))
        # No direct reversal: close first, then consider entry on a later bar.
        if self.pos and (target != self.pos or engine.must_flatten(bar.datetime)):
            if self.pos > 0:
                self.sell(bar.close_price * 0.5, self.pos)
            else:
                self.cover(bar.close_price * 1.5, -self.pos)
        elif not self.pos and target and not engine.must_flatten(bar.datetime):
            if target > 0:
                self.buy(bar.close_price * 1.5, 1)
            else:
                self.short(bar.close_price * 0.5, 1)


class FuturesEngine(BacktestingEngine):
    def __init__(self, frame, targets, spec, cost_multiplier=1.0, capital=50_000):
        super().__init__()
        self.frame = frame.set_index("datetime")
        self.targets = targets
        self.spec = spec
        self.cost_multiplier = cost_multiplier
        self.cash = float(capital)
        self.entry_price = 0.0
        self.day_start = float(capital)
        self.current_day = None
        self.last_time = None
        self.fees = defaultdict(float)
        self.rejections = defaultdict(int)
        self.execution_rows = []
        self.max_margin = 0.0
        self.day_halted = False
        self.failure = None
        self.set_parameters(
            vt_symbol=frame.iloc[0].vt_symbol, interval=Interval.MINUTE,
            start=frame.datetime.min().to_pydatetime(), end=frame.datetime.max().to_pydatetime(),
            rate=0, slippage=0, size=spec["size"], pricetick=spec["pricetick"], capital=capital,
        )
        self.output = lambda msg: None
        self.add_strategy(SignalStrategy, {})
        self.history_data = [
            BarData(
                symbol=row.vt_symbol.split(".")[0], exchange=Exchange(row.vt_symbol.split(".")[1]),
                datetime=row.datetime.to_pydatetime(), interval=Interval.MINUTE,
                open_price=row.open, high_price=row.high, low_price=row.low,
                close_price=row.close, volume=row.volume, gateway_name="RESEARCH",
            ) for row in frame.itertuples()
        ]

    def must_flatten(self, dt):
        clock = dt.strftime("%H:%M")
        for start, end in self.spec["sessions"]:
            if start <= clock <= end:
                cutoff = (datetime.strptime(end, "%H:%M") - timedelta(minutes=5)).strftime("%H:%M")
                return clock >= min(cutoff, self.spec["flatten_at"])
        return True

    def equity(self, price):
        return self.cash + self.strategy.pos * (price - self.entry_price) * self.size

    def new_bar(self, bar):
        try:
            self.process_bar(bar)
        except Exception as exc:
            self.failure = exc
            raise

    def process_bar(self, bar):
        if self.current_day != bar.datetime.date():
            if self.strategy.pos:
                raise ValueError("Position survived a day boundary: reject this run")
            self.cancel_all(self.strategy)
            self.current_day = bar.datetime.date()
            self.day_start = self.cash
            self.day_halted = False
        if self.last_time and bar.datetime - self.last_time != timedelta(minutes=1):
            self.cancel_all(self.strategy)
        if bar.symbol != self.symbol:
            if self.strategy.pos:
                raise ValueError("Cannot roll an open position")
            self.cancel_all(self.strategy)
            self.symbol, self.exchange = bar.symbol, bar.exchange
            self.vt_symbol = bar.vt_symbol
            self.strategy.vt_symbol = bar.vt_symbol
        super().new_bar(bar)
        self.last_time = bar.datetime
        row = self.frame.loc[bar.datetime]
        margin = abs(self.strategy.pos) * bar.close_price * self.size * self.spec["margin_rate"]
        self.max_margin = max(self.max_margin, margin)
        if margin > self.equity(bar.close_price):
            raise ValueError("Equity insufficient for maintenance margin")
        if row.session_last and self.strategy.pos:
            raise ValueError("Session ended with an unclosed position; no fabricated closing fill")

    def cross_stop_order(self):
        if self.active_stop_orders:
            raise ValueError("Intrabar stop execution is unsupported")

    def reject(self, order, reason):
        self.rejections[reason] += 1
        order.status = Status.REJECTED
        self.active_limit_orders.pop(order.vt_orderid, None)
        self.strategy.on_order(order)

    def cross_limit_order(self):
        bar = self.bar
        row = self.frame.loc[bar.datetime]
        for order in list(self.active_limit_orders.values()):
            sign = 1 if order.direction == Direction.LONG else -1
            opening = order.offset == Offset.OPEN
            # Fees/slippage are charged on both sides. Slipped execution prices
            # are allowed outside minute OHLC, but never outside daily limits.
            price = bar.open_price + sign * self.spec["pricetick"] * self.spec["slippage_ticks"] * self.cost_multiplier
            unknown_limits = not (pd.notna(row.upper_limit) and pd.notna(row.lower_limit))
            if bar.volume <= 0 or bar.high_price == bar.low_price and (
                unknown_limits or bar.open_price >= row.upper_limit or bar.open_price <= row.lower_limit
            ):
                self.reject(order, "no_liquidity_or_locked_limit")
                continue
            if not unknown_limits and not row.lower_limit <= price <= row.upper_limit:
                self.reject(order, "outside_price_limits")
                continue
            if (sign > 0 and price > order.price) or (sign < 0 and price < order.price):
                self.reject(order, "not_marketable_at_open")
                continue
            fee_prefix = "open" if opening else "close_today"
            fee = (self.spec[f"{fee_prefix}_fixed"] + price * self.size * self.spec[f"{fee_prefix}_rate"]) * self.cost_multiplier
            if opening:
                equity = self.equity(price)
                margin = price * self.size * self.spec["margin_rate"]
                estimated_close_fee = (
                    self.spec["close_today_fixed"] + price * self.size * self.spec["close_today_rate"]
                ) * self.cost_multiplier
                planned_stop = getattr(self.strategy, "planned_stop", self.spec["stop_ticks"])
                risk = (planned_stop * self.pricetick * self.size + fee + estimated_close_fee
                        + 2 * self.pricetick * self.size * self.spec["slippage_ticks"] * self.cost_multiplier)
                if self.strategy.pos or self.must_flatten(bar.datetime) or self.day_halted:
                    self.reject(order, "position_time_or_daily_halt")
                    continue
                if equity <= 0 or margin > equity * self.spec["max_margin_fraction"] or margin + fee > equity:
                    self.reject(order, "insufficient_margin_budget")
                    continue
                if risk > equity * self.spec["risk_fraction"]:
                    self.reject(order, "one_lot_risk_too_large")
                    continue
                if equity - self.day_start <= -self.day_start * self.spec["daily_loss_fraction"]:
                    self.day_halted = True
                    self.reject(order, "daily_loss_limit")
                    continue
                self.entry_price = price
            else:
                if not self.strategy.pos or sign == (1 if self.strategy.pos > 0 else -1):
                    self.reject(order, "invalid_close")
                    continue
                self.cash += self.strategy.pos * (price - self.entry_price) * self.size
            self.cash -= fee
            self.fees[bar.datetime.date()] += fee
            self.strategy.pos += sign
            order.traded = 1
            order.status = Status.ALLTRADED
            self.active_limit_orders.pop(order.vt_orderid, None)
            self.strategy.on_order(order)
            self.trade_count += 1
            trade = TradeData(
                symbol=self.symbol, exchange=self.exchange, orderid=order.orderid,
                tradeid=str(self.trade_count), direction=order.direction,
                offset=Offset.OPEN if opening else Offset.CLOSETODAY,
                price=price, volume=1, datetime=bar.datetime, gateway_name=self.gateway_name,
            )
            self.trades[trade.vt_tradeid] = trade
            self.strategy.on_trade(trade)
            self.execution_rows.append({"datetime": bar.datetime, "vt_symbol": bar.vt_symbol,
                                        "direction": sign, "opening": opening, "price": price, "fee": fee})

    def update_daily_close(self, price):
        super().update_daily_close(price)
        pnl = self.equity(price) - self.day_start
        if pnl <= -self.day_start * self.spec["daily_loss_fraction"]:
            self.day_halted = True
        # Risk controls are close-observed and next-open executed, not guaranteed
        # stop prices. Missing ticks/gaps may exceed the intended risk budget.
        adverse = self.strategy.pos * (price - self.entry_price)
        if self.strategy.pos and (
            self.day_halted or adverse <= -self.spec["stop_ticks"] * self.pricetick
        ):
            self.cancel_all(self.strategy)
            if self.strategy.pos > 0:
                self.strategy.sell(price * 0.5, 1)
            else:
                self.strategy.cover(price * 1.5, 1)

    def results(self):
        self.run_backtesting()
        if self.failure is not None:
            raise self.failure
        if not self.last_time or self.last_time != self.history_data[-1].datetime:
            raise ValueError("vn.py replay did not finish; inspect data and strategy")
        if self.strategy.pos:
            raise ValueError("End of data has an open position")
        daily = self.calculate_result()
        daily["commission"] = [self.fees[d] for d in daily.index]
        daily["net_pnl"] -= daily["commission"]
        if abs(self.cash - self.capital - daily.net_pnl.sum()) > 1e-6:
            raise AssertionError("Execution ledger and vn.py daily PnL disagree")
        return daily, pd.DataFrame(self.execution_rows)
