# coding: utf-8
# ruff: noqa: UP009
"""CTA strategy; normal vn.py BarData has minute START timestamps."""
from datetime import datetime, timedelta as _minute_delta

from vnpy.trader.constant import Direction, Offset
from vnpy.trader.utility import BarGenerator
from vnpy_ctastrategy.base import EngineType
from vnpy_ctastrategy.template import CtaTemplate

# FUTURES_CORE-BEGIN
from shared_core import IntradayCore
# FUTURES_CORE-END


class IntradayChannelStrategy(CtaTemplate):
    author = "Codex"
    capital = 50_000
    contract_size = 10
    price_tick = 1
    margin_rate = 0.20
    open_fee = 12.0
    close_today_fee = 12.0
    stop_ticks = 10
    account_vt_id = ""
    broker_parameters_confirmed = False
    bar_timestamp = "start"
    strategy_cash = 50_000.0
    entry_price = 0.0
    saved_day = ""
    saved_day_equity = 50_000.0
    daily_halted = False
    parameters = ["capital", "contract_size", "price_tick", "margin_rate", "open_fee", "close_today_fee",
                  "stop_ticks", "account_vt_id", "broker_parameters_confirmed", "bar_timestamp"]
    variables = ["strategy_cash", "entry_price", "saved_day", "saved_day_equity", "daily_halted"]

    def __init__(self, cta_engine, strategy_name, vt_symbol, setting):
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)
        self.bg = BarGenerator(self.on_bar)
        self.active_ids = set()
        self.core = None
        self.last_decision = None

    def on_init(self):
        if not 0 < self.capital <= 50_000:
            raise ValueError("Strategy budget must be in (0, 50000]")
        if self.bar_timestamp not in {"start", "end"}:
            raise ValueError("Explicit bar_timestamp start/end required")
        if self.get_engine_type() != EngineType.BACKTESTING:
            if not self.broker_parameters_confirmed or not self.account_vt_id:
                raise ValueError("Configure verified broker parameters and account_vt_id before starting live")
            if self.pos:
                raise ValueError("Restart while holding a position requires manual position reconciliation")
        self.core = IntradayCore(self.contract_size, self.price_tick, self.margin_rate,
                                 self.open_fee + self.close_today_fee, self.capital, self.stop_ticks)
        self.strategy_cash = min(self.strategy_cash, float(self.capital))
        if self.saved_day:
            self.core.day = datetime.strptime(self.saved_day, "%Y-%m-%d").date()
            self.core.day_equity = self.saved_day_equity
            self.core.halted = self.daily_halted
        self.write_log("Intraday channel initialized; parameters fixed before evaluation")

    def on_tick(self, tick):
        self.bg.update_tick(tick)

    def on_bar(self, bar):
        dt = bar.datetime.replace(tzinfo=None)
        if self.bar_timestamp == "start":
            dt += _minute_delta(minutes=1)
        equity = self.strategy_cash + self.pos * (bar.close_price - self.entry_price) * self.contract_size
        available = equity
        if self.get_engine_type() != EngineType.BACKTESTING:
            account = self.cta_engine.main_engine.get_account(self.account_vt_id)
            if account is None:
                self.write_log("Account unavailable: cancel pending orders and stop new orders")
                self.cancel_all()
                return
            available = account.available
            equity = min(equity, account.balance)
        target = self.core.update(dt, bar.high_price, bar.low_price, bar.close_price, bar.volume,
                                  int(self.pos), self.entry_price, equity, available)
        self.last_decision = (dt, target, self.core.last_reason)
        self.saved_day = dt.strftime("%Y-%m-%d")
        self.saved_day_equity, self.daily_halted = self.core.day_equity, self.core.halted
        if self.active_ids:
            self.cancel_all()
            return
        if not self.trading:
            return
        pad = 3 * self.price_tick
        if self.pos > 0 and target != 1:
            ids = self.sell(bar.close_price - pad, abs(self.pos))
        elif self.pos < 0 and target != -1:
            ids = self.cover(bar.close_price + pad, abs(self.pos))
        elif not self.pos and target == 1:
            ids = self.buy(bar.close_price + pad, 1)
        elif not self.pos and target == -1:
            ids = self.short(bar.close_price - pad, 1)
        else:
            ids = []
        self.active_ids.update(ids)
        self.sync_data()
        self.put_event()

    def on_order(self, order):
        if not order.is_active():
            self.active_ids.discard(order.vt_orderid)

    def on_trade(self, trade):
        if trade.offset == Offset.OPEN:
            self.entry_price = trade.price
            fee = self.open_fee
        else:
            closed_sign = 1 if trade.direction == Direction.SHORT else -1
            self.strategy_cash += closed_sign * (trade.price - self.entry_price) * self.contract_size * trade.volume
            fee = self.close_today_fee
            if not self.pos:
                self.entry_price = 0
        multiplier = getattr(self.cta_engine, "cost_multiplier", 1.0)
        self.strategy_cash -= fee * trade.volume * multiplier
        if self.get_engine_type() == EngineType.BACKTESTING:
            # Native GUI engine books slippage separately; the stricter portable
            # engine already embeds it in execution prices and sets slippage=0.
            self.strategy_cash -= getattr(self.cta_engine, "slippage", 0) * self.contract_size * trade.volume
        self.sync_data()
        self.put_event()
