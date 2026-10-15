"""
A 股 ETF 双均线择时（CTA 策略）

快线上穿慢线（金叉）买入，下穿（死叉）卖出空仓。只做多，满仓或空仓。

和 vnpy 自带的 DoubleMaStrategy 的区别
--------------------------------------
自带示例是期货写法，直接用在 A 股 ETF 上有三个问题：
  1. 死叉时会开空单——A 股 ETF 不能融券做空，只能卖出转空仓
  2. 每次固定买卖 1 股——这里按资金复利算仓位，100 份一手
  3. 按收盘价挂限价单——日线策略的委托要到下一根K线才撮合，
     次日高开就买不进。这里买单挂高、卖单挂低留出余量，
     回测引擎按次日开盘价成交（限价单以更优的开盘价撮合）

资金
----
CTA 模板不维护现金，这里自己按成交记账：初始 capital，买入扣、卖出加，
手续费按 rate 估算。下一次买入用当时的全部现金，即复利。
"""

import numpy as np

from vnpy_ctastrategy import (
    ArrayManager,
    BarData,
    BarGenerator,
    CtaTemplate,
    OrderData,
    StopOrder,
    TickData,
    TradeData,
)
from vnpy.trader.constant import Direction


class EtfDoubleMaStrategy(CtaTemplate):
    """A 股 ETF 双均线择时，只做多"""

    author = "vnpy_ashare"

    fast_window: int = 20
    slow_window: int = 60
    capital: float = 200_000
    rate: float = 0.00025           # 佣金率，ETF 免印花税
    cash_buffer: float = 0.99       # 买入时只用这么多现金，留出费用与价格跳动的余量
    order_slack: float = 0.05       # 委托价留的余量，保证次日开盘能成交

    fast_ma0: float = 0.0
    slow_ma0: float = 0.0
    cash: float = 0.0

    parameters = ["fast_window", "slow_window", "capital", "rate", "cash_buffer", "order_slack"]
    variables = ["fast_ma0", "slow_ma0", "cash"]

    def on_init(self) -> None:
        """初始化"""
        self.write_log("策略初始化")

        self.cash = self.capital
        self.bg: BarGenerator = BarGenerator(self.on_bar)

        # 缓存要够算慢线，再多留一点
        self.am: ArrayManager = ArrayManager(size=self.slow_window + 10)

        self.load_bar(self.slow_window + 10)

    def on_start(self) -> None:
        """启动"""
        self.write_log("策略启动")
        self.put_event()

    def on_stop(self) -> None:
        """停止"""
        self.write_log("策略停止")
        self.put_event()

    def on_tick(self, tick: TickData) -> None:
        """Tick 合成K线"""
        self.bg.update_tick(tick)

    def on_bar(self, bar: BarData) -> None:
        """K线回调：收盘算均线，金叉买死叉卖"""
        self.cancel_all()

        am: ArrayManager = self.am
        am.update_bar(bar)
        if not am.inited:
            return

        fast: np.ndarray = am.sma(self.fast_window, array=True)
        slow: np.ndarray = am.sma(self.slow_window, array=True)

        self.fast_ma0, fast_ma1 = fast[-1], fast[-2]
        self.slow_ma0, slow_ma1 = slow[-1], slow[-2]

        cross_over: bool = self.fast_ma0 > self.slow_ma0 and fast_ma1 <= slow_ma1
        cross_below: bool = self.fast_ma0 < self.slow_ma0 and fast_ma1 >= slow_ma1

        if cross_over and self.pos == 0:
            volume: int = int(self.cash * self.cash_buffer / bar.close_price / 100) * 100
            if volume > 0:
                self.buy(bar.close_price * (1 + self.order_slack), volume)

        elif cross_below and self.pos > 0:
            self.sell(bar.close_price * (1 - self.order_slack), abs(self.pos))

        self.put_event()

    def on_trade(self, trade: TradeData) -> None:
        """成交后记账"""
        amount: float = trade.price * trade.volume
        fee: float = amount * self.rate

        if trade.direction == Direction.LONG:
            self.cash -= amount + fee
        else:
            self.cash += amount - fee

        self.put_event()

    def on_order(self, order: OrderData) -> None:
        """委托回调"""
        pass

    def on_stop_order(self, stop_order: StopOrder) -> None:
        """停止单回调"""
        pass
