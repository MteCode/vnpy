"""
每天按排名换股（研究用回测策略，实盘没有用）

没有固定调仓日，每个交易日开盘：

1. 用前一天收盘后算出的排名。持仓掉出前 N 名的全部卖出，不限只数（N = 持仓数 × buffer_ratio，默认只留前 10）。
   rotate_days、n_drop 可以改成隔几天换一次、每次最多卖几只
2. 止损、止盈照常按开盘价判断，当天开盘卖出；止盈后没有禁买期
3. 卖出后按排名从第 1 名往下买，补到持仓数。今天卖掉的今天不买回（排名往下顺延），
   第二天它还在前列就可以再买
4. 卖不掉的（停牌、开盘跌停）仍算持仓，第二天再试；买不到的（停牌、开盘涨停）顺延下一名

和实盘 09:31 的流程一致：卖和买都在同一个开盘。所有决定只用前一天收盘及以前的数据和当天开盘价：
当天的信号、收盘价、成交额此刻都还不知道，净值用前一天收盘时的数字。

只能配合 AShareBacktestingEngine（开盘回调、涨跌停价、手续费）。用法：
    python compare_signals.py --signals twostage_qmt --strategy daily_topk --start 2019-01-01 --end 2026-11-05
"""

from vnpy.trader.constant import Direction
from vnpy.trader.object import BarData
from vnpy.trader.utility import floor_to

from ashare_strategy import AShareMultiFactorStrategy


class DailyTopKStrategy(AShareMultiFactorStrategy):
    """每天检查排名，只持有排名靠前的股票"""

    stop_loss: float = -0.08
    take_profit: float = 0.25
    reentry_days: int = 0               # 止盈后不禁买
    max_drawdown: float = -1.0          # 不设组合风控，与实盘一致
    reduce_drawdown: float = -1.0
    buffer_ratio: float = 1.0           # 掉出前 持仓数 × buffer_ratio 名就卖
    rotate_days: int = 1                # 每几个交易日按排名换一次股（1 = 每天）；止损止盈后的补仓每天都做
    n_drop: int = 0                     # 每次按排名最多卖几只，先卖最差的；0 = 不限

    def on_init(self) -> None:
        super().on_init()
        self.ordered: list[str] = []            # 前一天收盘后的排名，从高到低
        self.ranks: dict[str, int] = {}         # {代码: 名次（0 起）}
        self.last_bars: dict[str, BarData] = {} # 前一天的K线（成交额过滤用）
        self.last_value: float = 0.0            # 前一天收盘的净值

    def on_bars(self, bars: dict[str, BarData]) -> None:
        """收盘：只记录，不下单。委托都在第二天开盘的 on_open 里发"""
        for vt_symbol, pos in self.pos_data.items():
            if pos:
                self.holding_days[vt_symbol] += 1
                bar: BarData | None = bars.get(vt_symbol)
                if bar and bar.close_price:
                    self.peak_prices[vt_symbol] = max(self.peak_prices.get(vt_symbol, 0), bar.close_price)

        self.last_value = self.get_portfolio_value()
        self.risk.update(self.last_value)
        self.last_bars = bars

        signal = self.get_signal()
        if signal.is_empty():
            self.ordered, self.ranks = [], {}
            return

        self.ordered = signal.sort("signal", descending=True, maintain_order=True)["vt_symbol"].to_list()
        self.ranks = {vt_symbol: rank for rank, vt_symbol in enumerate(self.ordered)}
        self.bar_count += 1

    def on_open(self, bars: dict[str, BarData]) -> None:
        """开盘（撮合之前）：卖出止损止盈和掉出排名的，再按排名补满"""
        self.check_stop_loss(bars, "open_price")
        self.check_take_profit(bars, "open_price")

        count, value = self.calculate_position_plan(self.last_value) if self.last_value else (0, 0.0)
        held: list[str] = self.get_pos_symbols()
        keep_rank: int = int(count * self.buffer_ratio)

        to_sell: list[str] = [vt_symbol for vt_symbol in held if vt_symbol in self.exit_symbols]
        if self.ranks and (self.bar_count - 1) % self.rotate_days == 0:
            out: list[str] = [vt_symbol for vt_symbol in held
                              if vt_symbol not in self.exit_symbols and self.ranks.get(vt_symbol, keep_rank) >= keep_rank]
            out.sort(key=lambda vt_symbol: self.ranks.get(vt_symbol, len(self.ordered)), reverse=True)
            to_sell += out[:self.n_drop or None]

        sold, proceeds = self.send_sells(to_sell, bars)
        if self.ranks:
            self.send_buys(count - (len(held) - len(sold)), value, sold, proceeds, bars)

    def send_sells(self, to_sell: list[str], bars: dict[str, BarData]) -> tuple[set[str], float]:
        """发卖单。返回 (发出卖单的代码, 预计到账资金)；停牌、开盘跌停的不发，仍算持仓"""
        engine = self.strategy_engine
        day = engine.datetime.date()
        sold: set[str] = set()
        proceeds: float = 0.0

        for vt_symbol in to_sell:
            bar: BarData | None = bars.get(vt_symbol)
            if not bar or not bar.open_price or self.holding_days[vt_symbol] < 1:
                continue

            limits = engine.limit_prices(vt_symbol, bar)
            if limits and limits[0] <= limits[2] + 0.001:
                continue

            volume: float = self.get_pos(vt_symbol)
            self.sell(vt_symbol, bar.open_price * (1 - self.price_add), volume)
            sold.add(vt_symbol)

            amount: float = volume * bar.open_price * (1 - engine.slippage)
            proceeds += amount - engine.fee(amount, Direction.SHORT, day)

        return sold, proceeds

    def send_buys(self, need: int, value: float, sold: set[str], proceeds: float, bars: dict[str, BarData]) -> None:
        """按排名从高到低买 need 只，单只最多 value 元，资金用现金加今天的卖出所得"""
        engine = self.strategy_engine
        day = engine.datetime.date()
        available: float = self.get_cash_available() + proceeds

        for vt_symbol in self.ordered:
            if need <= 0:
                break
            if self.get_pos(vt_symbol) or vt_symbol in sold or self.blocked_until.get(vt_symbol, -1) > self.bar_count:
                continue

            last: BarData | None = self.last_bars.get(vt_symbol)
            if not last or (last.turnover and last.turnover < self.min_turnover):
                continue

            bar: BarData | None = bars.get(vt_symbol)
            limits = engine.limit_prices(vt_symbol, bar) if bar and bar.open_price else None
            if not limits or limits[0] >= limits[1] - 0.001:
                continue

            # 整手按真实开盘价算，委托量换算回后复权价（见 calculate_order_volume 的说明）
            raw_open: float = limits[0]
            real_volume: float = floor_to(min(value, available) / (raw_open * (1 + engine.slippage)), self.min_volume)
            notional: float = real_volume * raw_open
            if real_volume < self.min_volume or notional < self.min_order_value:
                continue

            self.buy(vt_symbol, bar.open_price * (1 + self.price_add), notional / bar.open_price)
            self.buy_log.append((self.bar_count, vt_symbol))

            amount: float = notional * (1 + engine.slippage)
            available -= amount + engine.fee(amount, Direction.LONG, day)
            need -= 1
