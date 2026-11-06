"""
A 股回测引擎：按实盘能不能成交、以什么价格成交来撮合

vnpy.alpha 自带的撮合与 A 股实盘有几处不一致，会让回测偏乐观：

    停牌日   没有行情时用前一日收盘价补一根K线，挂单按这个陈旧价格成交
    涨跌停   一律按 ±10% 算；创业板 2020-08-24 后是 ±20%，主板 ST 是 ±5%
             （2026-07-06 起 10%）；只挡"全天封死"，开盘即涨停也能按涨停价买到
    成交价   取委托价与开盘价中更有利的一个，没有滑点
    手续费   固定费率，没有最低 5 元佣金，印花税不随日期变化

这里的撮合规则（与实盘 09:31 用最新价下单对齐）：

    1. 当天没有这只股票的真实行情（停牌）→ 不成交
    2. 买单：开盘价 ≥ 涨停价 → 不成交（实盘看到涨停不买）
       卖单：开盘价 ≤ 跌停价 → 不成交（实盘跌停卖不掉，策略次日重试）
       涨跌停价用当天的除权参考价（前收盘 ÷ 当天复权因子）按板块、日期、是否 ST 计算，四舍五入到分
    3. 成交价 = 开盘价 × (1 ± 滑点)，买入加、卖出减
    4. 手续费：佣金 max(成交额 × 佣金率, 5 元) + 过户费；卖出另收印花税
       （2023-08-28 前千分之一，之后万分之五）
    5. 当天没成交的委托收盘后撤单（实盘委托不跨日）

价格口径：实验室日线是后复权价，open_interest 字段存的是当天不复权收盘价，
复权因子 = 后复权收盘 / 不复权收盘。成交额 = 后复权价 × 换算后的委托量 = 真实价 × 真实股数。
"""

from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal

import polars as pl

from vnpy.trader.constant import Direction, Offset, Status
from vnpy.trader.object import BarData, OrderData, TradeData

from vnpy.alpha import AlphaLab
from vnpy.alpha.strategy import AlphaStrategy, BacktestingEngine

from download_common import CHINEXT_20PCT_FROM, MAIN_ST_10PCT_FROM, Board, get_board

STAMP_CUT: date = date(2023, 8, 28)


def round_price(value: float) -> float:
    """交易所的价格取整：四舍五入到分（不是银行家舍入）"""
    return float(Decimal(str(round(value, 6))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def limit_pct(vt_symbol: str, day: date, is_st: bool) -> float:
    board: Board = get_board(vt_symbol)
    if board == Board.BSE:
        return 0.30
    if board == Board.STAR:
        return 0.20
    if board == Board.CHINEXT:
        return 0.20 if day >= CHINEXT_20PCT_FROM else 0.10
    if is_st and day < MAIN_ST_10PCT_FROM:
        return 0.05
    return 0.10


class AShareBacktestingEngine(BacktestingEngine):
    """按 A 股实盘规则撮合的回测引擎"""

    def __init__(
        self,
        lab: AlphaLab,
        slippage: float = 0.001,
        commission_rate: float = 0.00025,
        min_commission: float = 5.0,
        transfer_rate: float = 0.00001,
        st_periods: pl.DataFrame | None = None,
    ) -> None:
        super().__init__(lab)
        self.slippage: float = slippage
        self.commission_rate: float = commission_rate
        self.min_commission: float = min_commission
        self.transfer_rate: float = transfer_rate

        # ST 区间：{代码: [(开始, 结束)]}，用于判断主板 ST 的 5% 涨跌幅
        self.st_ranges: dict[str, list[tuple[date, date]]] = {}
        if st_periods is not None and not st_periods.is_empty():
            for sym, a, b in st_periods.select(["vt_symbol", "start", "end"]).iter_rows():
                self.st_ranges.setdefault(sym, []).append((a.date() if isinstance(a, datetime) else a,
                                                           b.date() if isinstance(b, datetime) else b))

        # 统计：因各种原因没成交的委托
        self.rejects: dict[str, int] = {"停牌": 0, "开盘涨停买不到": 0, "开盘跌停卖不掉": 0, "卖出超过持仓": 0}

    # ------------------------------------------------------------------
    def is_st(self, vt_symbol: str, day: date) -> bool:
        return any(a <= day <= b for a, b in self.st_ranges.get(vt_symbol, []))

    def limit_prices(self, vt_symbol: str, bar: BarData) -> tuple[float, float, float] | None:
        """
        当天的 (不复权开盘价, 涨停价, 跌停价)

        除权参考价 = 前一日后复权收盘 ÷ 当天复权因子：除权日交易所按参考价算涨跌停，
        直接用前一日的不复权收盘价会算错。
        """
        pre_adj: float = self.pre_closes.get(vt_symbol, 0)
        raw_close: float = bar.open_interest
        if not pre_adj or not raw_close or not bar.close_price:
            return None

        factor: float = bar.close_price / raw_close
        ref_pre: float = pre_adj / factor
        raw_open: float = bar.open_price / factor
        pct: float = limit_pct(vt_symbol, bar.datetime.date(), self.is_st(vt_symbol, bar.datetime.date()))
        return raw_open, round_price(ref_pre * (1 + pct)), round_price(ref_pre * (1 - pct))

    def fee(self, amount: float, direction: Direction, day: date) -> float:
        commission: float = max(amount * self.commission_rate, self.min_commission)
        fee: float = commission + amount * self.transfer_rate
        if direction == Direction.SHORT:
            fee += amount * (0.001 if day < STAMP_CUT else 0.0005)
        return fee

    # ------------------------------------------------------------------
    def new_bars(self, dt: datetime) -> None:
        """
        推送当天K线；撮合之前先调用策略的 on_open（若有）

        实盘 09:31 用开盘后的价格做止损止盈检查并当场下单。on_open 里发的委托
        在随后的 cross_order 中按当天开盘价撮合。on_open 只应使用开盘价：
        当天的最高、最低、收盘此刻还未发生。其余流程与父类相同。
        """
        self.datetime = dt

        bars: dict[str, BarData] = {}
        for vt_symbol in self.vt_symbols:
            last_bar: BarData | None = self.bars.get(vt_symbol)
            if last_bar and last_bar.close_price:
                self.pre_closes[vt_symbol] = last_bar.close_price

            bar: BarData | None = self.history_data.get((dt, vt_symbol))
            if bar:
                self.bars[vt_symbol] = bar
                bars[vt_symbol] = bar
            elif vt_symbol in self.bars:
                old: BarData = self.bars[vt_symbol]
                self.bars[vt_symbol] = BarData(
                    symbol=old.symbol, exchange=old.exchange, datetime=dt,
                    open_price=old.close_price, high_price=old.close_price,
                    low_price=old.close_price, close_price=old.close_price,
                    gateway_name=old.gateway_name,
                )

        on_open = getattr(self.strategy, "on_open", None)
        if on_open:
            on_open(bars)

        self.cross_order()
        self.strategy.on_bars(bars)

        self.update_daily_close(self.bars, dt)

    def cross_order(self) -> None:
        """按 A 股实盘规则撮合，未成交的委托当天撤单"""
        day: date = self.datetime.date()

        for order in list(self.active_limit_orders.values()):
            if order.status == Status.SUBMITTING:
                order.status = Status.NOTTRADED
                self.strategy.update_order(order)

            # 1. 停牌：当天没有真实行情
            bar: BarData | None = self.history_data.get((self.datetime, order.vt_symbol))
            if bar is None or not bar.open_price:
                self.rejects["停牌"] += 1
                self.cancel(order)
                continue

            # 2. 开盘即涨停买不到、开盘即跌停卖不掉
            limits = self.limit_prices(order.vt_symbol, bar)
            if limits:
                raw_open, up, down = limits
                if order.direction == Direction.LONG and raw_open >= up - 0.001:
                    self.rejects["开盘涨停买不到"] += 1
                    self.cancel(order)
                    continue
                if order.direction == Direction.SHORT and raw_open <= down + 0.001:
                    self.rejects["开盘跌停卖不掉"] += 1
                    self.cancel(order)
                    continue

            # 3. A 股不能卖空：卖出数量超过持仓，券商整笔拒单。
            #    不拦的话，同一只股票当天有两笔卖单（前一天的调仓卖单 + 开盘止损）会都成交，
            #    多出来的部分变成永远不平的空头，逐日盯市把它的涨跌算进资金曲线
            if order.direction == Direction.SHORT:
                held: float = self.strategy.pos_data.get(order.vt_symbol, 0)
                if order.volume > held + 1e-6:
                    self.rejects["卖出超过持仓"] += 1
                    self.cancel(order)
                    continue

            # 4. 开盘价加滑点成交
            if order.direction == Direction.LONG:
                price: float = bar.open_price * (1 + self.slippage)
            else:
                price = bar.open_price * (1 - self.slippage)

            order.traded = order.volume
            order.status = Status.ALLTRADED
            self.strategy.update_order(order)
            self.active_limit_orders.pop(order.vt_orderid, None)

            self.trade_count += 1
            trade: TradeData = TradeData(
                symbol=order.symbol, exchange=order.exchange, orderid=order.orderid,
                tradeid=str(self.trade_count), direction=order.direction, offset=order.offset,
                price=price, volume=order.volume, datetime=self.datetime, gateway_name=self.gateway_name,
            )

            amount: float = price * trade.volume * self.sizes.get(trade.vt_symbol, 1)
            if trade.direction == Direction.LONG:
                self.cash -= amount
            else:
                self.cash += amount
            self.cash -= self.fee(amount, trade.direction, day)

            self.strategy.update_trade(trade)
            self.trades[trade.vt_tradeid] = trade

    def send_order(
        self,
        strategy: AlphaStrategy,
        vt_symbol: str,
        direction: Direction,
        offset: Offset,
        price: float,
        volume: float,
    ) -> list[str]:
        """
        委托一发出就回报给策略（与实盘一致：柜台受理后马上推送委托状态）

        父类要到撮合时才回报。策略开盘止损时要扣掉前一天收盘后发出、还挂着的卖单
        （pending_sell_volume 查 strategy.orders），不回报就查不到，整笔持仓会再卖一遍，
        只靠撮合时"卖出超过持仓"拒单兜住（2026-11-06 发现）
        """
        vt_orderids: list[str] = super().send_order(strategy, vt_symbol, direction, offset, price, volume)
        for vt_orderid in vt_orderids:
            strategy.update_order(self.limit_orders[vt_orderid])
        return vt_orderids

    def cancel(self, order: OrderData) -> None:
        """实盘委托不跨日：当天没成交就撤掉，第二天由策略重新决定"""
        order.status = Status.CANCELLED
        self.active_limit_orders.pop(order.vt_orderid, None)
        self.strategy.update_order(order)

    def calculate_result(self) -> pl.DataFrame | None:
        """
        逐日盈亏：手续费按实盘规则重算

        父类按合约配置的固定费率（买 0.05%、卖 0.15%）算逐日手续费，与撮合时
        实际扣掉的现金不一致。先让父类算完持仓与成交盈亏，再把每天的手续费
        换成按实盘规则逐笔算出的金额，净盈亏随之重算。
        """
        df: pl.DataFrame | None = super().calculate_result()
        if df is None:
            return None

        fees: dict[date, float] = {}
        for trade in self.trades.values():
            amount: float = trade.price * trade.volume * self.sizes.get(trade.vt_symbol, 1)
            d: date = trade.datetime.date()
            fees[d] = fees.get(d, 0.0) + self.fee(amount, trade.direction, d)

        for d, result in self.daily_results.items():
            result.commission = fees.get(d, 0.0)
            result.net_pnl = result.total_pnl - result.commission

        self.daily_df = df.with_columns(
            pl.col("date").replace_strict(fees, default=0.0).alias("commission")
        ).with_columns((pl.col("total_pnl") - pl.col("commission")).alias("net_pnl"))
        return self.daily_df
