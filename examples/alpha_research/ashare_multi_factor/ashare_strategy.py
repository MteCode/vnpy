"""
A股多因子选股策略（含风控）

在vnpy.alpha的AlphaStrategy模板之上实现，针对A股市场的交易规则做了完整适配：

* T+1交易      ：当日买入的股票不能当日卖出（回测引擎T日收盘发单、T+1日开盘成交，
                  再叠加min_days最短持有期约束）
* 涨跌停限制    ：涨停不买、跌停不卖，并按主板/创业板科创板/北交所区分涨跌幅上限
* 停牌处理      ：当日无K线推送的股票不参与交易
* 最小交易单位  ：买入数量向下取整到100股（一手）
* 最低佣金      ：每笔委托金额不低于min_order_value，否则5元最低佣金会把
                  实际费率推高到名义费率的数倍（详见该参数说明）
* 买得起        ：一手金额超过单票预算的高价股直接跳过，小资金尤其重要
* 流动性过滤    ：成交额低于阈值的股票不买入

风控由risk_manager.RiskManager提供，分两层：
    个股层：浮亏超过stop_loss立即卖出，不等调仓日
    组合层：回撤超过reduce_drawdown降仓，超过max_drawdown清仓并进入冷静期

调仓逻辑采用"缓冲区 + 分批淘汰"的方式（top_k / n_drop），
相比每期全部重构组合可以显著降低换手率和交易成本。
"""

from collections import defaultdict

from datetime import datetime

import numpy as np
import polars as pl

from vnpy.trader.object import BarData, OrderData, TradeData
from vnpy.trader.constant import Direction
from vnpy.trader.utility import floor_to

from vnpy.alpha import AlphaStrategy

from download_common import BOARD_LIMIT_PCT, CHINEXT_20PCT_FROM, Board, get_board

from risk_manager import RiskManager


class AShareMultiFactorStrategy(AlphaStrategy):
    """A股多因子选股策略（纯多头）"""

    # ---------------- 组合构建参数 ----------------
    top_k: int = 10                     # 目标持仓股票数量
    n_drop: int = 2                     # 每个调仓日最多淘汰的股票数量
    buffer_ratio: float = 1.5           # 缓冲区倍数，排名在top_k * buffer_ratio内的持仓不主动卖出
    rebalance_days: int = 5             # 调仓周期（交易日）
    min_days: int = 5                   # 最短持有天数（含T+1约束）
    max_weight: float = 0.15            # 单只股票的最大权重
    cash_ratio: float = 0.95            # 资金使用率

    # ---------------- A股交易规则参数 ----------------
    min_volume: int = 100               # 最小交易单位（一手100股）
    min_turnover: float = 5_000_000     # 买入所需的最小日成交额（流动性过滤）

    # 单笔委托的最小金额。券商普遍有5元最低佣金，万五费率下5元对应1万元委托，
    # 低于这个金额实际费率就会高于万五：3000元的单子收5元，等于千分之1.7，
    # 是名义费率的3.3倍。小资金必须靠减少持仓数来保证每笔足够大。
    min_order_value: float = 10_000

    # ---------------- 风控参数 ----------------
    stop_loss: float = -0.15            # 个股止损线
    max_drawdown: float = -0.15         # 组合最大回撤线，触发后清仓
    reduce_drawdown: float = -0.10      # 组合减仓线
    reduce_scale: float = 0.5           # 触发减仓线后的仓位比例
    cooldown_days: int = 10             # 清仓后暂停开仓的交易日数
    take_profit: float = 0.0            # 个股固定止盈线（0.3=涨30%卖出），0为不启用
    trail_start: float = 0.0            # 移动止盈启动涨幅，0为不启用
    trail_drop: float = 0.0             # 移动止盈：从持仓最高价回落多少卖出
    reentry_days: int = 10              # 止盈卖出后多少个交易日内不再买回
    # 止损扎堆暂停买入：最近 cluster_window 根K线内触发止损 ≥ cluster_stops 次，则 cluster_pause 根K线内
    # 不开新仓（普跌时止损成片出现，接着买往往接到下跌途中的票）。cluster_stops=0 为不启用
    cluster_stops: int = 0
    cluster_window: int = 5
    cluster_pause: int = 10
    # 市场宽度过滤：全市场个股日收益中位数近 breadth_days 日累计低于 breadth_floor 时不开新仓。0 为不启用
    breadth_days: int = 0
    breadth_floor: float = -0.05
    # 普跌时暂停止损：全市场个股日收益中位数近 hold_days 日累计低于 hold_floor 时不触发个股止损
    # （普跌后常有反弹，止损成片卖在底部）。0 为不启用；止盈照常
    hold_days: int = 0
    hold_floor: float = -0.05
    # 止损/止盈卖出后次日就用腾出的现金补仓（默认等到下一个调仓日；2024-01 实测止损后
    # 空仓两天错过反弹、再在调仓日一次满仓买回）。0 为不启用；1 = 只在止损止盈后的第二天补；
    # 2 = 每天只要持仓不足目标只数就补（与 QMT 实盘一致：实盘不记昨天卖过什么，开盘按账户持仓数补）
    refill_after_exit: int = 0
    # 1 = 止损止盈卖掉的股票，卖出当天和第二天都不买，排名往下顺延（与 QMT 实盘一致）
    skip_exited: int = 0
    # 大盘转弱时降仓：全市场个股日收益中位数累乘成等权指数，收盘低于 regime_ma 日均线时，
    # 持仓只数降到 top_k × regime_scale（排名靠后的先卖，次日开盘卖），站回均线后按排名补回。
    # 0 为不启用
    regime_ma: int = 0
    regime_scale: float = 0.5
    # 止损止盈的判断时点。1 = 用当天开盘价判断、当天开盘卖出，与实盘 09:31 用最新价检查一致
    # （开盘价 09:30 即可知，不是未来函数；需配合 AShareBacktestingEngine 的开盘回调）；
    # 0 = 用收盘价判断、次日开盘卖出（旧口径，隔夜跳空要晚一天才卖）
    exit_at_open: int = 1

    # ---------------- 交易成本参数 ----------------
    open_rate: float = 0.0005           # 买入费率（佣金）
    close_rate: float = 0.0015          # 卖出费率（佣金 + 印花税）
    price_add: float = 0.02             # 委托价格相对收盘价的偏移比例

    def on_init(self) -> None:
        """策略初始化回调"""
        self.holding_days: defaultdict = defaultdict(int)   # 个股持仓天数
        self.entry_prices: dict[str, float] = {}            # 个股持仓成本
        self.peak_prices: dict[str, float] = {}             # 个股持仓以来的最高收盘价（移动止盈用）
        self.blocked_until: dict[str, int] = {}             # 止盈卖出后禁止买回，到第几根K线为止
        self.exit_log: list[tuple[int, str]] = []           # (K线序号, 代码)：止盈卖出的决定，供核对用
        self.stop_bars: list[int] = []                      # 触发止损的K线序号（止损扎堆判断用）
        self.pause_until: int = -1                          # 暂停开仓到第几根K线
        self.refill_at: int = -1                            # 止损止盈后在第几根K线补仓
        self.opened: bool = False                           # 本根K线是否已经过开盘回调（引擎不支持时退回收盘口径）
        self.market_rets: list[float] = []                  # 全市场个股日收益中位数（市场宽度）
        self.buy_log: list[tuple[int, str]] = []            # (K线序号, 代码)：买入的决定，供核对用
        self.pre_closes: dict[str, float] = {}              # 个股上一交易日收盘价
        self.bar_count: int = 0                             # 已回放的K线数量

        # 待清仓的股票。跌停或停牌时卖不掉，必须跨日保留这个意图，
        # 否则每根K线重新同步目标仓位时止损指令就被抹掉了。
        self.exit_symbols: set[str] = set()

        # 权重上限与最低委托冲突的告警只输出一次
        self.weight_warned: bool = False

        # 待买入标志。调仓日只卖不买，次日用实际到账的现金再买，
        # 原因见 rebalance 的说明
        self.pending_buy: bool = False

        self.risk: RiskManager = RiskManager(
            stop_loss=self.stop_loss,
            max_drawdown=self.max_drawdown,
            reduce_drawdown=self.reduce_drawdown,
            reduce_scale=self.reduce_scale,
            cooldown_days=self.cooldown_days,
            take_profit=self.take_profit,
            trail_start=self.trail_start,
            trail_drop=self.trail_drop,
        )

        self.write_log("A股多因子策略初始化完成")

    def on_trade(self, trade: TradeData) -> None:
        """成交回调"""
        if trade.direction == Direction.LONG:
            # 买入时更新持仓成本（加权平均）
            old_pos: float = self.get_pos(trade.vt_symbol) - trade.volume
            old_price: float = self.entry_prices.get(trade.vt_symbol, 0)

            new_pos: float = old_pos + trade.volume
            if new_pos > 0:
                self.entry_prices[trade.vt_symbol] = (
                    old_price * old_pos + trade.price * trade.volume
                ) / new_pos

            # 当日买入，持仓天数重新计数（T+1约束的起点）
            self.holding_days[trade.vt_symbol] = 0
        else:
            # 清仓后清除相关记录
            if not self.get_pos(trade.vt_symbol):
                if self.skip_exited and trade.vt_symbol in self.exit_symbols:
                    # 实盘第二天 09:31 不买这只。回测的买单在前一天收盘发，所以挡住当天收盘这一次；
                    # 当天收盘是调仓信号时，买单要到下一根收盘才发（实盘调仓日当天就买），多挡一根
                    wait: int = 2 if self.bar_count % self.rebalance_days == 0 else 1
                    self.blocked_until[trade.vt_symbol] = max(self.blocked_until.get(trade.vt_symbol, -1), self.bar_count + wait)
                self.holding_days.pop(trade.vt_symbol, None)
                self.entry_prices.pop(trade.vt_symbol, None)
                self.peak_prices.pop(trade.vt_symbol, None)
                self.exit_symbols.discard(trade.vt_symbol)

    def on_bars(self, bars: dict[str, BarData]) -> None:
        """K线切片回调"""
        # 更新持仓天数与持仓以来最高价
        for vt_symbol, pos in self.pos_data.items():
            if pos:
                self.holding_days[vt_symbol] += 1
                bar = bars.get(vt_symbol)
                if bar and bar.close_price:
                    self.peak_prices[vt_symbol] = max(self.peak_prices.get(vt_symbol, 0), bar.close_price)

        # 市场宽度：全市场个股当日收益的中位数（用前一日收盘价）
        rets: list[float] = [bar.close_price / self.pre_closes[s] - 1 for s, bar in bars.items()
                             if bar.close_price and self.pre_closes.get(s)]
        if rets:
            self.market_rets.append(float(np.median(rets)))

        # 更新组合净值与风控档位
        self.risk.update(self.get_portfolio_value())

        signal: pl.DataFrame = self.get_signal()

        if not signal.is_empty():
            signal = signal.sort("signal", descending=True)

            # 默认将目标仓位同步为当前持仓，避免历史目标残留导致重复下单
            self.sync_targets()

            if self.risk.should_liquidate():
                # 组合回撤触发清仓，本日不做任何调仓
                self.liquidate_all()
            else:
                if self.bar_count % self.rebalance_days == 0:
                    # 调仓日只卖不买
                    self.rebalance(bars, signal)
                elif self.pending_buy:
                    # 调仓次日，卖单已撮合、现金确定，此时才买
                    self.execute_buy(bars, signal)
                elif self.refill_after_exit == 2 or (self.refill_after_exit and self.bar_count == self.refill_at):
                    self.execute_buy(bars, signal)

                # 个股止损、止盈每日检查，优先级高于调仓（开盘口径时已在 on_open 里做过）
                before: int = len(self.exit_symbols)
                if not (self.exit_at_open and self.opened):
                    self.check_stop_loss(bars)
                    self.check_take_profit(bars)
                if self.refill_after_exit and len(self.exit_symbols) > before:
                    # 卖单次日开盘成交，再下一根K线用到账现金补仓（与调仓"先卖后买"一致）
                    self.refill_at = self.bar_count + 1

                if self.regime_ma:
                    self.trim_to_scale(bars, signal)

            self.bar_count += 1

            # 未成交的清仓意图在这里统一落实到目标仓位
            self.apply_exits(bars)

            self.execute_trading(bars, price_add=self.price_add)

        self.opened = False

        # 记录当日收盘价，用于下一交易日的涨跌停判断
        for vt_symbol, bar in bars.items():
            if bar.close_price:
                self.pre_closes[vt_symbol] = bar.close_price

    # ------------------------------------------------------------------
    # 风控
    # ------------------------------------------------------------------
    def on_open(self, bars: dict[str, BarData]) -> None:
        """
        开盘回调（AShareBacktestingEngine 在当天撮合之前调用）

        与实盘一致：用当天开盘价检查止损止盈，触发的当天开盘卖出。
        这里只能用开盘价和此前的数据：此刻当天的最高、最低、收盘都还不知道。
        此时的持仓都是前几天买的，满足 T+1。开盘跌停卖不掉的由引擎撤单，
        卖出意图留在 exit_symbols 里，收盘后照常落实、次日开盘再卖。
        """
        if not self.exit_at_open:
            return

        self.opened = True
        before: set[str] = set(self.exit_symbols)
        self.check_stop_loss(bars, "open_price")
        self.check_take_profit(bars, "open_price")

        for vt_symbol in self.exit_symbols - before:
            # 前一天收盘后发的调仓卖单此刻还挂着、马上按开盘价成交：只卖剩下的
            volume: float = self.get_pos(vt_symbol) - self.pending_sell_volume(vt_symbol)
            bar: BarData | None = bars.get(vt_symbol)
            if volume > 1e-6 and bar:
                self.sell(vt_symbol, bar.open_price * (1 - self.price_add), volume)

        if self.refill_after_exit and self.exit_symbols - before:
            self.refill_at = self.bar_count        # 开盘卖出，当天收盘用到账现金补仓（on_bars 里判断）

    def pending_sell_volume(self, vt_symbol: str) -> float:
        """该股票还没成交的卖单数量"""
        total: float = 0.0
        for vt_orderid in self.active_orderids:
            order: OrderData | None = self.orders.get(vt_orderid)
            if order and order.vt_symbol == vt_symbol and order.direction == Direction.SHORT:
                total += order.volume - order.traded
        return total

    def check_stop_loss(self, bars: dict[str, BarData], field: str = "close_price") -> None:
        """个股止损检查（field：用开盘价还是收盘价判断）"""
        if (self.hold_days and len(self.market_rets) >= self.hold_days
                and sum(self.market_rets[-self.hold_days:]) < self.hold_floor):
            return

        for vt_symbol in self.get_pos_symbols():
            if vt_symbol in self.exit_symbols:
                continue

            bar: BarData | None = bars.get(vt_symbol)
            price: float = getattr(bar, field) if bar else 0.0
            if not price:
                continue

            entry_price: float = self.entry_prices.get(vt_symbol, 0)

            if not self.risk.check_stop_loss(price, entry_price):
                continue

            self.exit_symbols.add(vt_symbol)
            self.stop_bars.append(self.bar_count)
            self.write_log(
                f"触发止损 {vt_symbol} 成本{entry_price:.2f} "
                f"现价{price:.2f} 浮亏{price / entry_price - 1:.2%}"
            )

    def check_take_profit(self, bars: dict[str, BarData], field: str = "close_price") -> None:
        """个股止盈检查（固定止盈与移动止盈），卖出后 reentry_days 内不再买回"""
        for vt_symbol in self.get_pos_symbols():
            if vt_symbol in self.exit_symbols:
                continue

            bar: BarData | None = bars.get(vt_symbol)
            price: float = getattr(bar, field) if bar else 0.0
            if not price:
                continue

            entry_price: float = self.entry_prices.get(vt_symbol, 0)
            reason: str = self.risk.check_take_profit(price, entry_price,
                                                      self.peak_prices.get(vt_symbol, 0))
            if not reason:
                continue

            self.exit_symbols.add(vt_symbol)
            # 不挡住的话，信号多半仍把它排在前面，下个调仓日又买回来，止盈等于没做
            self.blocked_until[vt_symbol] = self.bar_count + self.reentry_days
            self.exit_log.append((self.bar_count, vt_symbol))
            self.write_log(
                f"触发{reason} {vt_symbol} 成本{entry_price:.2f} 最高{self.peak_prices.get(vt_symbol, 0):.2f} "
                f"现价{price:.2f} 浮盈{price / entry_price - 1:.2%}"
            )

    def liquidate_all(self) -> None:
        """组合回撤触发，清空全部持仓"""
        pos_symbols: list[str] = self.get_pos_symbols()

        if pos_symbols and not self.exit_symbols.issuperset(pos_symbols):
            self.write_log(f"组合风控触发清仓：{self.risk.describe()}")

        self.exit_symbols.update(pos_symbols)

    def apply_exits(self, bars: dict[str, BarData]) -> None:
        """把待清仓意图落实到目标仓位"""
        for vt_symbol in list(self.exit_symbols):
            if not self.get_pos(vt_symbol):
                self.exit_symbols.discard(vt_symbol)
                continue

            # T+1：当日买入不可卖出。跌停和停牌卖不掉，保留意图次日继续尝试
            if self.holding_days[vt_symbol] < 1:
                continue

            if self.is_suspended(vt_symbol, bars) or self.is_limit_down(vt_symbol, bars):
                continue

            self.set_target(vt_symbol, 0)

    # ------------------------------------------------------------------
    # 组合再平衡
    # ------------------------------------------------------------------
    def rebalance(self, bars: dict[str, BarData], signal: pl.DataFrame) -> None:
        """执行调仓"""
        pos_symbols: list[str] = self.get_pos_symbols()
        signal_symbols: list[str] = list(signal["vt_symbol"])
        signal_ranks: dict[str, int] = {s: i for i, s in enumerate(signal_symbols)}

        # ---------- 1. 生成卖出清单 ----------
        sell_symbols: set[str] = set()

        # 1.1 已经不在股票池（如调出指数成分股、退市）的持仓，优先卖出
        for vt_symbol in pos_symbols:
            if vt_symbol not in signal_ranks:
                sell_symbols.add(vt_symbol)

        # 1.2 排名跌出缓冲区的持仓，每期最多淘汰n_drop只
        buffer_size: int = int(self.get_target_count() * self.buffer_ratio)

        outside: list[str] = [
            vt_symbol for vt_symbol in pos_symbols
            if vt_symbol in signal_ranks and signal_ranks[vt_symbol] >= buffer_size
        ]
        outside.sort(key=lambda s: signal_ranks[s], reverse=True)

        for vt_symbol in outside[:self.n_drop]:
            sell_symbols.add(vt_symbol)

        # 1.3 过滤掉当日不可卖出的股票（停牌、跌停、未满最短持有期）
        sell_symbols = {s for s in sell_symbols if self.is_sellable(s, bars)}

        # ---------- 2. 执行卖出，本日不买 ----------
        #
        # 卖单和买单如果在同一天发出，会在次日开盘同时撮合，
        # 买的时候还不知道卖成没成。若卖单因跌停或停牌未成交而买单成交，
        # 现金就会透支——实测8年回测里有21天现金为负、最低-15,564元。
        # 20万规模下单票占9.5%，一只卖不掉就能穿；1000万口径单票占比小，
        # 所以早先的验证没暴露这个问题。
        #
        # 因此调仓日只卖，次日卖单撮合完、现金确定后再买。
        # 卖单没成交就少买，天然不会透支，代价是补仓慢一天。
        for vt_symbol in sell_symbols:
            self.set_target(vt_symbol, 0)

        self.pending_buy = True

        # 手上没有持仓时没有卖单要等，可以当场建仓，不必白等一天
        if not pos_symbols:
            self.execute_buy(bars, signal)

        # ---------- 3. 控制单票权重上限 ----------
        self.reduce_overweight(bars, self.get_portfolio_value())

    def execute_buy(self, bars: dict[str, BarData], signal: pl.DataFrame) -> None:
        """
        用实际到账的现金补仓

        在调仓日的次日执行，此时卖单已经撮合，可用现金是确定的。
        """
        self.pending_buy = False

        if not self.risk.can_open() or self.buy_paused():
            return

        portfolio_value: float = self.get_portfolio_value()
        scale: float = self.position_scale()

        target_count, target_value = self.calculate_position_plan(portfolio_value, scale)

        pos_symbols: list[str] = self.get_pos_symbols()
        buy_quantity: int = target_count - len(pos_symbols)

        if buy_quantity <= 0:
            return

        signal_symbols: list[str] = list(signal["vt_symbol"])

        buy_symbols: list[str] = []
        for vt_symbol in signal_symbols:
            if len(buy_symbols) >= buy_quantity:
                break

            if self.get_pos(vt_symbol):
                continue

            if self.blocked_until.get(vt_symbol, -1) > self.bar_count:
                continue

            if not self.is_buyable(vt_symbol, bars, target_value):
                continue

            buy_symbols.append(vt_symbol)

        # 只动用已经到账的现金，不预支任何未成交的卖出收入
        available: float = self.get_cash_available()

        for vt_symbol in buy_symbols:
            bar = bars[vt_symbol]

            budget: float = min(target_value, available)

            volume = self.calculate_order_volume(bar, budget)
            if not volume:
                continue

            self.set_target(vt_symbol, volume)
            self.buy_log.append((self.bar_count, vt_symbol))

            available -= self.get_notional(bar, volume) * (1 + self.open_rate)

    def buy_paused(self) -> bool:
        """止损扎堆或市场宽度过弱时暂停开新仓（持仓、止损、止盈照常）"""
        if self.cluster_stops:
            recent: int = sum(1 for b in self.stop_bars if b > self.bar_count - self.cluster_window)
            if recent >= self.cluster_stops and self.pause_until < self.bar_count:
                self.pause_until = self.bar_count + self.cluster_pause
                self.write_log(f"近{self.cluster_window}日止损{recent}次，暂停开仓{self.cluster_pause}日")
            if self.bar_count <= self.pause_until:
                return True

        if self.breadth_days and len(self.market_rets) >= self.breadth_days:
            if sum(self.market_rets[-self.breadth_days:]) < self.breadth_floor:
                return True

        return False

    def regime_factor(self) -> float:
        """大盘择时的仓位比例：等权指数今天收盘在 regime_ma 日均线之下时为 regime_scale，否则为 1"""
        if not self.regime_ma or len(self.market_rets) < self.regime_ma:
            return 1.0

        level: np.ndarray = np.cumprod(1 + np.array(self.market_rets[-self.regime_ma:]))
        return self.regime_scale if level[-1] < level.mean() else 1.0

    def position_scale(self) -> float:
        """当前的仓位比例：组合风控档位 × 大盘择时"""
        return self.risk.get_position_scale() * self.regime_factor()

    def trim_to_scale(self, bars: dict[str, BarData], signal: pl.DataFrame) -> None:
        """
        持仓只数超过当前目标时，把排名最靠后的卖到目标以内

        这是降风险的卖出，不受 n_drop 和最短持有期限制；T+1、跌停、停牌卖不掉的跳过，下一根K线再看。
        已经决定卖出的（止损止盈、调仓淘汰）不重复算。
        """
        target_count, _ = self.calculate_position_plan(self.get_portfolio_value(), self.position_scale())
        keep: list[str] = [s for s in self.get_pos_symbols() if s not in self.exit_symbols and self.get_target(s) > 0]
        extra: int = len(keep) - target_count
        if extra <= 0:
            return

        ranks: dict[str, int] = {s: i for i, s in enumerate(signal["vt_symbol"])}
        keep.sort(key=lambda s: ranks.get(s, len(ranks)), reverse=True)
        for vt_symbol in keep:
            if extra <= 0:
                break
            if self.holding_days[vt_symbol] < 1 or self.is_suspended(vt_symbol, bars) or self.is_limit_down(vt_symbol, bars):
                continue
            self.set_target(vt_symbol, 0)
            extra -= 1

    def calculate_position_plan(self, portfolio_value: float, scale: float = 1.0) -> tuple[int, float]:
        """
        计算目标持仓数与单票目标金额

        有两个容易踩的坑：

        1. top_k 不能大于"资金 / 最低委托金额"。
           10万本金按top_k=10算，每笔只有9500元，低于1万的最低委托门槛，
           买入时会被全部跳过，策略一笔都不会成交。

        2. 风控降仓时要减少持仓数，而不是缩小每笔金额。
           缩小金额同样会跌破最低委托门槛，何况一手是100股，没有半手可买。

        Returns
        -------
        tuple[int, float]
            (目标持仓数, 单票目标金额)
        """
        budget: float = portfolio_value * self.cash_ratio

        # 满仓状态下最多能开几个不被最低佣金啃的仓位
        max_positions: int = int(budget / self.min_order_value) if self.min_order_value else self.top_k
        base_count: int = max(1, min(self.top_k, max_positions))

        # 单票金额按满仓持仓数计算，不随风控缩放
        target_value: float = budget / base_count

        # 权重上限。注意小资金下这个上限可能和最低委托金额直接冲突：
        # 5万本金要满足每笔1万，单票就占20%，必然突破15%的上限。
        # 最低委托是券商的硬约束（不满足就得多付佣金），权重上限是自设的
        # 风险偏好，所以让前者优先，但把实际集中度暴露出来而不是悄悄突破。
        capped: float = portfolio_value * self.max_weight

        if capped >= self.min_order_value:
            target_value = min(target_value, capped)
        elif not self.weight_warned:
            self.weight_warned = True
            self.write_log(
                f"资金规模{portfolio_value:,.0f}下无法同时满足"
                f"单票权重上限{self.max_weight:.0%}和最低委托{self.min_order_value:,.0f}元，"
                f"按最低委托执行，单票实际权重约{target_value / portfolio_value:.0%}"
            )

        # 风控降仓体现为持仓数减少
        target_count: int = max(0, int(base_count * scale))

        return target_count, target_value

    def get_target_count(self) -> int:
        """获取当前风控档位下的目标持仓数"""
        count, _ = self.calculate_position_plan(
            self.get_portfolio_value(),
            self.position_scale()
        )
        return count

    def reduce_overweight(self, bars: dict[str, BarData], portfolio_value: float) -> None:
        """削减超过权重上限的持仓"""
        max_value: float = portfolio_value * self.max_weight

        for vt_symbol in self.get_pos_symbols():
            target: float = self.get_target(vt_symbol)
            if not target:
                continue

            bar: BarData | None = bars.get(vt_symbol)
            if not bar or not bar.close_price:
                continue

            if not self.is_sellable(vt_symbol, bars):
                continue

            if target * bar.close_price <= max_value:
                continue

            new_target: float = self.calculate_order_volume(bar, max_value)

            # 减仓后剩余持仓太小就整笔卖掉，避免留下收不回成本的碎股
            if not new_target:
                new_target = 0

            self.set_target(vt_symbol, new_target)

    # ------------------------------------------------------------------
    # 两套价格
    # ------------------------------------------------------------------
    def get_real_price(self, bar: BarData) -> float:
        """
        获取不复权的真实收盘价

        K线序列是后复权的，保证收益和因子不受除权干扰；但"一手多少钱"
        必须按真实价算——后复权价是真实价的数倍（中位2.3倍、P95达15.6倍），
        用它算整手会让可买标的从68%掉到35%。
        下载脚本把真实收盘价放在open_interest里（股票用不到该字段）。

        旧数据没有这个字段时回退为复权价，退化成修复前的行为而不是崩掉。
        """
        return bar.open_interest or bar.close_price

    def calculate_order_volume(self, bar: BarData, budget: float) -> float:
        """
        计算下单量

        整手约束作用在真实股数上：真实股数必须是100的整数倍。
        但回测引擎按后复权价撮合和计算盈亏，所以要把真实股数对应的金额
        换算回复权空间的委托量，这样成交金额和盈亏才都是对的。

            真实可买股数 = floor(预算 / 真实价 / 100) * 100
            委托金额     = 真实可买股数 * 真实价
            委托量       = 委托金额 / 后复权价

        委托量因此通常不是整数，这是坐标系换算的结果，不影响金额与盈亏。
        """
        real_price: float = self.get_real_price(bar)
        if real_price <= 0 or bar.close_price <= 0:
            return 0

        real_volume: float = floor_to(budget / real_price, self.min_volume)
        if real_volume < self.min_volume:
            return 0

        notional: float = real_volume * real_price

        if notional < self.min_order_value:
            return 0

        return notional / bar.close_price

    def get_notional(self, bar: BarData, volume: float) -> float:
        """获取某个委托量对应的金额"""
        return volume * bar.close_price

    # ------------------------------------------------------------------
    # A股交易规则检查
    # ------------------------------------------------------------------
    def get_limit_pct(self, vt_symbol: str, day: datetime | None = None) -> float:
        """
        获取股票的涨跌幅限制比例

        主板10%、创业板与科创板20%、北交所30%。
        创业板 2020-08-24 注册制改革前是10%：一律按20%判断的话，改革前涨了10%
        已经封死的创业板股票会被当成没涨停，回测在买不到的价格上成交。
        ST股票为5%，仅凭行情数据无法识别，此处不做区分（信号已剔除 ST）。
        """
        board: Board = get_board(vt_symbol)

        if board == Board.CHINEXT and day is not None and day.date() < CHINEXT_20PCT_FROM:
            return BOARD_LIMIT_PCT[Board.SZSE_MAIN]

        return BOARD_LIMIT_PCT[board]

    def is_suspended(self, vt_symbol: str, bars: dict[str, BarData]) -> bool:
        """判断是否停牌（当日没有K线推送或成交量为零）"""
        bar: BarData | None = bars.get(vt_symbol)
        if not bar:
            return True

        return not bar.close_price or not bar.volume

    def is_limit_up(self, vt_symbol: str, bars: dict[str, BarData]) -> bool:
        """判断是否涨停（涨停无法买入）"""
        bar: BarData | None = bars.get(vt_symbol)
        if not bar:
            return False

        pre_close: float = self.pre_closes.get(vt_symbol, 0)
        if not pre_close:
            return False

        return bar.close_price >= pre_close * (1 + self.get_limit_pct(vt_symbol, bar.datetime))

    def is_limit_down(self, vt_symbol: str, bars: dict[str, BarData]) -> bool:
        """判断是否跌停（跌停无法卖出）"""
        bar: BarData | None = bars.get(vt_symbol)
        if not bar:
            return False

        pre_close: float = self.pre_closes.get(vt_symbol, 0)
        if not pre_close:
            return False

        return bar.close_price <= pre_close * (1 - self.get_limit_pct(vt_symbol, bar.datetime))

    def is_buyable(self, vt_symbol: str, bars: dict[str, BarData], budget: float = 0) -> bool:
        """判断当日是否可以买入"""
        if self.is_suspended(vt_symbol, bars):
            return False

        if self.is_limit_up(vt_symbol, bars):
            return False

        bar: BarData = bars[vt_symbol]

        # 一字板行情无法成交
        if bar.high_price == bar.low_price:
            return False

        # 流动性过滤
        if bar.turnover and bar.turnover < self.min_turnover:
            return False

        # 买得起：一手的金额不能超过单票预算，按真实价算。
        # 小资金下这一条很关键，一手茅台一千多块，但后复权价算出来是二十万，
        # 用复权价判断会把大量本来买得起的股票误杀
        if budget and self.get_real_price(bar) * self.min_volume > budget:
            return False

        return True

    def is_sellable(self, vt_symbol: str, bars: dict[str, BarData]) -> bool:
        """判断当日是否可以卖出"""
        if self.is_suspended(vt_symbol, bars):
            return False

        if self.is_limit_down(vt_symbol, bars):
            return False

        # T+1规则与最短持有期
        return self.holding_days[vt_symbol] >= max(self.min_days, 1)

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------
    def get_pos_symbols(self) -> list[str]:
        """获取当前持仓的股票代码"""
        return [vt_symbol for vt_symbol, pos in self.pos_data.items() if pos > 0]

    def sync_targets(self) -> None:
        """将目标仓位同步为当前实际持仓"""
        for vt_symbol in list(self.target_data.keys()):
            self.set_target(vt_symbol, self.get_pos(vt_symbol))

        for vt_symbol in self.get_pos_symbols():
            self.set_target(vt_symbol, self.get_pos(vt_symbol))
