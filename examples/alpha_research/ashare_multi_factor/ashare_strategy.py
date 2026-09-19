"""
A股多因子选股策略

在vnpy.alpha的AlphaStrategy模板之上实现，针对A股市场的交易规则做了完整适配：

* T+1交易      ：当日买入的股票不能当日卖出（回测引擎T日收盘发单、T+1日开盘成交，
                  再叠加min_days最短持有期约束）
* 涨跌停限制    ：涨停不买、跌停不卖，并按主板/创业板科创板/北交所区分涨跌幅上限
* 停牌处理      ：当日无K线推送的股票不参与交易
* 最小交易单位  ：买入数量向下取整到100股（一手）
* 流动性过滤    ：成交额低于阈值的股票不买入，避免回测中出现无法成交的冲击成本
* 单票权重上限  ：控制个股集中度
* 组合止损      ：个股浮亏超过阈值时强制卖出（可选）

调仓逻辑采用"缓冲区 + 分批淘汰"的方式（top_k / n_drop），
相比每期全部重构组合可以显著降低换手率和交易成本。
"""

from collections import defaultdict

import polars as pl

from vnpy.trader.object import BarData, TradeData
from vnpy.trader.constant import Direction
from vnpy.trader.utility import floor_to

from vnpy.alpha import AlphaStrategy


class AShareMultiFactorStrategy(AlphaStrategy):
    """A股多因子选股策略（纯多头）"""

    # ---------------- 组合构建参数 ----------------
    top_k: int = 30                     # 目标持仓股票数量
    n_drop: int = 3                     # 每个调仓日最多淘汰的股票数量
    buffer_ratio: float = 1.5           # 缓冲区倍数，排名在top_k * buffer_ratio内的持仓不主动卖出
    rebalance_days: int = 5             # 调仓周期（交易日）
    min_days: int = 5                   # 最短持有天数（含T+1约束）
    max_weight: float = 0.10            # 单只股票的最大权重
    cash_ratio: float = 0.95            # 资金使用率

    # ---------------- A股交易规则参数 ----------------
    min_volume: int = 100               # 最小交易单位（一手100股）
    min_turnover: float = 5_000_000     # 买入所需的最小日成交额（流动性过滤）

    # ---------------- 风险控制参数 ----------------
    stop_loss: float = 0.0              # 个股止损线，如-0.15表示浮亏15%卖出，0表示关闭

    # ---------------- 交易成本参数 ----------------
    open_rate: float = 0.0005           # 买入费率（佣金）
    close_rate: float = 0.0015          # 卖出费率（佣金 + 印花税）
    price_add: float = 0.02             # 委托价格相对收盘价的偏移比例

    def on_init(self) -> None:
        """策略初始化回调"""
        self.holding_days: defaultdict = defaultdict(int)   # 个股持仓天数
        self.entry_prices: dict[str, float] = {}            # 个股持仓成本
        self.pre_closes: dict[str, float] = {}              # 个股上一交易日收盘价
        self.bar_count: int = 0                             # 已回放的K线数量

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
                self.holding_days.pop(trade.vt_symbol, None)
                self.entry_prices.pop(trade.vt_symbol, None)

    def on_bars(self, bars: dict[str, BarData]) -> None:
        """K线切片回调"""
        # 更新持仓天数
        for vt_symbol, pos in self.pos_data.items():
            if pos:
                self.holding_days[vt_symbol] += 1

        # 获取当日模型信号
        signal: pl.DataFrame = self.get_signal()

        if not signal.is_empty():
            signal = signal.sort("signal", descending=True)

            # 默认将目标仓位同步为当前持仓，避免历史目标残留导致重复下单
            self.sync_targets()

            # 到达调仓周期时执行组合再平衡
            if self.bar_count % self.rebalance_days == 0:
                self.rebalance(bars, signal)

            # 每日执行风险控制（放在调仓之后，确保止损指令优先级最高）
            self.check_risk(bars)

            self.bar_count += 1

            # 执行交易
            self.execute_trading(bars, price_add=self.price_add)

        # 记录当日收盘价，用于下一交易日的涨跌停判断
        for vt_symbol, bar in bars.items():
            if bar.close_price:
                self.pre_closes[vt_symbol] = bar.close_price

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

        # 1.1 已经不在股票池（如调出指数成分股）的持仓，优先卖出
        for vt_symbol in pos_symbols:
            if vt_symbol not in signal_ranks:
                sell_symbols.add(vt_symbol)

        # 1.2 排名跌出缓冲区的持仓，每期最多淘汰n_drop只
        buffer_size: int = int(self.top_k * self.buffer_ratio)

        outside: list[str] = [
            vt_symbol for vt_symbol in pos_symbols
            if vt_symbol in signal_ranks and signal_ranks[vt_symbol] >= buffer_size
        ]
        outside.sort(key=lambda s: signal_ranks[s], reverse=True)   # 排名最差的优先淘汰

        for vt_symbol in outside[:self.n_drop]:
            sell_symbols.add(vt_symbol)

        # 1.3 过滤掉当日不可卖出的股票（停牌、跌停、未满最短持有期）
        sell_symbols = {s for s in sell_symbols if self.is_sellable(s, bars)}

        # ---------- 2. 生成买入清单 ----------
        hold_count: int = len(pos_symbols) - len(sell_symbols)
        buy_quantity: int = self.top_k - hold_count

        buy_symbols: list[str] = []

        if buy_quantity > 0:
            for vt_symbol in signal_symbols:
                if len(buy_symbols) >= buy_quantity:
                    break

                if self.get_pos(vt_symbol):         # 跳过已经持有的股票
                    continue

                if not self.is_buyable(vt_symbol, bars):
                    continue

                buy_symbols.append(vt_symbol)

        # ---------- 3. 计算目标市值 ----------
        portfolio_value: float = self.get_portfolio_value()

        target_value: float = portfolio_value * self.cash_ratio / max(self.top_k, 1)
        target_value = min(target_value, portfolio_value * self.max_weight)

        # ---------- 4. 执行卖出 ----------
        available: float = self.get_cash_available()

        for vt_symbol in sell_symbols:
            bar: BarData = bars[vt_symbol]

            volume: float = self.get_pos(vt_symbol)
            self.set_target(vt_symbol, 0)

            # 估算卖出后可用的现金（回测引擎在下一个交易日开盘才实际成交）
            turnover: float = bar.close_price * volume
            available += turnover * (1 - self.close_rate)

        # ---------- 5. 执行买入 ----------
        for vt_symbol in buy_symbols:
            price: float = bars[vt_symbol].close_price

            # 按剩余可用资金约束单笔买入金额
            budget: float = min(target_value, available)

            volume = floor_to(budget / price, self.min_volume)
            if volume < self.min_volume:
                continue

            self.set_target(vt_symbol, volume)

            cost: float = price * volume * (1 + self.open_rate)
            available -= cost

        # ---------- 6. 控制单票权重上限 ----------
        self.reduce_overweight(bars, portfolio_value)

    def reduce_overweight(self, bars: dict[str, BarData], portfolio_value: float) -> None:
        """削减超过权重上限的持仓"""
        max_value: float = portfolio_value * self.max_weight

        for vt_symbol in self.get_pos_symbols():
            target: float = self.get_target(vt_symbol)
            if not target:              # 已经在卖出清单中
                continue

            bar: BarData | None = bars.get(vt_symbol)
            if not bar or not bar.close_price:
                continue

            if not self.is_sellable(vt_symbol, bars):
                continue

            if target * bar.close_price <= max_value:
                continue

            new_target: float = floor_to(max_value / bar.close_price, self.min_volume)
            self.set_target(vt_symbol, new_target)

    # ------------------------------------------------------------------
    # 风险控制
    # ------------------------------------------------------------------
    def check_risk(self, bars: dict[str, BarData]) -> None:
        """每日风险检查：个股止损"""
        if not self.stop_loss:
            return

        for vt_symbol in self.get_pos_symbols():
            bar: BarData | None = bars.get(vt_symbol)
            if not bar or not bar.close_price:
                continue

            entry_price: float = self.entry_prices.get(vt_symbol, 0)
            if not entry_price:
                continue

            pnl_rate: float = bar.close_price / entry_price - 1
            if pnl_rate > self.stop_loss:
                continue

            # 止损同样受跌停和停牌限制，但不受最短持有期限制（T+1除外）
            if self.is_suspended(vt_symbol, bars) or self.is_limit_down(vt_symbol, bars):
                continue

            if self.holding_days[vt_symbol] < 1:        # T+1：当日买入不可卖出
                continue

            self.set_target(vt_symbol, 0)
            self.write_log(f"{vt_symbol}触发止损，浮动盈亏{pnl_rate:.2%}")

    # ------------------------------------------------------------------
    # A股交易规则检查
    # ------------------------------------------------------------------
    def get_limit_pct(self, vt_symbol: str) -> float:
        """获取股票的涨跌幅限制比例"""
        symbol: str = vt_symbol.split(".")[0]

        # 创业板（300/301）与科创板（688/689）为20%
        if symbol.startswith(("300", "301", "688", "689")):
            return 0.195

        # 北交所（43/83/87/92开头）为30%
        if symbol.startswith(("43", "83", "87", "92")):
            return 0.295

        # 主板为10%（ST股票为5%，仅凭行情数据无法识别，此处不做区分）
        return 0.098

    def is_suspended(self, vt_symbol: str, bars: dict[str, BarData]) -> bool:
        """判断是否停牌（当日没有K线推送或成交量为零）"""
        bar: BarData | None = bars.get(vt_symbol)
        if not bar:
            return True

        if not bar.close_price or not bar.volume:
            return True

        return False

    def is_limit_up(self, vt_symbol: str, bars: dict[str, BarData]) -> bool:
        """判断是否涨停（涨停无法买入）"""
        bar: BarData | None = bars.get(vt_symbol)
        if not bar:
            return False

        pre_close: float = self.pre_closes.get(vt_symbol, 0)
        if not pre_close:
            return False

        limit_pct: float = self.get_limit_pct(vt_symbol)
        return bar.close_price >= pre_close * (1 + limit_pct)

    def is_limit_down(self, vt_symbol: str, bars: dict[str, BarData]) -> bool:
        """判断是否跌停（跌停无法卖出）"""
        bar: BarData | None = bars.get(vt_symbol)
        if not bar:
            return False

        pre_close: float = self.pre_closes.get(vt_symbol, 0)
        if not pre_close:
            return False

        limit_pct: float = self.get_limit_pct(vt_symbol)
        return bar.close_price <= pre_close * (1 - limit_pct)

    def is_buyable(self, vt_symbol: str, bars: dict[str, BarData]) -> bool:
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

        return True

    def is_sellable(self, vt_symbol: str, bars: dict[str, BarData]) -> bool:
        """判断当日是否可以卖出"""
        if self.is_suspended(vt_symbol, bars):
            return False

        if self.is_limit_down(vt_symbol, bars):
            return False

        # T+1规则与最短持有期
        if self.holding_days[vt_symbol] < max(self.min_days, 1):
            return False

        return True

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
