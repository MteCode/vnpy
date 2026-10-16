"""
A股股票策略风控模块

多因子选股常常带有明显的反转暴露（跌得越多、信号越强），这类策略如果没有风控，
会持续买入一路阴跌的股票，最终吃到价值陷阱甚至退市股。风控不是锦上添花，
而是这类策略能不能用的前提。

提供两层风控：

个股层
    浮亏超过 stop_loss 立即卖出，不等调仓日。

组合层
    从净值峰值回撤超过 reduce_drawdown 时降低仓位，
    超过 max_drawdown 时清仓并进入冷静期，冷静期结束后以当前净值重置峰值。

A股规则下的两个硬约束
    跌停卖不掉：止损指令可能无法成交，必须次日继续尝试，
              因此风控只负责"给出目标仓位"，成交与否交给撮合决定。
    T+1：当日买入不能当日卖出，止损最早只能在次日执行。

必须明白的局限
    日线级别的风控只能在收盘价上判断、次日开盘执行。
    真实的 -15% 可能盘中就已经穿透，次日还可能跳空低开，
    所以实际止损幅度往往大于设定值。设成 -15% 不等于最大亏损就是 15%。
"""

from enum import Enum


class RiskLevel(Enum):
    """风控档位"""

    NORMAL = "normal"       # 正常运行
    REDUCE = "reduce"       # 降低仓位
    HALT = "halt"           # 清仓并暂停开仓


class RiskManager:
    """股票组合风控器"""

    def __init__(
        self,
        stop_loss: float = -0.15,
        max_drawdown: float = -0.15,
        reduce_drawdown: float = -0.10,
        reduce_scale: float = 0.5,
        cooldown_days: int = 10,
        take_profit: float = 0.0,
        trail_start: float = 0.0,
        trail_drop: float = 0.0,
    ) -> None:
        """
        Parameters
        ----------
        stop_loss : float
            个股止损线，-0.15表示浮亏15%卖出
        max_drawdown : float
            组合最大回撤线，-0.15表示回撤15%清仓
        reduce_drawdown : float
            组合减仓线，-0.10表示回撤10%开始降低仓位
        reduce_scale : float
            触发减仓线后的仓位比例
        cooldown_days : int
            触发清仓后暂停开仓的交易日数
        take_profit : float
            固定止盈线，0.30表示较成本上涨30%卖出；0为不启用
        trail_start, trail_drop : float
            移动止盈：持仓期间最高价较成本涨幅达到 trail_start 后，
            从最高价回落 trail_drop 即卖出；任一为0则不启用
        """
        self.stop_loss: float = stop_loss
        self.max_drawdown: float = max_drawdown
        self.reduce_drawdown: float = reduce_drawdown
        self.reduce_scale: float = reduce_scale
        self.cooldown_days: int = cooldown_days
        self.take_profit: float = take_profit
        self.trail_start: float = trail_start
        self.trail_drop: float = trail_drop

        # 净值状态
        self.peak_value: float = 0
        self.current_value: float = 0
        self.drawdown: float = 0

        # 风控状态
        self.level: RiskLevel = RiskLevel.NORMAL
        self.cooldown_left: int = 0

        # 统计
        self.halt_count: int = 0
        self.stop_loss_count: int = 0
        self.take_profit_count: int = 0
        self.trail_count: int = 0

    # ------------------------------------------------------------------
    # 组合层风控
    # ------------------------------------------------------------------
    def update(self, portfolio_value: float) -> None:
        """每个交易日更新组合净值状态"""
        if portfolio_value <= 0:
            return

        self.current_value = portfolio_value

        # 冷静期倒计时
        if self.cooldown_left > 0:
            self.cooldown_left -= 1

            # 冷静期结束，以当前净值重置峰值
            # 不重置的话回撤永远处于触发状态，策略再也无法恢复运行
            if self.cooldown_left == 0:
                self.peak_value = portfolio_value
                self.level = RiskLevel.NORMAL

        self.peak_value = max(self.peak_value, portfolio_value)
        self.drawdown = portfolio_value / self.peak_value - 1

        # 冷静期内保持暂停状态，不重新判档
        if self.cooldown_left > 0:
            self.level = RiskLevel.HALT
            return

        if self.drawdown <= self.max_drawdown:
            self.level = RiskLevel.HALT
            self.cooldown_left = self.cooldown_days
            self.halt_count += 1
        elif self.drawdown <= self.reduce_drawdown:
            self.level = RiskLevel.REDUCE
        else:
            self.level = RiskLevel.NORMAL

    def get_position_scale(self) -> float:
        """获取当前应使用的仓位比例"""
        if self.level == RiskLevel.HALT:
            return 0.0

        if self.level == RiskLevel.REDUCE:
            return self.reduce_scale

        return 1.0

    def can_open(self) -> bool:
        """
        是否允许开新仓

        注意REDUCE档位必须允许开仓，只是持仓数减半。
        如果降仓档位完全禁止开新仓，就变成了单向棘轮：
        回撤要靠持仓才能走出来，而禁止开仓意味着仓位只减不增，
        策略会永久卡在降仓状态里慢慢失血。
        只有HALT（已触发最大回撤线）才真正停止开仓。
        """
        return self.level != RiskLevel.HALT

    def should_liquidate(self) -> bool:
        """是否应当清仓"""
        return self.level == RiskLevel.HALT

    # ------------------------------------------------------------------
    # 个股层风控
    # ------------------------------------------------------------------
    def check_stop_loss(self, price: float, entry_price: float) -> bool:
        """判断个股是否触发止损"""
        if not self.stop_loss or not entry_price or not price:
            return False

        if price / entry_price - 1 > self.stop_loss:
            return False

        self.stop_loss_count += 1
        return True

    def check_take_profit(self, price: float, entry_price: float, peak_price: float) -> str:
        """
        判断个股是否触发止盈，返回原因（"止盈" / "移动止盈"），不触发返回空串

        peak_price 是持仓以来的最高价（含当前价）。移动止盈只在涨幅曾经达到
        trail_start 之后才生效，否则它就是一条更紧的止损线，和 stop_loss 重复。
        """
        if not entry_price or not price:
            return ""

        if self.take_profit and price / entry_price - 1 >= self.take_profit:
            self.take_profit_count += 1
            return "止盈"

        peak: float = max(peak_price or 0, price)
        if (self.trail_start and self.trail_drop
                and peak / entry_price - 1 >= self.trail_start
                and price / peak - 1 <= -self.trail_drop):
            self.trail_count += 1
            return "移动止盈"

        return ""

    # ------------------------------------------------------------------
    # 状态描述
    # ------------------------------------------------------------------
    def describe(self) -> str:
        """输出当前风控状态"""
        text: str = (
            f"净值{self.current_value:,.0f} "
            f"峰值{self.peak_value:,.0f} "
            f"回撤{self.drawdown:.2%} "
            f"档位{self.level.value}"
        )

        if self.cooldown_left:
            text += f" 冷静期剩余{self.cooldown_left}日"

        return text
