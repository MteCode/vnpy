"""
风控模块测试

运行：
    pytest test_risk_manager.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from risk_manager import RiskLevel, RiskManager     # noqa: E402


def make_manager(**kwargs) -> RiskManager:
    """构造一个测试用风控器"""
    params: dict = {
        "stop_loss": -0.15,
        "max_drawdown": -0.15,
        "reduce_drawdown": -0.10,
        "reduce_scale": 0.5,
        "cooldown_days": 10,
    }
    params.update(kwargs)
    return RiskManager(**params)


# ----------------------------------------------------------------------
# 个股止损
# ----------------------------------------------------------------------
def test_stop_loss_triggers_at_threshold() -> None:
    """浮亏刚好触及止损线就要触发"""
    rm = make_manager()

    assert rm.check_stop_loss(price=85.0, entry_price=100.0) is True
    assert rm.stop_loss_count == 1


def test_stop_loss_not_triggered_above_threshold() -> None:
    """浮亏未到止损线不触发"""
    rm = make_manager()

    assert rm.check_stop_loss(price=86.0, entry_price=100.0) is False
    assert rm.stop_loss_count == 0


def test_stop_loss_disabled() -> None:
    """stop_loss为0表示关闭止损"""
    rm = make_manager(stop_loss=0.0)

    assert rm.check_stop_loss(price=10.0, entry_price=100.0) is False


def test_stop_loss_ignores_missing_entry_price() -> None:
    """没有成本价时不应误触发"""
    rm = make_manager()

    assert rm.check_stop_loss(price=50.0, entry_price=0.0) is False


# ----------------------------------------------------------------------
# 组合回撤
# ----------------------------------------------------------------------
def test_normal_when_no_drawdown() -> None:
    """净值创新高时保持正常档位"""
    rm = make_manager()

    for value in [100_000, 105_000, 110_000]:
        rm.update(value)

    assert rm.level == RiskLevel.NORMAL
    assert rm.get_position_scale() == 1.0
    assert rm.can_open() is True
    assert rm.drawdown == 0


def test_reduce_level_between_thresholds() -> None:
    """回撤介于减仓线和清仓线之间时降低仓位"""
    rm = make_manager()

    rm.update(100_000)
    rm.update(88_000)           # 回撤 -12%

    assert rm.level == RiskLevel.REDUCE
    assert rm.get_position_scale() == 0.5
    assert rm.should_liquidate() is False

    # 降仓档位必须仍然允许开仓。禁止开仓会形成单向棘轮：
    # 走出回撤需要持仓，而只减不增会让策略永久卡在降仓状态。
    assert rm.can_open() is True


def test_halt_level_triggers_liquidation() -> None:
    """回撤触及最大回撤线时清仓并进入冷静期"""
    rm = make_manager()

    rm.update(100_000)
    rm.update(85_000)           # 回撤 -15%

    assert rm.level == RiskLevel.HALT
    assert rm.get_position_scale() == 0.0
    assert rm.should_liquidate() is True
    assert rm.can_open() is False
    assert rm.cooldown_left == 10
    assert rm.halt_count == 1


def test_cooldown_blocks_reopening() -> None:
    """冷静期内始终保持暂停，即使净值回升"""
    rm = make_manager(cooldown_days=5)

    rm.update(100_000)
    rm.update(85_000)

    for _ in range(4):
        rm.update(99_000)       # 净值回升也不解除
        assert rm.should_liquidate() is True

    assert rm.cooldown_left == 1


def test_peak_resets_after_cooldown() -> None:
    """
    冷静期结束后必须以当前净值重置峰值

    不重置的话回撤永远停留在触发状态，策略再也无法恢复运行，
    这是回撤控制最容易写错的地方。
    """
    rm = make_manager(cooldown_days=3)

    rm.update(100_000)
    rm.update(85_000)                       # 触发清仓，峰值仍是100_000

    for _ in range(3):
        rm.update(85_000)

    assert rm.level == RiskLevel.NORMAL, "冷静期结束后应当恢复正常"
    assert rm.peak_value == 85_000, "峰值应当重置为当前净值"
    assert rm.drawdown == 0
    assert rm.can_open() is True


def test_second_halt_after_recovery() -> None:
    """恢复后再次回撤15%应当再次触发"""
    rm = make_manager(cooldown_days=2)

    rm.update(100_000)
    rm.update(85_000)                       # 第一次触发
    rm.update(85_000)
    rm.update(85_000)                       # 冷静期结束，峰值重置为85_000

    assert rm.level == RiskLevel.NORMAL

    rm.update(72_000)                       # 相对85_000回撤 -15.3%

    assert rm.level == RiskLevel.HALT
    assert rm.halt_count == 2


def test_ignores_non_positive_value() -> None:
    """净值为零或负数时不更新状态，避免除零"""
    rm = make_manager()

    rm.update(100_000)
    rm.update(0)
    rm.update(-1)

    assert rm.peak_value == 100_000
    assert rm.drawdown == 0


def test_describe_contains_state() -> None:
    """状态描述应当包含关键信息，便于回测日志排查"""
    rm = make_manager()

    rm.update(100_000)
    rm.update(85_000)

    text = rm.describe()

    assert "回撤" in text
    assert "halt" in text
    assert "冷静期" in text


def test_reduce_level_is_not_a_one_way_ratchet() -> None:
    """
    降仓档位必须能自行恢复

    回测中曾出现策略进入降仓档后成交笔数从520骤降到102、
    收益从+67%变成-16%，原因就是降仓档禁止开新仓，
    仓位只减不增，再也走不出回撤。
    """
    rm = make_manager()

    rm.update(100_000)
    rm.update(88_000)                       # 进入降仓档

    assert rm.level == RiskLevel.REDUCE
    assert rm.can_open() is True, "降仓档禁止开仓会让策略永久卡死"
    assert rm.get_position_scale() > 0, "降仓档仍应保留部分仓位"

    rm.update(101_000)                      # 净值恢复

    assert rm.level == RiskLevel.NORMAL
    assert rm.get_position_scale() == 1.0


# ----------------------------------------------------------------------
# 个股止盈
# ----------------------------------------------------------------------
def test_take_profit_disabled_by_default() -> None:
    m = make_manager()
    assert m.check_take_profit(20.0, 10.0, 20.0) == ""


def test_fixed_take_profit_triggers_at_threshold() -> None:
    m = make_manager(take_profit=0.30)
    assert m.check_take_profit(12.9, 10.0, 12.9) == ""
    assert m.check_take_profit(13.0, 10.0, 13.0) == "止盈"
    assert m.take_profit_count == 1


def test_trailing_only_after_reaching_start() -> None:
    """没涨到启动线之前，从最高点回落不算移动止盈（否则就是一条更紧的止损）"""
    m = make_manager(trail_start=0.20, trail_drop=0.10)
    # 最高只涨了 15%，回落 10% 不触发
    assert m.check_take_profit(10.35, 10.0, 11.5) == ""
    # 最高涨到 30%，回落 10% 触发
    assert m.check_take_profit(11.7, 10.0, 13.0) == "移动止盈"
    # 回落不到 10% 不触发
    assert m.check_take_profit(11.8, 10.0, 13.0) == ""
    assert m.trail_count == 1


def test_trailing_uses_current_price_as_peak_when_higher() -> None:
    m = make_manager(trail_start=0.20, trail_drop=0.10)
    assert m.check_take_profit(13.0, 10.0, 12.0) == ""


def test_take_profit_ignores_missing_entry_price() -> None:
    m = make_manager(take_profit=0.10, trail_start=0.1, trail_drop=0.05)
    assert m.check_take_profit(20.0, 0, 20.0) == ""
