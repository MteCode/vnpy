"""
持仓数与单票金额的计算测试

这块逻辑错了策略会静默地一笔都不交易，必须有测试兜住。

运行：
    pytest test_position_plan.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from ashare_strategy import AShareMultiFactorStrategy     # noqa: E402


def make_strategy(**kwargs) -> AShareMultiFactorStrategy:
    """构造一个不依赖回测引擎的策略实例"""
    obj = object.__new__(AShareMultiFactorStrategy)

    obj.top_k = kwargs.get("top_k", 10)
    obj.cash_ratio = kwargs.get("cash_ratio", 0.95)
    obj.max_weight = kwargs.get("max_weight", 0.15)
    obj.min_order_value = kwargs.get("min_order_value", 10_000)
    obj.weight_warned = True        # 跳过告警，测试只关心计算结果

    return obj


def test_ten_wan_capital_must_be_tradable() -> None:
    """
    10万本金必须能真的开出仓位

    按top_k=10直接算，每笔9500元低于1万的最低委托门槛，
    买入会被全部跳过、策略一笔不成交。持仓数必须自动降到9。
    """
    s = make_strategy(top_k=10)

    count, value = s.calculate_position_plan(100_000)

    assert count == 9, f"10万本金下应开9个仓位，实际{count}"
    assert value >= s.min_order_value, f"单票金额{value:.0f}低于最低委托门槛"
    assert count * value <= 100_000 * s.cash_ratio + 1


def test_large_capital_uses_full_top_k() -> None:
    """资金充裕时用满top_k"""
    s = make_strategy(top_k=10)

    count, value = s.calculate_position_plan(1_000_000)

    assert count == 10
    assert value >= s.min_order_value


def test_max_weight_caps_position_value() -> None:
    """权重上限与最低委托不冲突时，单票金额受权重上限约束"""
    s = make_strategy(top_k=2, max_weight=0.15)

    _, value = s.calculate_position_plan(100_000)

    assert value <= 100_000 * 0.15 + 1e-6
    assert value >= s.min_order_value


def test_min_order_value_wins_over_max_weight() -> None:
    """
    小资金下权重上限与最低委托冲突时，最低委托优先

    5万本金要满足每笔1万，单票必然占20%，突破15%的上限。
    最低委托是券商硬约束，权重上限是自设偏好，前者优先，
    代价是集中度上升，这一点必须暴露而不是悄悄突破。
    """
    s = make_strategy(top_k=10, max_weight=0.15)

    count, value = s.calculate_position_plan(50_000)

    assert value >= s.min_order_value, "冲突时必须保证委托金额达标"
    assert value / 50_000 > 0.15, "此时实际权重必然突破上限"
    assert count * value <= 50_000 * s.cash_ratio + 1


def test_risk_scale_reduces_count_not_value() -> None:
    """
    风控降仓要减少持仓数，而不是缩小每笔金额

    缩小金额会跌破最低委托门槛，而且一手是100股，没有半手可买。
    """
    s = make_strategy(top_k=10)

    full_count, full_value = s.calculate_position_plan(100_000, scale=1.0)
    half_count, half_value = s.calculate_position_plan(100_000, scale=0.5)

    assert half_value == full_value, "单票金额不应随风控缩放"
    assert half_count == full_count // 2, "持仓数应当减半"
    assert half_value >= s.min_order_value


def test_halt_scale_gives_zero_positions() -> None:
    """清仓档位下目标持仓数为零"""
    s = make_strategy(top_k=10)

    count, _ = s.calculate_position_plan(100_000, scale=0.0)

    assert count == 0


def test_tiny_capital_still_opens_one_position() -> None:
    """资金极小时至少保留一个仓位，而不是除零或返回负数"""
    s = make_strategy(top_k=10)

    count, value = s.calculate_position_plan(5_000)

    assert count == 1
    assert value > 0


@pytest.mark.parametrize(("capital", "expected"), [
    (100_000, 9),
    (200_000, 10),
    (50_000, 4),
    (30_000, 2),
    (20_000, 1),
])
def test_position_count_scales_with_capital(capital: float, expected: int) -> None:
    """持仓数随资金规模变化，始终保证每笔不低于最低委托金额"""
    s = make_strategy(top_k=10)

    count, value = s.calculate_position_plan(capital)

    assert count == expected
    assert value >= s.min_order_value


def test_chinext_limit_before_reform_is_10pct() -> None:
    """
    创业板注册制改革（2020-08-24）前涨跌幅是10%

    一律按20%判断的话，改革前涨了10%已经封死的创业板股票会被当成没涨停，
    回测在买不到的价格上成交。
    """
    from datetime import datetime

    s = make_strategy()

    assert s.get_limit_pct("300750.SZSE", datetime(2020, 8, 21)) == pytest.approx(0.098)
    assert s.get_limit_pct("300750.SZSE", datetime(2020, 8, 24)) == pytest.approx(0.195)
    assert s.get_limit_pct("302132.SZSE", datetime(2026, 10, 14)) == pytest.approx(0.195)
    assert s.get_limit_pct("600000.SSE", datetime(2026, 10, 14)) == pytest.approx(0.098)
