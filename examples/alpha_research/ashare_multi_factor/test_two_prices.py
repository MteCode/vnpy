"""
两套价格的测试

K线序列是后复权的（保证收益和因子不受除权干扰），真实收盘价另存在
open_interest 里（用于算一手金额和下单股数）。这块算错不会报错，
只会让可买标的凭空少一半，必须有测试兜住。

运行：
    pytest test_two_prices.py -v
"""

import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from vnpy.trader.constant import Exchange, Interval     # noqa: E402
from vnpy.trader.object import BarData                  # noqa: E402

from ashare_strategy import AShareMultiFactorStrategy    # noqa: E402


# 贵州茅台 2016-01-04：真实价约 166 元，后复权价约 20 倍
REAL_PRICE = 166.0
ADJ_FACTOR = 20.0


def make_bar(real: float, factor: float = ADJ_FACTOR, volume: float = 1e7) -> BarData:
    """构造一根K线：close是后复权价，open_interest是真实价"""
    adj = real * factor
    return BarData(
        symbol="600519", exchange=Exchange.SSE,
        datetime=datetime(2016, 1, 4), interval=Interval.DAILY,
        open_price=adj, high_price=adj * 1.01, low_price=adj * 0.99, close_price=adj,
        volume=volume, turnover=volume * real,
        open_interest=real,              # 真实价
        gateway_name="TEST",
    )


def make_strategy(**kwargs) -> AShareMultiFactorStrategy:
    """构造一个不依赖回测引擎的策略实例"""
    obj = object.__new__(AShareMultiFactorStrategy)
    obj.min_volume = kwargs.get("min_volume", 100)
    obj.min_order_value = kwargs.get("min_order_value", 10_000)
    obj.min_turnover = kwargs.get("min_turnover", 5_000_000)
    obj.pre_closes = {}
    return obj


def test_real_price_is_read_from_open_interest() -> None:
    """真实价从 open_interest 读取，而不是用复权后的收盘价"""
    s = make_strategy()
    bar = make_bar(REAL_PRICE)

    assert s.get_real_price(bar) == REAL_PRICE
    assert bar.close_price == REAL_PRICE * ADJ_FACTOR


def test_falls_back_to_close_when_real_price_missing() -> None:
    """旧数据没有真实价时回退为复权价，退化而不是崩溃"""
    s = make_strategy()
    bar = make_bar(REAL_PRICE)
    bar.open_interest = 0

    assert s.get_real_price(bar) == bar.close_price


def test_order_volume_respects_real_lot_size() -> None:
    """
    整手约束作用在真实股数上

    预算1万、真实价166元：最多买 60 股 -> 向下取整到 0 手，买不起。
    预算2万：120股 -> 1手(100股) = 16600元。
    """
    s = make_strategy()
    bar = make_bar(REAL_PRICE)

    assert s.calculate_order_volume(bar, 10_000) == 0

    volume = s.calculate_order_volume(bar, 20_000)
    assert volume > 0

    # 委托金额应当等于 100股 * 真实价
    notional = s.get_notional(bar, volume)
    assert notional == pytest.approx(100 * REAL_PRICE)


def test_notional_matches_real_shares_not_adjusted_shares() -> None:
    """
    用复权价直接算整手会严重低估可买量

    真实价10元时，1万元能买1000股（10手）。
    若误用后复权价200元，只能买50股，连一手都不到。
    """
    s = make_strategy()
    bar = make_bar(real=10.0, factor=20.0)

    volume = s.calculate_order_volume(bar, 10_000)
    notional = s.get_notional(bar, volume)

    assert notional == pytest.approx(1000 * 10.0), "应当买到1000股真实股数"

    # 若按复权价算，一手就要 200*100=20000 元，直接买不起
    assert bar.close_price * 100 > 10_000


def test_order_volume_rejects_below_min_order_value() -> None:
    """整手后金额不足最低委托门槛时不下单"""
    s = make_strategy(min_order_value=10_000)
    bar = make_bar(real=50.0, factor=20.0)

    # 预算1.2万，真实价50元 -> 200股 = 10000元，刚好达标
    assert s.calculate_order_volume(bar, 12_000) > 0

    # 预算0.9万 -> 100股 = 5000元，不足门槛
    assert s.calculate_order_volume(bar, 9_000) == 0


def test_affordability_check_uses_real_price() -> None:
    """买得起判断必须用真实价，否则大量股票被误杀"""
    s = make_strategy()
    bars = {"600519.SSE": make_bar(real=15.0, factor=20.0)}

    # 真实价15元，一手1500元，1万预算买得起
    assert s.is_buyable("600519.SSE", bars, budget=10_000) is True

    # 若用复权价300元判断，一手3万，会被误判为买不起
    assert bars["600519.SSE"].close_price * 100 > 10_000


def test_zero_price_is_handled() -> None:
    """价格异常时返回0而不是除零崩溃"""
    s = make_strategy()
    bar = make_bar(REAL_PRICE)
    bar.open_interest = 0
    bar.close_price = 0

    assert s.calculate_order_volume(bar, 10_000) == 0


def test_open_stop_loss_skips_volume_already_being_sold() -> None:
    """
    前一天收盘后发的调仓卖单还挂着、开盘时止损又触发：开盘只卖剩下的，不重复卖

    2026-11-06 发现：重复卖出在回测里留下 14 个永远不平的空头，资金曲线 2026-06 −22%、07 +59%
    """
    from collections import defaultdict

    from vnpy.trader.constant import Direction, Offset, Status
    from vnpy.trader.object import OrderData

    obj = make_strategy()
    obj.exit_at_open, obj.price_add = 1, 0.02
    obj.exit_symbols = set()
    obj.pos_data = defaultdict(float, {"600519.SSE": 600.0})
    pending = OrderData(symbol="600519", exchange=Exchange.SSE, orderid="1", direction=Direction.SHORT,
                        offset=Offset.CLOSE, price=1.0, volume=600.0, status=Status.NOTTRADED, gateway_name="T")
    obj.orders = {pending.vt_orderid: pending}
    obj.active_orderids = {pending.vt_orderid}
    obj.check_stop_loss = lambda bars, field: obj.exit_symbols.add("600519.SSE")
    obj.check_take_profit = lambda bars, field: None
    sent = []
    obj.sell = lambda vt, price, volume: sent.append((vt, volume))

    obj.on_open({"600519.SSE": make_bar(REAL_PRICE)})
    assert sent == [], "整笔都在卖了，开盘不再发卖单"

    obj.exit_symbols.clear()
    pending.volume = 400.0
    obj.on_open({"600519.SSE": make_bar(REAL_PRICE)})
    assert sent == [("600519.SSE", 200.0)]


def test_open_stop_loss_schedules_refill() -> None:
    """refill_after_exit：开盘止损后，当天收盘补仓（原来开盘口径下这个开关不生效）"""
    from collections import defaultdict

    obj = make_strategy()
    obj.exit_at_open, obj.price_add, obj.refill_after_exit, obj.bar_count, obj.refill_at = 1, 0.02, 1, 7, -1
    obj.exit_symbols, obj.orders, obj.active_orderids = set(), {}, set()
    obj.pos_data = defaultdict(float, {"600519.SSE": 600.0})
    obj.check_stop_loss = lambda bars, field: obj.exit_symbols.add("600519.SSE")
    obj.check_take_profit = lambda bars, field: None
    obj.sell = lambda vt, price, volume: None
    obj.on_open({"600519.SSE": make_bar(REAL_PRICE)})
    assert obj.refill_at == 7


@pytest.mark.parametrize("mode,refill_at,bar_count,expected", [
    (0, 7, 7, 0),       # 不启用
    (1, 7, 7, 1),       # 止损止盈的第二天补
    (1, 7, 8, 0),       # 其余日子不补
    (2, -1, 8, 1),      # 每天都查（execute_buy 持仓满时什么也不做）
])
def test_refill_after_exit_modes(mode: int, refill_at: int, bar_count: int, expected: int) -> None:
    """非调仓日收盘：refill_after_exit 决定要不要补仓"""
    from collections import defaultdict
    from types import SimpleNamespace

    import polars as pl

    calls = []
    obj = make_strategy()
    obj.refill_after_exit, obj.refill_at, obj.bar_count, obj.rebalance_days, obj.pending_buy = mode, refill_at, bar_count, 5, False
    if bar_count % 5 == 0:
        raise AssertionError("这个测试只看非调仓日")
    obj.exit_at_open, obj.opened, obj.exit_symbols, obj.price_add, obj.market_rets = 1, True, set(), 0.02, []
    obj.pos_data, obj.holding_days, obj.peak_prices = {}, defaultdict(int), {}
    obj.risk = SimpleNamespace(update=lambda value: None, should_liquidate=lambda: False)
    obj.get_portfolio_value = lambda: 200_000.0
    obj.get_signal = lambda: pl.DataFrame({"vt_symbol": ["600519.SSE"], "signal": [1.0]})
    obj.sync_targets = lambda: None
    obj.apply_exits = lambda bars: None
    obj.execute_trading = lambda bars, price_add: None
    obj.execute_buy = lambda bars, signal: calls.append(1)

    obj.on_bars({})
    assert len(calls) == expected


@pytest.mark.parametrize("bar_count,blocked_until", [(7, 8), (10, 12)], ids=["普通日", "当天收盘是调仓信号"])
def test_skip_exited_blocks_next_buy(bar_count: int, blocked_until: int) -> None:
    """skip_exited：止损止盈的卖单成交后挡住下一次买入；按排名调出的不挡"""
    from collections import defaultdict
    from types import SimpleNamespace

    from vnpy.trader.constant import Direction

    obj = make_strategy()
    obj.skip_exited, obj.bar_count, obj.rebalance_days = 1, bar_count, 5
    obj.pos_data = defaultdict(float)
    obj.holding_days, obj.entry_prices, obj.peak_prices, obj.blocked_until = defaultdict(int), {}, {}, {}
    obj.exit_symbols = {"600519.SSE"}

    obj.on_trade(SimpleNamespace(direction=Direction.SHORT, vt_symbol="600519.SSE"))
    assert obj.blocked_until == {"600519.SSE": blocked_until}

    obj.on_trade(SimpleNamespace(direction=Direction.SHORT, vt_symbol="000001.SZSE"))
    assert "000001.SZSE" not in obj.blocked_until, "按排名调出的不挡"


@pytest.mark.parametrize("rets,expected", [
    ([0.01, 0.01, 0.01], 1.0),          # 一路涨，收盘在均线上方
    ([0.01, -0.02, -0.02], 0.5),        # 跌破均线
    ([0.01, 0.01], 1.0),                # 天数不够时不降仓
], ids=["均线上方", "均线下方", "数据不够"])
def test_regime_factor(rets: list[float], expected: float) -> None:
    """大盘择时只看到今天为止的等权指数"""
    obj = make_strategy()
    obj.regime_ma, obj.regime_scale, obj.market_rets = 3, 0.5, rets
    assert obj.regime_factor() == expected


def test_regime_off_leaves_scale_alone() -> None:
    """regime_ma = 0（默认）时仓位比例只由组合风控决定"""
    from types import SimpleNamespace

    obj = make_strategy()
    obj.market_rets = [-0.05] * 100
    obj.risk = SimpleNamespace(get_position_scale=lambda: 1.0)
    assert obj.position_scale() == 1.0


def test_trim_sells_lowest_ranked_and_skips_unsellable() -> None:
    """降仓：排名最靠后的先卖；刚买的（T+1）、已决定卖出的不算，只卖到目标只数"""
    from collections import defaultdict
    from types import SimpleNamespace

    import polars as pl

    held = ["A", "B", "C", "D", "E", "F"]
    obj = make_strategy()
    obj.top_k, obj.cash_ratio, obj.max_weight, obj.weight_warned = 6, 0.95, 0.5, False
    obj.regime_ma, obj.regime_scale, obj.market_rets = 2, 0.5, [-0.01, -0.01]
    obj.risk = SimpleNamespace(get_position_scale=lambda: 1.0)
    obj.get_portfolio_value = lambda: 200_000.0
    obj.get_pos_symbols = lambda: held
    obj.exit_symbols = {"F"}                     # 已决定卖出
    obj.holding_days = defaultdict(lambda: 3, {"E": 0})    # E 今天刚买，T+1 卖不掉
    targets = {s: 100.0 for s in held}
    obj.get_target = lambda s: targets[s]
    obj.set_target = lambda s, v: targets.__setitem__(s, v)
    obj.is_suspended = lambda s, bars: False
    obj.is_limit_down = lambda s, bars: s == "D"
    signal = pl.DataFrame({"vt_symbol": held, "signal": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]})

    obj.market_rets = [0.0, -0.01]                # 今天跌破两日均线：目标 6 × 0.5 = 3 只
    obj.trim_to_scale({}, signal)
    # 留下 A~E 共 5 只（F 已决定卖出），要卖 2 只：E 不能卖、D 跌停，往上顺延卖 C、B
    assert {s for s, v in targets.items() if v == 0} == {"C", "B"}


def test_open_stop_loss_sees_order_sent_through_engine() -> None:
    """
    同上，但卖单真的经回测引擎发出：引擎要在发单时就回报给策略，开盘止损才查得到

    2026-11-06 发现：上面那个测试直接往 strategy.orders 里塞委托，掩盖了引擎要到撮合时才回报的问题，
    修了以后重复卖单照样发出，只是被撮合时的"卖出超过持仓"拒掉
    """
    from collections import defaultdict

    from ashare_backtesting import AShareBacktestingEngine

    engine = object.__new__(AShareBacktestingEngine)
    engine.limit_order_count, engine.limit_orders, engine.active_limit_orders = 0, {}, {}
    engine.priceticks, engine.gateway_name, engine.datetime = {"600519.SSE": 0.0001}, "BT", datetime(2016, 1, 4)

    obj = make_strategy()
    obj.strategy_engine = engine
    obj.orders, obj.active_orderids = {}, set()
    obj.exit_at_open, obj.price_add = 1, 0.02
    obj.exit_symbols = set()
    obj.pos_data = defaultdict(float, {"600519.SSE": 600.0})
    obj.check_stop_loss = lambda bars, field: obj.exit_symbols.add("600519.SSE")
    obj.check_take_profit = lambda bars, field: None

    obj.sell("600519.SSE", REAL_PRICE * ADJ_FACTOR, 600.0)      # 前一天收盘后的调仓卖单
    obj.on_open({"600519.SSE": make_bar(REAL_PRICE)})
    assert len(engine.active_limit_orders) == 1, "整笔都在卖了，开盘不再发卖单"
