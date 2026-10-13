"""
实盘调仓的卖买时序测试

实盘和回测在这件事上行为不同，必须有测试把差异钉住：

    回测   T日同时发卖单和买单，T+1开盘一起撮合。下买单那一刻无从得知
           卖单成没成，所以买入只能推到下一个调仓周期。
    实盘   9:31挂出卖单，几秒成交，A股卖出资金当日即可用于买入。
           等卖单回报确认、现金到账后同场买入，不必白等一天。

这里测的就是实盘那条路径：卖单未处理完不许买，处理完立刻买，
卖单卡住（跌停、停牌）则超时后用已到账的现金先买。

运行：
    pytest test_live_rebalance.py -v
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from live_strategy import AShareLiveStrategy          # noqa: E402


class FakeRisk:
    """风控桩，默认允许开仓"""

    def __init__(self, can_open: bool = True) -> None:
        self._can_open = can_open

    def can_open(self) -> bool:
        return self._can_open


def make_strategy(
    *,
    pos: dict[str, int] | None = None,
    ranks: dict[str, int] | None = None,
    active: set[str] | None = None,
) -> AShareLiveStrategy:
    """构造一个不依赖策略引擎的实盘策略实例"""
    obj = object.__new__(AShareLiveStrategy)

    obj.trading = True
    obj.pending_buy = False
    obj.sell_sent_at = None
    obj.active_orderids = active if active is not None else set()

    obj.top_k = 10
    obj.buffer_ratio = 1.5
    obj.n_drop = 3
    obj.buy_wait_seconds = 120
    obj.cash_settle_seconds = 15
    obj.max_capital = 200_000

    obj.pos_data = dict(pos or {})
    obj.signal_ranks = dict(ranks or {})
    obj.risk = FakeRisk()

    obj.targets = {}
    obj.logs = []
    obj.buy_calls = []
    obj.order_rounds = 0

    # 下面这些是引擎提供的，用桩替掉
    obj.set_target = lambda s, v: obj.targets.__setitem__(s, v)
    obj.get_pos = lambda s: obj.pos_data.get(s, 0)
    obj.get_pos_symbols = lambda: [s for s, v in obj.pos_data.items() if v]
    obj.is_sellable = lambda s: True
    obj.write_log = obj.logs.append
    obj.put_event = lambda: None
    obj.get_portfolio_value = lambda: 200_000.0
    obj.rebalance_portfolio_with_prices = lambda: setattr(
        obj, "order_rounds", obj.order_rounds + 1
    )
    obj.execute_buy = lambda pv: (
        obj.buy_calls.append(pv), setattr(obj, "pending_buy", False)
    )

    return obj


def test_sells_first_then_flags_pending_buy() -> None:
    """有股票要卖时，这一轮只发卖单，买入挂起"""
    s = make_strategy(
        pos={"A.SSE": 100, "B.SSE": 100},
        ranks={"C.SSE": 0, "D.SSE": 1},      # 持仓都不在信号池里，全卖
    )

    s.rebalance(200_000)

    assert s.targets == {"A.SSE": 0, "B.SSE": 0}, f"应只发两笔卖单，实际{s.targets}"
    assert s.buy_calls == [], "卖单还没成交就不许买"
    assert s.pending_buy is True
    assert s.sell_sent_at is not None


def test_buys_immediately_when_nothing_to_sell() -> None:
    """没有卖单要等就当场买，不必空转一轮"""
    s = make_strategy(pos={}, ranks={"C.SSE": 0, "D.SSE": 1})

    s.rebalance(200_000)

    assert s.targets == {}
    assert s.buy_calls == [200_000], "无卖单时应立即买入"
    assert s.pending_buy is False


def test_pending_buy_waits_while_sell_orders_active() -> None:
    """卖单还挂着、没到超时，不买"""
    s = make_strategy(active={"order_1"})
    s.pending_buy = True
    s.sell_sent_at = datetime.now()

    s.check_pending_buy()

    assert s.buy_calls == [], "卖单未成交且未超时，不应买入"
    assert s.pending_buy is True


def test_pending_buy_waits_for_cash_to_settle() -> None:
    """
    卖单清空但账户资金还没刷新时继续等

    vnpy_qmt 每7秒才查一次账户。成交回报是即时的、可用资金是滞后的，
    这一刻读到的是卖出前的旧现金，照它买会白白少买一大截。
    """
    s = make_strategy(active=set())
    s.pending_buy = True
    s.sell_sent_at = datetime.now()

    s.check_pending_buy()

    assert s.buy_calls == [], "资金未刷新就买会用到卖出前的旧现金"
    assert s.pending_buy is True


def test_pending_buy_fires_once_cash_settled() -> None:
    """卖单成交且资金刷新后同场买入，不必等到次日"""
    s = make_strategy(active=set())
    s.pending_buy = True
    s.sell_sent_at = datetime.now() - timedelta(seconds=16)

    s.check_pending_buy()

    assert s.buy_calls == [200_000.0], "卖单处理完、资金到账应立即买入"
    assert s.pending_buy is False
    assert s.order_rounds == 1, "买入后必须发一轮委托，否则目标仓位不会变成委托"


def test_pending_buy_times_out_on_stuck_sell() -> None:
    """
    卖单卡住（跌停、停牌）时超时放行

    execute_buy 只动用 get_available_cash 返回的到账现金，
    所以这里买得少，不会透支。
    """
    s = make_strategy(active={"order_1"})
    s.pending_buy = True
    s.sell_sent_at = datetime.now() - timedelta(seconds=121)

    s.check_pending_buy()

    assert s.buy_calls == [200_000.0], "超时后应用已到账资金买入"
    assert s.pending_buy is False
    assert any("未成交" in log for log in s.logs), "超时放行必须留日志"


def test_pending_buy_is_noop_without_flag() -> None:
    """没有挂起的买入时什么都不做，每个tick都调用也不会重复下单"""
    s = make_strategy()

    s.check_pending_buy()
    s.check_pending_buy()

    assert s.buy_calls == []
    assert s.order_rounds == 0


def test_pending_buy_respects_not_trading() -> None:
    """策略未进入交易状态时不下单"""
    s = make_strategy()
    s.trading = False
    s.pending_buy = True

    s.check_pending_buy()

    assert s.buy_calls == []
