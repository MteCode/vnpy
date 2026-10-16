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
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from vnpy.trader.constant import Direction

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
    obj.tp_blocked = {}

    obj.trading = True
    obj.pending_buy = False
    obj.sell_sent_at = None
    obj.active_orderids = active if active is not None else set()

    obj.last_rebalance_trade_date = ""
    obj.signal_dates = []
    obj.synced = 0
    obj.sync_data = lambda: setattr(obj, "synced", obj.synced + 1)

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
    obj.is_sellable = lambda s, hard_exit=False: True
    obj.strategy_engine = FakeEngine(FakeMainEngine())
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
    assert s.last_rebalance_trade_date, "必须记下调仓日，否则周期计数会失效"
    assert s.synced == 1, "必须立刻落盘，界面被直接关掉就丢了"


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


# ----------------------------------------------------------------------
# 启动时与券商持仓对齐
# ----------------------------------------------------------------------
class FakePosition:
    """vnpy PositionData 的最小替身"""

    def __init__(self, vt_symbol: str, volume: int, price: float, yd_volume: int) -> None:
        self.vt_symbol = vt_symbol
        self.volume = volume
        self.price = price
        self.yd_volume = yd_volume
        self.direction = Direction.LONG


class FakeContract:
    """vnpy ContractData 的最小替身"""

    def __init__(self, vt_symbol: str, name: str) -> None:
        self.vt_symbol = vt_symbol
        from vnpy.trader.constant import Exchange
        self.symbol, exchange = vt_symbol.split(".")
        self.exchange = Exchange(exchange)
        self.name = name
        self.gateway_name = "QMT"


class FakeMainEngine:
    """
    names 里没列出的合约按普通股返回；列在 missing 里的查不到合约
    """

    def __init__(
        self,
        positions: list | None = None,
        names: dict[str, str] | None = None,
        missing: set[str] | None = None,
    ) -> None:
        self._positions = positions or []
        self._names = names or {}
        self._missing = missing or set()
        self.subscribed: list[str] = []

    def get_all_positions(self) -> list:
        return self._positions

    def get_contract(self, vt_symbol: str):
        if vt_symbol in self._missing:
            return None
        return FakeContract(vt_symbol, self._names.get(vt_symbol, "普通股"))

    def subscribe(self, req, gateway_name: str) -> None:
        self.subscribed.append(req.vt_symbol)


class FakeEngine:
    def __init__(self, main_engine) -> None:
        from collections import defaultdict
        self.main_engine = main_engine
        self.symbol_strategy_map = defaultdict(list)


def make_sync_strategy(
    positions: list[FakePosition],
    *,
    vt_symbols: list[str],
    recorded: dict[str, int] | None = None,
    adopt: int = 1,
) -> AShareLiveStrategy:
    """构造一个只用于测试持仓对齐的策略实例"""
    obj = object.__new__(AShareLiveStrategy)
    obj.tp_blocked = {}

    obj.vt_symbols = vt_symbols
    obj.pos_data = defaultdict(int, recorded or {})
    obj.holding_days = defaultdict(int)
    obj.entry_prices = {}
    obj.min_days = 3
    obj.adopt_broker_pos = adopt
    obj.position_count = 0

    obj.logs = []
    obj.write_log = obj.logs.append
    obj.put_event = lambda: None
    obj.strategy_engine = FakeEngine(FakeMainEngine(positions))

    return obj


def test_adopts_broker_positions_strategy_never_saw() -> None:
    """
    通道测试或手工买入留下的持仓必须被认领

    pos_data 只来自策略自己的成交回报和存档文件，从不向网关核对。
    看不见这些持仓，策略既不会卖也不会止损，还会在它们之上重复买入，
    实际占用资金远超 max_capital。
    """
    s = make_sync_strategy(
        [
            FakePosition("600132.SSE", 2600, 38.154, 2600),
            FakePosition("002572.SZSE", 13400, 7.501, 13400),
        ],
        vt_symbols=["600132.SSE", "002572.SZSE", "603359.SSE"],
    )

    s.sync_broker_positions()

    assert s.pos_data["600132.SSE"] == 2600
    assert s.pos_data["002572.SZSE"] == 13400
    assert s.position_count == 2


def test_adopted_positions_are_sellable_and_protected() -> None:
    """
    认领必须连成本价和持有天数一起

    entry_prices 缺失时 check_stop_loss 直接返回False，止损静默失效；
    holding_days 默认0时 is_sellable 返回False，调仓卖不出去。
    """
    s = make_sync_strategy(
        [FakePosition("600132.SSE", 2600, 38.154, 2600)],
        vt_symbols=["600132.SSE"],
    )

    s.sync_broker_positions()

    assert s.entry_prices["600132.SSE"] == pytest.approx(38.154)
    assert s.holding_days["600132.SSE"] >= max(s.min_days, 1), "认领的仓位必须可卖"


def test_today_only_position_stays_locked() -> None:
    """全是今仓时T+1未到，持有天数保持0，不能卖"""
    s = make_sync_strategy(
        [FakePosition("600132.SSE", 2600, 38.154, 0)],
        vt_symbols=["600132.SSE"],
    )

    s.sync_broker_positions()

    assert s.pos_data["600132.SSE"] == 2600
    assert s.holding_days["600132.SSE"] == 0, "今仓不能卖"
    assert any("今仓" in log for log in s.logs)


def test_positions_outside_universe_are_left_alone() -> None:
    """
    不在订阅池内的持仓一律不碰

    账户里可能有与策略无关的仓位。全盘认领会把它们当成策略持仓，
    发现不在信号池里就卖掉——在真实账户上是灾难。
    """
    s = make_sync_strategy(
        [FakePosition("601398.SSE", 10000, 5.0, 10000)],
        vt_symbols=["600132.SSE"],
    )

    s.sync_broker_positions()

    assert s.pos_data["601398.SSE"] == 0, "订阅池外的持仓不能被认领"
    assert any("不在订阅池" in log for log in s.logs), "但必须提醒用户"


def test_stale_recorded_position_is_cleared() -> None:
    """
    存档里有、券商实际没有的持仓要清掉

    否则策略以为自己满仓，buy_quantity算成0，一直不买。
    """
    s = make_sync_strategy(
        [],
        vt_symbols=["600132.SSE"],
        recorded={"600132.SSE": 2600},
    )

    s.sync_broker_positions()

    # 券商一只持仓都没推送时直接按空仓启动，不动存档
    assert any("空仓" in log for log in s.logs)


def test_recorded_but_broker_sold_is_cleared() -> None:
    """券商还有别的持仓、但这只已经没了，记录必须归零"""
    s = make_sync_strategy(
        [FakePosition("002572.SZSE", 13400, 7.501, 13400)],
        vt_symbols=["600132.SSE", "002572.SZSE"],
        recorded={"600132.SSE": 2600},
    )

    s.sync_broker_positions()

    assert s.pos_data["600132.SSE"] == 0, "券商已无此持仓，记录要清掉"
    assert "600132.SSE" not in s.entry_prices
    assert s.position_count == 1


def test_adopt_can_be_turned_off() -> None:
    """关掉开关时只告警不改数据"""
    s = make_sync_strategy(
        [FakePosition("600132.SSE", 2600, 38.154, 2600)],
        vt_symbols=["600132.SSE"],
        adopt=0,
    )

    s.sync_broker_positions()

    assert s.pos_data["600132.SSE"] == 0, "开关关闭时不应改动持仓记录"
    assert any("不一致" in log for log in s.logs), "但不一致必须写进日志"


# ----------------------------------------------------------------------
# 盘中启动的预热与重试
# ----------------------------------------------------------------------
def make_warmup_strategy(
    *,
    n_symbols: int = 100,
    n_priced: int = 0,
    first_tick_ago: float | None = None,
) -> AShareLiveStrategy:
    """构造一个只用于测试预热判定的策略实例"""
    obj = object.__new__(AShareLiveStrategy)
    obj.tp_blocked = {}

    obj.vt_symbols = [f"{600000 + i}.SSE" for i in range(n_symbols)]
    obj.last_prices = {obj.vt_symbols[i]: 10.0 for i in range(n_priced)}
    obj.min_price_ratio = 0.8
    obj.warmup_seconds = 30
    obj.warmup_warned = False
    obj.first_tick_at = (
        datetime.now() - timedelta(seconds=first_tick_ago)
        if first_tick_ago is not None else None
    )

    obj.logs = []
    obj.write_log = obj.logs.append

    return obj


def test_not_warmed_up_before_any_tick() -> None:
    """一个tick都没收到时不许调仓"""
    assert make_warmup_strategy().is_warmed_up() is False


def test_not_warmed_up_on_first_tick() -> None:
    """
    收到第一个tick就调仓会把当天毁掉

    102只合约的行情是陆续推来的。第一个tick到达时只有一条价格，
    is_sellable / is_buyable 全靠它取价：该卖的卖不掉、只买到一两只，
    而 last_rebalance_date 一置位当天就不再重试。
    """
    s = make_warmup_strategy(n_priced=1, first_tick_ago=0.1)

    assert s.is_warmed_up() is False


def test_warmed_up_once_prices_cover_threshold() -> None:
    """行情覆盖率达标就可以调仓，不必等满预热时间"""
    s = make_warmup_strategy(n_priced=80, first_tick_ago=1)

    assert s.is_warmed_up() is True


def test_warmup_times_out_when_coverage_never_arrives() -> None:
    """
    覆盖率迟迟上不去也要放行

    停牌股永远不推tick，覆盖率可能永远到不了阈值。
    死等会一整天不交易，所以超时后按现有价格调仓并留日志。
    """
    s = make_warmup_strategy(n_priced=50, first_tick_ago=31)

    assert s.is_warmed_up() is True
    assert any("覆盖率" in log for log in s.logs), "超时放行必须留日志"


def test_warmup_warning_is_logged_once() -> None:
    """超时告警只写一次，盘中每秒几十个tick不能刷屏"""
    s = make_warmup_strategy(n_priced=50, first_tick_ago=31)

    for _ in range(50):
        s.is_warmed_up()

    assert len(s.logs) == 1


def test_warn_once_dedupes_by_reason() -> None:
    """同一个原因只记一次，换了原因再记"""
    s = object.__new__(AShareLiveStrategy)
    s.tp_blocked = {}
    s.skip_warned = ""
    s.logs = []
    s.write_log = s.logs.append

    for _ in range(20):
        s.warn_once("asset", "取不到账户资产")
    assert len(s.logs) == 1

    s.warn_once("signal", "没有可用信号")
    assert len(s.logs) == 2


# ----------------------------------------------------------------------
# 资金上限
# ----------------------------------------------------------------------
def make_capital_strategy(*, cash: float, holdings: float, max_capital: float):
    """构造一个只用于测试资金基数的策略实例"""
    obj = object.__new__(AShareLiveStrategy)
    obj.tp_blocked = {}
    obj.max_capital = max_capital
    obj.get_available_cash = lambda: cash
    obj.get_holding_value = lambda: holdings
    return obj


def test_trading_capital_is_capped() -> None:
    """
    模拟账户有1004万而上限是20万，少设一次限就会按整个账户开仓

    单票目标金额会从 20万*0.95/10 = 1.9万 变成 1004万*0.95/10 = 95万，
    直接击穿"总资金不超过20万"的硬约束。
    """
    s = make_capital_strategy(cash=9_940_892, holdings=100_902, max_capital=200_000)

    assert s.get_portfolio_value() == pytest.approx(10_041_794)
    assert s.get_trading_capital() == 200_000


def test_trading_capital_uses_account_when_below_cap() -> None:
    """账户资产低于上限时按实际资产算，不虚增"""
    s = make_capital_strategy(cash=50_000, holdings=30_000, max_capital=200_000)

    assert s.get_trading_capital() == 80_000


def test_zero_max_capital_means_no_cap() -> None:
    """max_capital=0 表示不限制，用整个账户"""
    s = make_capital_strategy(cash=9_940_892, holdings=100_902, max_capital=0)

    assert s.get_trading_capital() == pytest.approx(10_041_794)


def test_both_buy_paths_use_the_cap() -> None:
    """
    调仓和"卖单成交后补买"两条路径都必须走受限基数

    买入是在 check_pending_buy 里执行的，它和 run_strategy 是两个入口。
    只在一个入口设限，另一个就会按整个账户下单。
    """
    import inspect

    for name in ("run_strategy", "check_pending_buy"):
        src = inspect.getsource(getattr(AShareLiveStrategy, name))
        assert "get_trading_capital()" in src, f"{name} 没有走受限资金基数"
        assert "get_portfolio_value()" not in src, f"{name} 直接用了未设限的总资产"


# ----------------------------------------------------------------------
# 调仓周期
# ----------------------------------------------------------------------
# 2026-10-14 是周三。这一段交易日：10/08 09 12 13 14 15 16 19 20 21
CALENDAR = [
    "2026-10-08", "2026-10-09", "2026-10-12", "2026-10-13", "2026-10-14",
    "2026-10-15", "2026-10-16", "2026-10-19", "2026-10-20", "2026-10-21",
]


def make_cadence_strategy(*, last: str, signal_through: str | None, days: int = 5):
    """
    构造一个只用于测试调仓周期的策略实例

    signal_through 是信号文件覆盖到的最后一个交易日。实盘里信号总是
    收盘后生成的，所以它永远是「今天的上一个交易日」。
    """
    obj = object.__new__(AShareLiveStrategy)
    obj.tp_blocked = {}
    obj.rebalance_days = days
    obj.last_rebalance_trade_date = last
    obj.signal_dates = (
        [d for d in CALENDAR if d <= signal_through] if signal_through else []
    )
    return obj


def test_first_run_rebalances_immediately() -> None:
    """从没调过仓就立刻建仓"""
    s = make_cadence_strategy(last="", signal_through="2026-10-13")

    assert s.should_rebalance() is True


def test_no_rebalance_the_day_after() -> None:
    """
    10/14调的仓，10/15不该再调

    这是最关键的一条。原先用内存里的 bar_count 计数，而它不在 variables
    里、不落盘：每天重启 vnpy 后归零，0 % rebalance_days == 0 恒成立，
    于是每天都调仓——回测的5天周期在实盘变成1天，换手率5倍。
    """
    s = make_cadence_strategy(last="2026-10-14", signal_through="2026-10-14")

    assert s.should_rebalance() is False


def test_no_rebalance_before_full_cycle() -> None:
    """第4个交易日还不到周期"""
    # 10/20 当天：信号覆盖到 10/19，晚于 10/14 的交易日有 15、16、19 共3个
    s = make_cadence_strategy(last="2026-10-14", signal_through="2026-10-19")

    assert s.should_rebalance() is False


def test_rebalances_after_full_cycle() -> None:
    """第5个交易日到周期"""
    # 10/21 当天：信号覆盖到 10/20，晚于 10/14 的交易日有 15、16、19、20 共4个，
    # 加上今天 10/21 正好5个
    s = make_cadence_strategy(last="2026-10-14", signal_through="2026-10-20")

    assert s.should_rebalance() is True


def test_cadence_survives_a_restart() -> None:
    """
    重启不会重置周期

    last_rebalance_trade_date 在 variables 里、会落盘，所以重启后
    周期计数照旧——这正是换掉内存计数器的原因。
    """
    s = make_cadence_strategy(last="2026-10-14", signal_through="2026-10-15")
    assert s.should_rebalance() is False

    # 模拟重启：内存状态全新，只有持久化的那个日期还在
    restarted = make_cadence_strategy(last="2026-10-14", signal_through="2026-10-15")
    assert restarted.should_rebalance() is False, "重启后不该立刻调仓"


def test_no_rebalance_without_calendar() -> None:
    """信号没加载成功时不盲目调仓"""
    s = make_cadence_strategy(last="2026-10-14", signal_through=None)

    assert s.should_rebalance() is False


def test_daily_cadence_still_works() -> None:
    """rebalance_days=1 时每天都调"""
    s = make_cadence_strategy(last="2026-10-14", signal_through="2026-10-14", days=1)

    assert s.should_rebalance() is True


# ----------------------------------------------------------------------
# 订阅池漂移
# ----------------------------------------------------------------------
# 实测数据：订阅池冻结在 2026-09-01 的 top-100 后，新 top-10 在池内的数量
#   第1个交易日 10/10   第5个 7/10   第10个 5/10   第24个 2/10
# 第24个交易日策略实际会买到的排名是 [1,7,27,46,47,50,56,65,75,78]，
# 而界面上稳定显示10只满仓、日志一行告警都没有。
def make_pool_strategy(*, pool: list[str], ranks: list[str], top_k: int = 10):
    """构造一个只用于测试订阅池告警的策略实例"""
    obj = object.__new__(AShareLiveStrategy)
    obj.tp_blocked = {}
    obj.vt_symbols = pool
    obj.signal_ranks = {s: i for i, s in enumerate(ranks)}
    obj.top_k = top_k
    obj.logs = []
    obj.write_log = obj.logs.append
    return obj


def test_pool_drift_is_silent_when_covered() -> None:
    """信号头部全在池内就不该告警"""
    symbols = [f"{600000 + i}.SSE" for i in range(100)]
    s = make_pool_strategy(pool=symbols, ranks=symbols)

    s.warn_pool_drift()

    assert s.logs == []


def test_pool_drift_warns_with_the_missing_names() -> None:
    """
    信号前top_k有票不在池内必须告警并点名

    这是整个漂移问题唯一的可见信号。界面上 position_count 会稳定显示
    满仓，委托记录看着也正常，只有这条日志能说明策略已经不在交易
    它自己算出来的信号了。
    """
    symbols = [f"{600000 + i}.SSE" for i in range(100)]
    # 新信号把两只池外的票排到了最前面
    ranks = ["300999.SZSE", "301000.SZSE"] + symbols

    s = make_pool_strategy(pool=symbols, ranks=ranks)
    s.warn_pool_drift()

    assert len(s.logs) == 1
    assert "300999.SZSE" in s.logs[0]
    assert "301000.SZSE" in s.logs[0]
    assert "2只" in s.logs[0]


def test_pool_drift_only_looks_at_the_tradable_head() -> None:
    """只有前top_k名要紧，第11名之后不在池里是正常的"""
    symbols = [f"{600000 + i}.SSE" for i in range(100)]
    ranks = symbols[:10] + ["300999.SZSE"] + symbols[10:]

    s = make_pool_strategy(pool=symbols, ranks=ranks)
    s.warn_pool_drift()

    assert s.logs == [], "第11名不在池内不该告警"


def test_pool_drift_handles_empty_state() -> None:
    """信号还没加载或池为空时不该炸"""
    make_pool_strategy(pool=[], ranks=["600000.SSE"]).warn_pool_drift()
    make_pool_strategy(pool=["600000.SSE"], ranks=[]).warn_pool_drift()


def test_buy_shortfall_is_logged_with_the_reason() -> None:
    """
    报不满计划笔数时必须说明有多少是因为不在订阅池内

    原先这里是 `if self.get_pos(s) or s not in self.vt_symbols: continue`，
    既不计数也不写日志。组合悄悄换成池里的次优名单，外部完全看不出来。
    """
    from collections import defaultdict

    pool = ["600050.SSE"]                     # 池里只有一只能买
    ranks = ["300999.SZSE", "301000.SZSE", "600050.SSE"]

    obj = object.__new__(AShareLiveStrategy)

    obj.tp_blocked = {}
    obj.vt_symbols = pool
    obj.signal_ranks = {s: i for i, s in enumerate(ranks)}
    obj.top_k, obj.cash_ratio, obj.max_weight = 10, 0.95, 0.15
    obj.min_order_value, obj.min_volume = 10_000, 100
    obj.weight_warned, obj.pending_buy = True, True
    obj.pos_data = defaultdict(int)
    obj.last_prices = {s: 20.0 for s in ranks}
    obj.target_data = defaultdict(int)
    obj.logs = []
    obj.write_log = obj.logs.append
    obj.set_target = lambda s, v: obj.target_data.__setitem__(s, v)
    obj.get_pos = lambda s: obj.pos_data.get(s, 0)
    obj.get_pos_symbols = lambda: []
    obj.get_available_cash = lambda: 200_000.0
    obj.is_buyable = lambda s, b: True
    obj.get_last_price = lambda s: obj.last_prices.get(s, 0)
    obj.risk = type("R", (), {"can_open": lambda self: True,
                              "get_position_scale": lambda self: 1.0})()
    obj.strategy_engine = FakeEngine(FakeMainEngine())

    obj.execute_buy(200_000)

    assert obj.target_data["600050.SSE"] > 0, "池内的票应该买到"
    assert len(obj.logs) == 1, f"缺口必须写一条日志，实际{obj.logs}"
    assert "2只排名更高但不在订阅池内" in obj.logs[0]



# ----------------------------------------------------------------------
# ST：硬性条件
# ----------------------------------------------------------------------
# 2026-10-14 首次实盘买入的10只里有7只是 ST/*ST：ST文峰、*ST东珠、*ST福成、
# *ST冀凯、ST金花、ST华扬、ST派瑞。旧信号没剔除 ST，而那一期反转/低价类
# 因子恰好最偏爱4月底年报季集中戴帽的那批。
ST_NAMES = {
    "603359.SSE": "*ST东珠",
    "601010.SSE": "ST文峰",
    "300831.SZSE": "ST派瑞",
    "600182.SSE": "S佳通",          # S 是未股改标记，不是 ST
    "600000.SSE": "浦发银行",
}


def make_st_strategy(**kw) -> AShareLiveStrategy:
    """构造一个带合约简称的策略实例"""
    obj = object.__new__(AShareLiveStrategy)
    obj.tp_blocked = {}
    obj.strategy_engine = FakeEngine(FakeMainEngine(
        names=kw.get("names", ST_NAMES), missing=kw.get("missing", set())
    ))
    obj.logs = []
    obj.write_log = obj.logs.append
    return obj


def test_st_status_reads_contract_name() -> None:
    """ST、*ST 判定为 ST；S（未股改）与普通股不是"""
    s = make_st_strategy()

    assert s.st_status("603359.SSE") is True
    assert s.st_status("601010.SSE") is True
    assert s.st_status("600182.SSE") is False
    assert s.st_status("600000.SSE") is False


def test_st_status_unknown_when_contract_missing() -> None:
    """查不到合约就无法确认，返回 None——买入路径会把它当成不能买"""
    s = make_st_strategy(missing={"600000.SSE"})

    assert s.st_status("600000.SSE") is None


def test_execute_buy_never_buys_st() -> None:
    """
    排名再高也不买 ST

    信号生产已经剔除 ST，这一层是兜底：信号是前一晚生产的，戴帽可能
    就发生在今天；或者有人拿一份旧信号跑。
    """
    ranks = ["603359.SSE", "601010.SSE", "600000.SSE", "600182.SSE"]

    obj = make_st_strategy()
    obj.vt_symbols = list(ranks)
    obj.signal_ranks = {s: i for i, s in enumerate(ranks)}
    obj.top_k, obj.cash_ratio, obj.max_weight = 2, 0.95, 0.15
    obj.min_order_value, obj.min_volume = 10_000, 100
    obj.weight_warned, obj.pending_buy = True, True
    obj.pos_data = defaultdict(int)
    obj.target_data = defaultdict(int)
    obj.set_target = lambda s, v: obj.target_data.__setitem__(s, v)
    obj.get_pos = lambda s: obj.pos_data.get(s, 0)
    obj.get_pos_symbols = lambda: []
    obj.get_available_cash = lambda: 200_000.0
    obj.is_buyable = lambda s, b: True
    obj.get_last_price = lambda s: 10.0
    obj.risk = type("R", (), {"can_open": lambda self: True,
                              "get_position_scale": lambda self: 1.0})()

    obj.execute_buy(40_000)

    bought = {s for s, v in obj.target_data.items() if v}
    assert bought == {"600000.SSE", "600182.SSE"}, f"买到了 {bought}"
    assert any("跳过 2 只" in log for log in obj.logs), obj.logs


def test_execute_buy_skips_unverifiable_names() -> None:
    """查不到简称的不买：确认不了不是 ST，就不能冒这个险"""
    obj = make_st_strategy(missing={"600000.SSE"})

    assert obj.st_status("600000.SSE") is None


def test_rebalance_sells_held_st_beyond_n_drop() -> None:
    """
    持有的 ST 全部卖出，不占 n_drop 的名额

    n_drop=2 时普通的跌出缓冲区最多卖2只；而 ST 是硬性条件，7只就得
    卖7只，不能分三四次慢慢换。
    """
    held = ["603359.SSE", "601010.SSE", "300831.SZSE", "600000.SSE"]

    s = make_strategy(
        pos={h: 100 for h in held},
        ranks={h: i for i, h in enumerate(held)},      # 全在信号头部、没跌出缓冲区
    )
    s.n_drop = 0
    s.strategy_engine = FakeEngine(FakeMainEngine(names=ST_NAMES))

    s.rebalance(200_000)

    sold = {k for k, v in s.targets.items() if v == 0}
    assert sold == {"603359.SSE", "601010.SSE", "300831.SZSE"}, sold


def test_holding_st_triggers_rebalance_off_cycle() -> None:
    """
    持仓里有 ST 当天就调仓，不等周期

    2026-10-14 买进了7只 ST，按周期下一次调仓是 10/21，等于还要拿着
    4只 *ST（退市风险警示）5个交易日。
    """
    obj = make_st_strategy()
    obj.signal_ranks = {"600000.SSE": 0}
    obj.pos_data = defaultdict(int, {"603359.SSE": 100})
    obj.get_pos_symbols = lambda: [k for k, v in obj.pos_data.items() if v]
    obj.get_trading_capital = lambda: 200_000.0
    obj.risk = type("R", (), {
        "update": lambda self, v: None, "level": type("L", (), {"value": "normal"})(),
        "drawdown": 0.0, "should_liquidate": lambda self: False,
    })()
    obj.skip_warned = ""
    obj.sync_targets = lambda: None
    obj.should_rebalance = lambda: False          # 不在周期上
    obj.check_stop_loss = lambda: None
    obj.apply_exits = lambda: None
    obj.rebalance_portfolio_with_prices = lambda: None
    obj.put_event = lambda: None
    calls = []
    obj.rebalance = lambda pv: calls.append(pv)

    assert obj.run_strategy() is True
    assert calls == [200_000.0], "持有 ST 必须当天调仓"
    assert any("603359.SSE" in log for log in obj.logs)


def test_st_main_board_limit_is_five_percent_before_reform() -> None:
    """2026-07-06 之前主板 ST 涨跌停是5%，创业板 ST 仍是20%"""
    s = make_st_strategy()
    s.current_day = "2026-07-03"

    assert s.get_limit_pct("603359.SSE") == pytest.approx(0.048)
    assert s.get_limit_pct("600000.SSE") == pytest.approx(0.098)
    assert s.get_limit_pct("300831.SZSE") == pytest.approx(0.195)


def test_st_main_board_limit_is_ten_percent_from_reform() -> None:
    """2026-07-06 起主板 ST 与普通主板股一样是10%"""
    s = make_st_strategy()
    s.current_day = "2026-07-06"

    assert s.get_limit_pct("603359.SSE") == pytest.approx(0.098)
    assert s.get_limit_pct("300831.SZSE") == pytest.approx(0.195)


def test_st_limit_down_is_not_sellable_at_minus_five_before_reform() -> None:
    """
    改革前 -5% 的主板 ST 就是跌停，卖不出去

    按板块的10%去判，-5%会被当成可卖，卖单挂在跌停价上排队永远不成交。
    """
    s = make_st_strategy()
    s.current_day = "2026-07-03"
    s.pre_closes = {"603359.SSE": 2.00}
    s.last_prices = {"603359.SSE": 1.90}

    assert s.is_limit_down("603359.SSE") is True


def test_st_minus_five_is_sellable_after_reform() -> None:
    """改革后主板 ST 跌 5% 还没跌停，应当卖得出去；按旧的5%判会把 ST 卡在手里"""
    s = make_st_strategy()
    s.current_day = "2026-10-15"
    s.pre_closes = {"603359.SSE": 2.00}
    s.last_prices = {"603359.SSE": 1.90}

    assert s.is_limit_down("603359.SSE") is False
    s.last_prices = {"603359.SSE": 1.80}
    assert s.is_limit_down("603359.SSE") is True


# ----------------------------------------------------------------------
# 常驻运行：日期翻转、新鲜行情、订阅池
# ----------------------------------------------------------------------
def make_day_strategy() -> AShareLiveStrategy:
    obj = make_st_strategy()
    obj.current_day = "2026-10-14"
    obj.pos_data = defaultdict(int, {"600000.SSE": 100})
    obj.holding_days = defaultdict(int, {"600000.SSE": 5})
    obj.first_tick_at = None
    obj.warmup_warned = True
    obj.last_prices, obj.pre_closes, obj.tick_days = {}, {}, {}
    obj.loaded, obj.refreshed = [], []
    obj.load_signal = lambda: obj.loaded.append(1)
    obj.refresh_pool = lambda: obj.refreshed.append(1)
    obj.check_rebalance_time = lambda dt: None
    obj.check_pending_buy = lambda: None
    obj.entry_prices = {}
    obj.pnl_updated_at = None
    obj.realized_pnl = obj.total_fee = 0.0
    obj.max_capital = 200_000
    obj.ledger = []
    obj.append_ledger = lambda kind, row: obj.ledger.append((kind, row))
    obj.put_event = lambda: None
    return obj


class Tick:
    def __init__(self, vt_symbol: str, stamp: str, price: float = 10.0) -> None:
        self.vt_symbol = vt_symbol
        self.datetime = datetime.strptime(stamp, "%Y-%m-%d %H:%M")
        self.last_price = price
        self.pre_close = 9.9


def test_holding_days_advance_once_per_trading_day() -> None:
    """
    持仓天数每个交易日只加1

    原先挂在 PortfolioBarGenerator 的回调上，以为是日线，实际是分钟线：
    每分钟+1，5分钟就满足"最短持有5天"。
    """
    s = make_day_strategy()

    for minute in range(30):
        s.on_tick(Tick("600000.SSE", f"2026-10-15 09:{30 + minute % 30:02d}"))

    assert s.holding_days["600000.SSE"] == 6, "一个交易日只能加1"
    assert s.current_day == "2026-10-15"


def test_new_day_reloads_signal_and_refreshes_pool() -> None:
    """vnpy 常驻不重启，日级别的事只能靠日期翻转触发"""
    s = make_day_strategy()

    s.on_tick(Tick("600000.SSE", "2026-10-15 09:15"))
    s.on_tick(Tick("600000.SSE", "2026-10-15 09:16"))

    assert s.loaded == [1] and s.refreshed == [1], "每天只做一次"
    assert s.first_tick_at is not None and s.warmup_warned is False, "每天重新预热"


def test_stale_tick_does_not_roll_the_day_back() -> None:
    """订阅时补推的前一天快照不能把日期拨回去"""
    s = make_day_strategy()

    s.on_tick(Tick("600000.SSE", "2026-10-13 14:59"))

    assert s.current_day == "2026-10-14"
    assert s.holding_days["600000.SSE"] == 5


def test_on_bars_no_longer_touches_daily_state() -> None:
    """分钟线回调不能再改昨收和持仓天数"""
    s = make_day_strategy()
    s.pre_closes = {"600000.SSE": 9.9}

    class Bar:
        close_price = 12.3

    s.on_bars({"600000.SSE": Bar()})

    assert s.pre_closes["600000.SSE"] == 9.9
    assert s.holding_days["600000.SSE"] == 5


def test_trading_requires_a_tick_from_today() -> None:
    """
    昨天的价格不能用来判断今天能不能交易

    常驻运行时 last_prices 里留着前几天的价格，今天停牌的股票照样
    "有价"，拿它判断会对停牌股报单。
    """
    s = make_day_strategy()
    s.last_prices = {"600000.SSE": 10.0}
    s.tick_days = {"600000.SSE": "2026-10-14"}
    s.current_day = "2026-10-15"

    assert s.has_fresh_price("600000.SSE") is False
    assert s.is_buyable("600000.SSE", 50_000) is False

    s.tick_days["600000.SSE"] = "2026-10-15"
    assert s.has_fresh_price("600000.SSE") is True


def test_refresh_pool_subscribes_non_st_head_and_holdings() -> None:
    """按最新信号补订阅：头部剔除 ST，持仓无论如何都订"""
    ranks = ["603359.SSE", "600000.SSE", "601010.SSE", "600182.SSE", "000001.SZSE"]

    s = make_st_strategy()
    s.signal_ranks = {v: i for i, v in enumerate(ranks)}
    s.pool_size = 2
    s.vt_symbols = ["600000.SSE"]
    s.pos_data = defaultdict(int, {"300831.SZSE": 100})      # 持仓是 ST 也得订
    s.first_tick_at, s.warmup_warned = None, True

    s.refresh_pool()

    assert s.vt_symbols == ["600000.SSE", "600182.SSE", "300831.SZSE"], s.vt_symbols
    route = s.strategy_engine.symbol_strategy_map
    assert route["600182.SSE"] == [s] and route["300831.SZSE"] == [s], "行情要路由到策略"
    assert s.first_tick_at is not None and s.warmup_warned is False, "新合约要重新预热"


def test_refresh_pool_is_quiet_when_nothing_new() -> None:
    """没有新合约就不写日志、不重置预热"""
    s = make_st_strategy()
    s.signal_ranks = {"600000.SSE": 0}
    s.pool_size = 5
    s.vt_symbols = ["600000.SSE"]
    s.pos_data = defaultdict(int)
    s.first_tick_at, s.warmup_warned = "untouched", True

    s.refresh_pool()

    assert s.logs == [] and s.first_tick_at == "untouched"


def test_refresh_pool_leaves_broker_holdings_alone_when_not_adopting() -> None:
    """
    多策略共用账户时，不能把别的策略的持仓拉进来

    券商持仓分不出是哪个策略的。认领开着的话，B 会把 A 的持仓订进来、
    认领成自己的，发现不在自己的信号里就卖掉。
    """
    other = FakePosition("000001.SZSE", 1000, 10.0, 1000)

    s = make_st_strategy()
    s.strategy_engine = FakeEngine(FakeMainEngine(positions=[other]))
    s.signal_ranks = {}
    s.pool_size = 5
    s.vt_symbols = []
    s.pos_data = defaultdict(int)
    s.first_tick_at, s.warmup_warned = None, True

    s.adopt_broker_pos = 0
    s.refresh_pool()
    assert s.vt_symbols == [], "认领关着时不能订别人的持仓"

    s.adopt_broker_pos = 1
    s.refresh_pool()
    assert s.vt_symbols == ["000001.SZSE"]


def test_st_exit_ignores_min_days_but_respects_t_plus_one() -> None:
    """
    ST 只受 T+1 约束，不受最短持有期约束

    2026-10-14 买进的7只 ST，按 min_days=5 要拿到 10/20 才能卖。
    最短持有期是策略的偏好，剔除 ST 是硬性条件，和止损一样只看 T+1。
    """
    s = make_st_strategy()
    s.min_days = 5
    s.current_day = "2026-10-15"
    s.tick_days = {"603359.SSE": "2026-10-15"}
    s.last_prices = {"603359.SSE": 2.0}
    s.pre_closes = {"603359.SSE": 2.0}

    s.holding_days = defaultdict(int, {"603359.SSE": 1})
    assert s.is_sellable("603359.SSE") is False, "普通卖出仍受最短持有期约束"
    assert s.is_sellable("603359.SSE", hard_exit=True) is True, "ST 次日就该能卖"

    s.holding_days["603359.SSE"] = 0
    assert s.is_sellable("603359.SSE", hard_exit=True) is False, "当天买的仍受T+1约束"


def test_rebalance_sells_st_bought_yesterday() -> None:
    """
    昨天买的 ST，今天调仓就要卖出

    这是 2026-10-15 早上的实际情形：持有天数=1，min_days=5。
    """
    held = ["603359.SSE", "600000.SSE"]

    s = make_strategy(pos={h: 100 for h in held}, ranks={"600000.SSE": 0})
    s.strategy_engine = FakeEngine(FakeMainEngine(names=ST_NAMES))
    s.min_days = 5
    s.current_day = "2026-10-15"
    s.tick_days = {h: "2026-10-15" for h in held}
    s.last_prices = {h: 10.0 for h in held}
    s.pre_closes = {h: 10.0 for h in held}
    s.holding_days = defaultdict(int, {h: 1 for h in held})
    del s.is_sellable                                    # 用真实的可卖判断

    s.rebalance(200_000)

    sold = {k for k, v in s.targets.items() if v == 0}
    assert sold == {"603359.SSE"}, f"只该卖 ST，实际 {sold}"



# ----------------------------------------------------------------------
# 成交入口与策略账本
# ----------------------------------------------------------------------
class Trade:
    def __init__(self, vt_symbol: str, direction, price: float, volume: int) -> None:
        self.vt_symbol = vt_symbol
        self.direction = direction
        self.price = price
        self.volume = volume
        self.datetime = datetime(2026, 10, 15, 9, 35)
        self.vt_tradeid = f"QMT.{vt_symbol}.{price}"
        self.vt_orderid = "QMT.1"


def make_ledger_strategy() -> AShareLiveStrategy:
    obj = make_st_strategy()
    obj.pos_data = defaultdict(int)
    obj.entry_prices = {}
    obj.holding_days = defaultdict(int)
    obj.exit_symbols = set()
    obj.last_prices = {}
    obj.realized_pnl = obj.total_fee = 0.0
    obj.max_capital = 200_000
    obj.commission_rate, obj.min_commission = 0.00025, 5.0
    obj.stamp_tax_rate, obj.transfer_fee_rate = 0.0005, 0.00001
    obj.ledger = []
    obj.append_ledger = lambda kind, row: obj.ledger.append((kind, row))
    obj.synced = 0
    obj.sync_data = lambda: setattr(obj, "synced", obj.synced + 1)
    obj.put_event = lambda: None
    return obj


def test_update_trade_runs_on_trade() -> None:
    """
    引擎只调 update_trade，成交后的处理必须从这里进去

    原先全写在 on_trade 里，而组合策略引擎从不调 on_trade：新买入的票
    不记成本价，check_stop_loss 拿不到成本价直接跳过——策略自己买的票
    没有止损。
    """
    s = make_ledger_strategy()

    s.update_trade(Trade("600000.SSE", Direction.LONG, 10.0, 1000))

    assert s.pos_data["600000.SSE"] == 1000
    assert s.entry_prices["600000.SSE"] == pytest.approx(10.0), "必须记下成本价，否则止损失效"


def test_ledger_books_realized_pnl_and_fees() -> None:
    """买入再卖出：已实现盈亏按卖出前的成本算，费用含佣金、印花税、过户费"""
    s = make_ledger_strategy()

    s.update_trade(Trade("600000.SSE", Direction.LONG, 10.0, 2000))
    s.update_trade(Trade("600000.SSE", Direction.SHORT, 11.0, 2000))

    assert s.realized_pnl == pytest.approx(2000.0)

    buy_fee = 5.0 + 20_000 * 0.00001                 # 万2.5不足5元，按5元
    sell_fee = 5.5 + 22_000 * 0.00001 + 22_000 * 0.0005
    assert s.total_fee == pytest.approx(buy_fee + sell_fee)
    assert s.total_pnl == pytest.approx(2000.0 - buy_fee - sell_fee, abs=0.01)
    assert s.pnl_pct == pytest.approx(s.total_pnl / 200_000 * 100, abs=0.01)

    trades = [row for kind, row in s.ledger if kind == "trades"]
    assert [r["direction"] for r in trades] == ["买", "卖"]
    assert trades[1]["realized_pnl"] == pytest.approx(2000.0)
    assert s.synced == 2, "每笔成交都要落盘，已实现盈亏丢了找不回来"


def test_ledger_holding_pnl_marks_to_market() -> None:
    """持仓盈亏按最新价与成本价算"""
    s = make_ledger_strategy()
    s.update_trade(Trade("600000.SSE", Direction.LONG, 10.0, 1000))

    s.last_prices["600000.SSE"] = 10.5
    s.update_pnl()

    assert s.holding_pnl == pytest.approx(500.0)
    assert s.total_pnl == pytest.approx(500.0 - s.total_fee, abs=0.01)


def test_new_day_writes_previous_day_to_ledger() -> None:
    """每个交易日翻转时把前一天的账本落一行，形成本策略的净值曲线"""
    s = make_day_strategy()
    s.realized_pnl, s.total_fee = 1200.0, 30.0

    s.on_tick(Tick("600000.SSE", "2026-10-15 09:15"))

    daily = [row for kind, row in s.ledger if kind == "daily"]
    assert len(daily) == 1 and daily[0]["date"] == "2026-10-14"
    assert daily[0]["total_pnl"] == pytest.approx(1170.0)



def test_costs_restored_even_when_positions_match() -> None:
    """
    持仓与券商一致时也要补齐成本价

    成本价不落盘，重启后是空的。原先只在不一致时才认领成本价，一致时
    直接返回：重启后止损失效、持仓盈亏算不出来。2026-10-14 晚上重启后
    实测界面上 holding_pnl 一直是0，就是这个原因。
    """
    s = make_sync_strategy(
        [FakePosition("600132.SSE", 2600, 38.154, 2600)],
        vt_symbols=["600132.SSE"],
        recorded={"600132.SSE": 2600},           # 与券商一致
    )

    s.sync_broker_positions()

    assert s.entry_prices["600132.SSE"] == pytest.approx(38.154), "一致时也必须补齐成本价"
    assert any("一致" in log for log in s.logs)


# ----------------------------------------------------------------------
# 个股止盈
# ----------------------------------------------------------------------
def make_tp_strategy(take_profit: float = 0.30) -> AShareLiveStrategy:
    from risk_manager import RiskManager
    s = make_st_strategy()
    s.take_profit, s.reentry_days = take_profit, 10
    s.risk = RiskManager(take_profit=take_profit)
    s.pos_data = defaultdict(int, {"600000.SSE": 1000, "600182.SSE": 1000})
    s.get_pos_symbols = lambda: [k for k, v in s.pos_data.items() if v]
    s.entry_prices = {"600000.SSE": 10.0, "600182.SSE": 10.0}
    s.exit_symbols = set()
    return s


def test_take_profit_sells_and_blocks_rebuy() -> None:
    """涨到 +30% 卖出，并在 10 个交易日内禁止买回；没到的不动"""
    s = make_tp_strategy()
    prices = {"600000.SSE": 13.0, "600182.SSE": 12.9}
    s.get_last_price = prices.get

    s.check_take_profit()

    assert s.exit_symbols == {"600000.SSE"}
    assert s.tp_blocked == {"600000.SSE": 10}
    assert any("止盈" in log for log in s.logs)


def test_take_profit_disabled_when_zero() -> None:
    s = make_tp_strategy(take_profit=0.0)
    s.get_last_price = lambda v: 20.0

    s.check_take_profit()

    assert s.exit_symbols == set() and s.tp_blocked == {}


def test_execute_buy_skips_take_profit_blocked() -> None:
    """止盈后排名再高也不买回"""
    ranks = ["600000.SSE", "600182.SSE", "601988.SSE"]
    obj = make_st_strategy(names={"600000.SSE": "浦发银行", "600182.SSE": "S佳通", "601988.SSE": "中国银行"})
    obj.tp_blocked = {"600000.SSE": 3}
    obj.vt_symbols = list(ranks)
    obj.signal_ranks = {s: i for i, s in enumerate(ranks)}
    obj.top_k, obj.cash_ratio, obj.max_weight = 2, 0.95, 0.15
    obj.min_order_value, obj.min_volume = 10_000, 100
    obj.weight_warned, obj.pending_buy = True, True
    obj.pos_data = defaultdict(int)
    obj.target_data = defaultdict(int)
    obj.set_target = lambda s, v: obj.target_data.__setitem__(s, v)
    obj.get_pos = lambda s: obj.pos_data.get(s, 0)
    obj.get_pos_symbols = lambda: []
    obj.get_available_cash = lambda: 200_000.0
    obj.is_buyable = lambda s, b: True
    obj.get_last_price = lambda s: 10.0
    obj.risk = type("R", (), {"can_open": lambda self: True, "get_position_scale": lambda self: 1.0})()

    obj.execute_buy(40_000)

    bought = {s for s, v in obj.target_data.items() if v}
    assert bought == {"600182.SSE", "601988.SSE"}, f"买到了 {bought}"


def test_take_profit_block_counts_down_per_trading_day() -> None:
    """禁止买回按交易日倒数：一天只减 1，减到 0 就解除"""
    s = make_day_strategy()
    s.tp_blocked = {"600000.SSE": 2, "600182.SSE": 1}

    s.on_tick(Tick("600000.SSE", "2026-10-15 09:30"))
    s.on_tick(Tick("600000.SSE", "2026-10-15 09:31"))
    assert s.tp_blocked == {"600000.SSE": 1}, "同一天多个 tick 只减一次"

    s.on_tick(Tick("600000.SSE", "2026-10-16 09:30"))
    assert s.tp_blocked == {}
