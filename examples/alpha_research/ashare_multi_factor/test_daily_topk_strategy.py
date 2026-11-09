"""
每天按排名换股（daily_topk_strategy.py）

运行：
    pytest test_daily_topk_strategy.py -q
"""

import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from vnpy.trader.constant import Direction, Exchange     # noqa: E402
from vnpy.trader.object import BarData                    # noqa: E402

from daily_topk_strategy import DailyTopKStrategy        # noqa: E402

DAY = datetime(2026, 3, 3)


def code(i: int) -> str:
    return f"{600000 + i}.SSE"


def bar(vt_symbol: str, open_: float = 10.0, turnover: float = 1e8) -> BarData:
    symbol, _ = vt_symbol.split(".")
    return BarData(symbol=symbol, exchange=Exchange.SSE, datetime=DAY, open_price=open_, high_price=open_, low_price=open_,
                   close_price=open_, volume=1e6, turnover=turnover, open_interest=open_, gateway_name="T")


class Engine:
    """假引擎：记录委托；涨跌停价默认离开盘价很远"""

    slippage = 0.001

    def __init__(self, cash: float = 0.0) -> None:
        self.cash = cash
        self.datetime = DAY
        self.sent: list[tuple[str, Direction, float]] = []
        self.limits: dict[str, tuple[float, float, float]] = {}
        self.signal = pl.DataFrame()

    def limit_prices(self, vt_symbol: str, bar: BarData) -> tuple[float, float, float]:
        return self.limits.get(vt_symbol, (bar.open_price, bar.open_price * 1.1, bar.open_price * 0.9))

    def fee(self, amount: float, direction: Direction, day) -> float:
        return 5.0

    def send_order(self, strategy, vt_symbol, direction, offset, price, volume) -> list[str]:
        self.sent.append((vt_symbol, direction, volume))
        return []

    def write_log(self, msg, strategy=None) -> None:
        pass

    def get_cash_available(self) -> float:
        return self.cash

    def get_holding_value(self) -> float:
        return 0.0

    def get_signal(self) -> pl.DataFrame:
        return self.signal


def strategy(cash: float, held: dict[str, float], ranked: list[str]) -> tuple[DailyTopKStrategy, Engine]:
    """持仓 held、前一天收盘后的排名 ranked（净值 20 万，单只 1.9 万）"""
    engine = Engine(cash)
    s = object.__new__(DailyTopKStrategy)
    s.strategy_engine = engine
    s.pos_data, s.target_data = defaultdict(float, held), defaultdict(float)
    s.orders, s.active_orderids = {}, set()
    s.on_init()
    for vt_symbol in held:
        s.holding_days[vt_symbol] = 3
        s.entry_prices[vt_symbol] = 10.0
    s.ordered = ranked
    s.ranks = {vt_symbol: rank for rank, vt_symbol in enumerate(ranked)}
    s.last_bars = {vt_symbol: bar(vt_symbol) for vt_symbol in ranked}
    s.last_value = 200_000.0
    return s, engine


def bars_for(symbols) -> dict[str, BarData]:
    return {vt_symbol: bar(vt_symbol) for vt_symbol in symbols}


def sent(engine: Engine, direction: Direction) -> list[str]:
    return [vt_symbol for vt_symbol, d, _ in engine.sent if d == direction]


RANKED = [code(i) for i in range(30)]


def test_sells_everything_outside_top_10_and_buys_from_the_top() -> None:
    held = {code(i): 1000.0 for i in (0, 1, 15, 20)}          # 前 10 里 2 只，掉出 2 只
    s, engine = strategy(160_000.0, held, RANKED)
    s.on_open(bars_for(RANKED))
    assert sorted(sent(engine, Direction.SHORT)) == [code(15), code(20)], "掉出前 10 的全卖，不限只数"
    assert sent(engine, Direction.LONG) == [code(i) for i in range(2, 10)], "按排名补到 10 只"


def test_top_10_holdings_are_left_alone() -> None:
    held = {code(i): 1000.0 for i in range(10)}
    s, engine = strategy(1_000.0, held, RANKED)
    s.on_open(bars_for(RANKED))
    assert engine.sent == []


def test_stop_loss_name_still_ranked_is_skipped_today() -> None:
    """止损的还在名单内：今天不买回，从排名往下顺延"""
    held = {code(i): 1000.0 for i in range(10)}
    s, engine = strategy(20_000.0, held, RANKED)
    s.entry_prices[code(0)] = 11.0                             # 开盘 10 元，亏 9%
    s.on_open(bars_for(RANKED))
    assert sent(engine, Direction.SHORT) == [code(0)]
    assert sent(engine, Direction.LONG) == [code(10)], "第 1 名今天刚止损，买下一个没持有的"


def test_take_profit_has_no_reentry_block() -> None:
    """止盈后第二天还在前列可以买回"""
    held = {code(i): 1000.0 for i in range(10)}
    s, _ = strategy(20_000.0, held, RANKED)
    s.entry_prices[code(0)] = 7.5                              # 开盘 10 元，赚 33%
    s.on_open(bars_for(RANKED))
    assert code(0) in s.exit_symbols
    assert s.blocked_until.get(code(0), -1) <= s.bar_count, "没有禁买期"


def test_limit_down_or_suspended_holding_still_counts() -> None:
    """卖不掉的仍算持仓，不多买"""
    held = {code(i): 1000.0 for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 20)}
    s, engine = strategy(20_000.0, held, RANKED)
    engine.limits[code(20)] = (9.0, 11.0, 9.0)                 # 开盘即跌停
    s.on_open(bars_for(RANKED))
    assert code(20) not in sent(engine, Direction.SHORT)
    assert len(sent(engine, Direction.LONG)) == 0, "持仓仍是 10 只"


def test_limit_up_or_suspended_candidate_moves_to_next_name() -> None:
    held = {code(i): 1000.0 for i in range(9)}
    s, engine = strategy(20_000.0, held, RANKED)
    engine.limits[code(9)] = (11.0, 11.0, 9.0)                 # 第 10 名开盘涨停
    s.on_open(bars_for(RANKED))
    assert sent(engine, Direction.LONG) == [code(10)]


def test_buys_are_limited_by_cash_plus_todays_sales() -> None:
    held = {code(20): 2000.0}                                  # 卖出约 2 万
    s, engine = strategy(0.0, held, RANKED)
    s.on_open(bars_for(RANKED))
    assert sent(engine, Direction.SHORT) == [code(20)]
    assert len(sent(engine, Direction.LONG)) == 1, "只有卖出所得，买 1 只（1.9 万），剩下的钱不够 1 万"


def test_decisions_do_not_touch_todays_signal_or_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """开盘时当天的信号、收盘净值都还不知道"""
    held = {code(20): 1000.0}
    s, engine = strategy(100_000.0, held, RANKED)

    def forbidden(*args):
        raise AssertionError("开盘时不能读当天信号或按当天收盘算净值")

    monkeypatch.setattr(engine, "get_signal", forbidden)
    monkeypatch.setattr(engine, "get_holding_value", forbidden)
    s.on_open(bars_for(RANKED))
    assert sent(engine, Direction.SHORT) == [code(20)] and sent(engine, Direction.LONG)


def test_rotate_days_and_n_drop() -> None:
    """隔 5 天换股、每次最多卖 2 只：换股日先卖最差的；其余日子不按排名卖，但止损的当天按排名补上"""
    held = {code(i): 1000.0 for i in (0, 1, 2, 3, 4, 5, 6, 20, 25, 28)}
    s, engine = strategy(40_000.0, held, RANKED)
    s.rotate_days, s.n_drop, s.buffer_ratio, s.bar_count = 5, 2, 1.5, 6
    s.on_open(bars_for(RANKED))
    assert sent(engine, Direction.SHORT) == [code(28), code(25)], "第 6 根是换股日：最差的 2 只"

    s, engine = strategy(20_000.0, held, RANKED)
    s.rotate_days, s.n_drop, s.buffer_ratio, s.bar_count = 5, 2, 1.5, 7
    s.entry_prices[code(0)] = 11.0
    s.on_open(bars_for(RANKED))
    assert sent(engine, Direction.SHORT) == [code(0)], "非换股日只有止损"
    assert sent(engine, Direction.LONG) == [code(7)], "止损后当天按排名补上"


def test_on_bars_records_ranking_without_orders() -> None:
    s, engine = strategy(200_000.0, {}, [])
    engine.signal = pl.DataFrame({"vt_symbol": [code(1), code(0)], "signal": [0.1, 0.9]})
    s.on_bars(bars_for([code(0), code(1)]))
    assert s.ordered == [code(0), code(1)] and s.ranks[code(1)] == 1 and engine.sent == []
