"""
A 股回测撮合测试：停牌、开盘涨跌停、创业板 20%、除权参考价、滑点、手续费、撤单

运行：
    pytest test_ashare_backtesting.py -q
"""

import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import pytest

from vnpy.trader.constant import Direction, Exchange, Offset, Status
from vnpy.trader.object import BarData, OrderData

sys.path.insert(0, str(Path(__file__).parent))

from ashare_backtesting import AShareBacktestingEngine, limit_pct, round_price   # noqa: E402

DAY = datetime(2026, 3, 3)


class StubStrategy:
    def __init__(self) -> None:
        self.orders, self.trades = [], []
        self.pos_data: defaultdict[str, float] = defaultdict(float)

    def update_order(self, order) -> None:
        self.orders.append((order.vt_orderid, order.status))

    def update_trade(self, trade) -> None:
        self.trades.append(trade)
        self.pos_data[trade.vt_symbol] += trade.volume if trade.direction == Direction.LONG else -trade.volume


def bar(symbol: str, exchange: Exchange, open_: float, close: float, raw_close: float) -> BarData:
    return BarData(symbol=symbol, exchange=exchange, datetime=DAY, open_price=open_, high_price=max(open_, close),
                   low_price=min(open_, close), close_price=close, open_interest=raw_close, gateway_name="BT")


def make_engine(bars: dict, pre_closes: dict, slippage: float = 0.001) -> AShareBacktestingEngine:
    e = object.__new__(AShareBacktestingEngine)
    e.slippage, e.commission_rate, e.min_commission, e.transfer_rate = slippage, 0.00025, 5.0, 0.00001
    e.st_ranges, e.rejects = {}, {"停牌": 0, "开盘涨停买不到": 0, "开盘跌停卖不掉": 0, "卖出超过持仓": 0}
    e.datetime = DAY
    e.history_data = {(DAY, s): b for s, b in bars.items()}
    e.pre_closes = dict(pre_closes)
    e.sizes = {}
    e.cash = 1_000_000.0
    e.trade_count = 0
    e.trades = {}
    e.active_limit_orders = {}
    e.gateway_name = "BT"
    e.strategy = StubStrategy()
    return e


def order(engine, vt_symbol: str, direction: Direction, volume: float = 1000, price: float = 100.0) -> OrderData:
    symbol, ex = vt_symbol.split(".")
    o = OrderData(symbol=symbol, exchange=Exchange(ex), orderid=str(len(engine.active_limit_orders) + 1),
                  direction=direction, offset=Offset.NONE, price=price, volume=volume, status=Status.SUBMITTING,
                  gateway_name="BT")
    engine.active_limit_orders[o.vt_orderid] = o
    return o


def test_suspended_day_never_fills() -> None:
    e = make_engine({}, {"600000.SSE": 10.0})
    order(e, "600000.SSE", Direction.LONG)
    e.cross_order()
    assert e.strategy.trades == [] and e.rejects["停牌"] == 1
    assert e.active_limit_orders == {}, "当天没成交要撤单，不能留到第二天"


def test_open_at_limit_up_cannot_buy() -> None:
    """前收 10 元、主板，开盘 11.00 = 涨停价：买不到"""
    e = make_engine({"600000.SSE": bar("600000", Exchange.SSE, 11.0, 11.0, 11.0)}, {"600000.SSE": 10.0})
    order(e, "600000.SSE", Direction.LONG)
    e.cross_order()
    assert e.strategy.trades == [] and e.rejects["开盘涨停买不到"] == 1


def test_open_at_limit_down_cannot_sell() -> None:
    e = make_engine({"600000.SSE": bar("600000", Exchange.SSE, 9.0, 9.2, 9.2)}, {"600000.SSE": 10.0})
    e.strategy.pos_data["600000.SSE"] = 1000
    order(e, "600000.SSE", Direction.SHORT)
    e.cross_order()
    assert e.strategy.trades == [] and e.rejects["开盘跌停卖不掉"] == 1


def test_chinext_uses_20pct() -> None:
    """创业板开盘 +10% 不是涨停，能买到（按 ±10% 判会被误挡）"""
    e = make_engine({"300750.SZSE": bar("300750", Exchange.SZSE, 11.0, 11.5, 11.5)}, {"300750.SZSE": 10.0})
    order(e, "300750.SZSE", Direction.LONG)
    e.cross_order()
    assert len(e.strategy.trades) == 1


def test_ex_dividend_reference_price() -> None:
    """
    除权日：前一日后复权收盘 20（真实 10），当天复权因子 2.2（每股派息后参考价 9.09）

    涨停价按参考价 9.09 × 1.1 = 10.00 算；开盘真实价 10.00 就是涨停。
    若直接用前一日真实收盘 10 元算涨停价（11.00），会误判成能买
    """
    # 当天后复权收盘 22 / 不复权收盘 10 = 因子 2.2；开盘后复权 22 → 真实 10.00
    e = make_engine({"600000.SSE": bar("600000", Exchange.SSE, 22.0, 22.0, 10.0)}, {"600000.SSE": 20.0})
    _, up, down = e.limit_prices("600000.SSE", e.history_data[(DAY, "600000.SSE")])
    assert up == round_price(20.0 / 2.2 * 1.1) == 10.0
    order(e, "600000.SSE", Direction.LONG)
    e.cross_order()
    assert e.strategy.trades == []


def test_fill_at_open_with_slippage_and_fees() -> None:
    e = make_engine({"600000.SSE": bar("600000", Exchange.SSE, 10.0, 10.2, 10.2)}, {"600000.SSE": 10.0},
                    slippage=0.001)
    order(e, "600000.SSE", Direction.LONG, volume=1000, price=10.5)
    e.cross_order()
    t = e.strategy.trades[0]
    assert t.price == pytest.approx(10.01), "开盘价加滑点，不取委托价与开盘价中更有利的一个"
    amount = 10.01 * 1000
    # 佣金 10010 × 万2.5 = 2.5 元，不足 5 元按 5 元
    assert e.cash == pytest.approx(1_000_000 - amount - (5.0 + amount * 0.00001))


def test_stamp_tax_by_date() -> None:
    e = make_engine({}, {})
    assert e.fee(100_000, Direction.SHORT, date(2023, 8, 25)) == pytest.approx(25 + 1 + 100)
    assert e.fee(100_000, Direction.SHORT, date(2023, 8, 28)) == pytest.approx(25 + 1 + 50)
    assert e.fee(100_000, Direction.LONG, date(2023, 8, 25)) == pytest.approx(25 + 1)


def test_limit_pct_rules() -> None:
    assert limit_pct("600000.SSE", date(2026, 1, 5), is_st=True) == 0.05
    assert limit_pct("600000.SSE", date(2026, 7, 6), is_st=True) == 0.10
    assert limit_pct("300750.SZSE", date(2020, 8, 21), is_st=False) == 0.10
    assert limit_pct("300750.SZSE", date(2020, 8, 24), is_st=False) == 0.20


def test_on_open_orders_fill_at_same_day_open() -> None:
    """开盘回调里发的委托，当天按开盘价（含滑点）撮合；回调只看得到开盘价之前的信息"""
    e = make_engine({"600000.SSE": bar("600000", Exchange.SSE, 9.3, 9.5, 9.5)}, {"600000.SSE": 10.0})
    e.vt_symbols = ["600000.SSE"]
    e.bars = {}
    e.update_daily_close = lambda bars, dt: None
    seen = []

    def on_open(bars) -> None:
        seen.append(("open", len(e.strategy.trades)))
        order(e, "600000.SSE", Direction.SHORT, volume=100, price=8.82)

    e.strategy.on_open = on_open
    e.strategy.pos_data["600000.SSE"] = 100
    e.strategy.on_bars = lambda bars: seen.append(("bars", len(e.strategy.trades)))
    e.pre_closes = {}
    e.history_data[(DAY, "600000.SSE")] = bar("600000", Exchange.SSE, 9.3, 9.5, 9.5)
    e.bars["600000.SSE"] = bar("600000", Exchange.SSE, 10.0, 10.0, 10.0)   # 前一日，收盘 10
    e.new_bars(DAY)
    assert seen == [("open", 0), ("bars", 1)], "开盘回调在撮合之前，收盘回调在撮合之后"
    assert e.strategy.trades[0].price == pytest.approx(9.3 * 0.999)


def test_send_order_reports_to_strategy_at_once() -> None:
    """委托发出当刻就回报给策略（实盘柜台受理即推送），不能等到撮合"""
    e = make_engine({}, {})
    e.limit_order_count, e.limit_orders, e.priceticks = 0, {}, {"600000.SSE": 0.01}
    ids = e.send_order(e.strategy, "600000.SSE", Direction.SHORT, Offset.CLOSE, 10.0, 600)
    assert e.strategy.orders == [(ids[0], Status.SUBMITTING)]


def test_sell_more_than_held_is_rejected() -> None:
    """
    同一只股票当天两笔卖单（前一天收盘后的调仓卖单 + 开盘止损）：第一笔成交，第二笔超出持仓拒单

    不拦的话两笔都成交，多卖的部分成了永远不平的空头（2020-04-29 002042 实际发生过）
    """
    e = make_engine({"002042.SZSE": bar("002042", Exchange.SZSE, 10.0, 10.2, 10.2)}, {"002042.SZSE": 10.0})
    e.strategy.pos_data["002042.SZSE"] = 600
    order(e, "002042.SZSE", Direction.SHORT, volume=600)
    order(e, "002042.SZSE", Direction.SHORT, volume=600)
    e.cross_order()
    assert len(e.strategy.trades) == 1 and e.rejects["卖出超过持仓"] == 1
    assert e.strategy.pos_data["002042.SZSE"] == 0
