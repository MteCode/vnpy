"""
创新高突破策略：指标不看未来、T 日信号 T+1 开盘成交、涨停买不到、ATR 止损满足 T+1

运行：
    pytest test_breakout_strategy.py -q
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from breakout_strategy import SPEC, Market, SymbolBars, add_indicators, run   # noqa: E402

DAYS = [date(2024, 1, 1) + timedelta(n) for n in range(6)]


def epoch(d: date) -> int:
    return (d - date(1970, 1, 1)).days


def market(open_: list[float], low: list[float], close: list[float], up: float = 99.0) -> Market:
    n = len(DAYS)
    cols = {
        "open": np.array(open_), "close": np.array(close), "open_hfq": np.array(open_), "low_hfq": np.array(low),
        "close_hfq": np.array(close), "up_limit": np.full(n, up), "down_limit": np.full(n, 1.0),
        "is_st": np.zeros(n, dtype=bool),
    }
    bars = {"A.SSE": SymbolBars(np.array([epoch(d) for d in DAYS]), cols)}
    return Market(DAYS, dict.fromkeys(DAYS, True), {DAYS[0]: [("A.SSE", 3.0, 50.0, 1.0, 0.03, 1e5, 0.05)]}, bars,
                  {"A.SSE": epoch(DAYS[-1])})


def test_indicators_ignore_future() -> None:
    base = pl.DataFrame({"vt_symbol": ["A"] * 30, "date": [date(2024, 1, 1) + timedelta(i) for i in range(30)],
                         "close_hfq": [10.0 + (i % 7) for i in range(30)], "volume": [100.0 + i for i in range(30)]})
    base = base.with_columns(pl.col("close_hfq").alias("high_hfq"), pl.col("close_hfq").alias("low_hfq"))
    changed = base.with_columns(pl.when(pl.col("date") > date(2024, 1, 20)).then(999.0)
                                .otherwise(pl.col("close_hfq")).alias("close_hfq"))
    cols = ["new_high", "ma5", "ma20", "vol_ratio", "rsi", "atr"]
    a = add_indicators(base).filter(pl.col("date") <= date(2024, 1, 20)).select(cols)
    b = add_indicators(changed).filter(pl.col("date") <= date(2024, 1, 20)).select(cols)
    assert a.equals(b)


def test_signal_day_close_then_next_open() -> None:
    m = market(open_=[10, 11, 11, 11, 11, 11], low=[10, 11, 11, 11, 11, 11], close=[10, 11, 11, 11, 11, 11])
    r = run(m, SPEC, 100_000)
    buy = [t for t in r.trades if t["side"] == "买"][0]
    assert buy["date"] == DAYS[1], "T 日收盘出信号，T+1 开盘买"
    assert buy["amount"] == pytest.approx(11 * 1.001 * 1800), "预算 2 万按开盘价加滑点取整手"


def test_open_at_limit_up_not_bought() -> None:
    m = market(open_=[10, 11, 11, 11, 11, 11], low=[10] * 6, close=[10, 11, 11, 11, 11, 11], up=11.0)
    assert not [t for t in run(m, SPEC, 100_000).trades if t["side"] == "买"]


def test_atr_stop_respects_t_plus_1_and_gap() -> None:
    # 买入日（第 2 天）最低价跌穿止损也不能卖；第 3 天低开在止损价之下，按开盘价成交
    # 买入价 11.011，ATR 1，止损价 9.011
    m = market(open_=[10, 11, 8.5, 9, 9, 9], low=[10, 8, 8, 9, 9, 9], close=[10, 9.5, 8.6, 9, 9, 9])
    sells = [t for t in run(m, SPEC, 100_000).trades if t["side"] == "卖"]
    assert sells[0]["date"] == DAYS[2] and sells[0]["reason"] == "ATR止损"
    assert sells[0]["ret"] == pytest.approx(8.5 * 0.999 / 11.011 - 1)


def test_delisted_position_is_closed() -> None:
    """持仓股数据中途结束（退市），按最后收盘价了结，不会一直挂在账上"""
    m = market(open_=[10, 11, 11, 11, 11, 11], low=[10, 11, 11, 11, 11, 11], close=[10, 11, 11, 11, 11, 11])
    b = m.bars["A.SSE"]
    m.bars["A.SSE"] = SymbolBars(b.days[:3], {k: v[:3] for k, v in b.cols.items()})
    m.last_day["A.SSE"] = int(b.days[2])
    sells = [t for t in run(m, SPEC, 100_000).trades if t["side"] == "卖"]
    assert sells and sells[0]["reason"] == "退市" and sells[0]["date"] == DAYS[3]


def test_market_exit_sells_all_next_open() -> None:
    """创业板指收在 20 日线下方当天收盘决定，次日开盘清仓"""
    m = market(open_=[10, 11, 11, 11, 11, 11], low=[10, 11, 11, 11, 11, 11], close=[10, 11, 11, 11, 11, 11])
    m.below = {DAYS[2]: 1}
    sells = [t for t in run(m, {**SPEC, "mkt_exit": 1}, 100_000).trades if t["side"] == "卖"]
    assert sells and sells[0]["reason"] == "大盘跌破20日线" and sells[0]["date"] == DAYS[3]
    assert not [t for t in run(m, SPEC, 100_000).trades if t["side"] == "卖"], "不开大盘退出时不卖"


def test_combo_rank_prefers_low_vol_big_cap_near_ma() -> None:
    from breakout_strategy import rank_combo
    good = ("G", 2.0, 60.0, 1.0, 0.02, 9e6, 0.03)
    bad = ("B", 2.0, 60.0, 1.0, 0.08, 1e5, 0.20)
    assert [c[0] for c in rank_combo([bad, good])] == ["G", "B"]
