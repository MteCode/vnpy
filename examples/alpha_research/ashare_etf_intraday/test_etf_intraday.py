"""
ETF 日内研究的测试：截断测试（没有未来函数）、撮合规则、缠论分型

运行：
    pytest examples/alpha_research/ashare_etf_intraday/test_etf_intraday.py -q
"""

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from chan import chan_signals                                  # noqa: E402
from etf_data import daily_table                               # noqa: E402
from etf_engine import Costs, simulate                         # noqa: E402
from etf_rules import Bars, all_rules, hm                      # noqa: E402

MINUTES = [hm(9, 35) + 5 * k for k in range(24)] + [hm(13, 5) + 5 * k for k in range(24)]


def synthetic(days: int = 30, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    price = 2.0
    d0 = date(2026, 1, 5)
    for d in range(days):
        day = d0 + timedelta(days=d)
        for m in MINUTES:
            o = price
            price = max(0.5, price * (1 + rng.normal(0, 0.003)))
            h, lo = max(o, price) * (1 + abs(rng.normal(0, 0.001))), min(o, price) * (1 - abs(rng.normal(0, 0.001)))
            rows.append((datetime(day.year, day.month, day.day, m // 60, m % 60), round(o, 3), round(h, 3), round(lo, 3),
                         round(price, 3), int(rng.integers(100, 1000)), 0.0))
    df = pl.DataFrame(rows, schema=["datetime", "open", "high", "low", "close", "volume", "amount"], orient="row")
    return df.with_columns((pl.col("close") * pl.col("volume") * 100).alias("amount"), pl.col("datetime").dt.date().alias("date"))


def test_rules_have_no_lookahead() -> None:
    """只给到第 T 根算的信号，与给全部数据算的在 <= T 上逐根一致"""
    df = synthetic(25)
    full = Bars.from_frame(df)
    for rule in all_rules():
        whole = rule.fn(full)
        for cut in (300, 611, 1000):
            part = rule.fn(Bars.from_frame(df.head(cut)))
            for a, b in zip(whole, part):
                np.testing.assert_array_equal(a[:cut], b, err_msg=f"{rule.name} 截断在 {cut}")


def test_chan_fractal_confirmed_by_next_bar() -> None:
    high = np.array([1, 2, 3, 2.5, 2, 1.5, 1, 1.2, 1.4, 1.6, 1.8, 2.0, 1.9])
    low = high - 0.5
    sig = chan_signals(high, low, high)
    assert sig.top_fractal.nonzero()[0].tolist() == [3, 12], "顶在第 2 根，第 3 根出现时确认；第 11 根的顶在第 12 根确认"
    assert sig.bottom_fractal.nonzero()[0].tolist() == [7]
    assert sig.top_point.nonzero()[0].tolist() == [12], "第一个分型前面没有笔，不算向上笔成立"
    assert [p.kind for p in sig.points] == ["top", "bottom", "top"], "顶底之间隔 4 根以上合并 K 线，各成一笔"


def test_chan_inclusion_merges() -> None:
    """被包含的 K 线合并，不产生分型"""
    high = np.array([1.0, 2.0, 1.8, 1.9, 1.5, 1.2])
    low = np.array([0.5, 1.0, 1.2, 1.3, 0.9, 0.8])
    sig = chan_signals(high, low, high)
    assert sig.top_fractal.nonzero()[0].tolist() == [4], "第 2、3 根被第 1 根包含，顶分型在第 4 根确认"


def bars_of(prices: list[tuple[float, float]], days: int = 1) -> Bars:
    """prices：每根 (open, close)，按 MINUTES 排；多天顺排"""
    rows = []
    for k, (o, c) in enumerate(prices):
        d, m = divmod(k, len(MINUTES))
        dt = datetime(2026, 1, 5 + d, MINUTES[m] // 60, MINUTES[m] % 60)
        rows.append((dt, o, max(o, c), min(o, c), c, 100, o * 1e4))
    df = pl.DataFrame(rows, schema=["datetime", "open", "high", "low", "close", "volume", "amount"], orient="row")
    return Bars.from_frame(df.with_columns(pl.col("datetime").dt.date().alias("date")))


def test_engine_next_open_and_forced_exit() -> None:
    n = len(MINUTES)
    b = bars_of([(2.0 + 0.001 * i, 2.0 + 0.001 * i) for i in range(n)])
    enter = np.zeros(n, dtype=bool)
    enter[5] = True
    sig = (enter, np.zeros(n, dtype=bool), np.full(n, np.nan))
    res = simulate(b, sig, np.ones(n, bool), np.full(n, 9.9), np.zeros(n), Costs(slip_ticks=1, commission=0, min_commission=0))
    t = res.trades[0]
    assert t.entry_minute == MINUTES[6] and t.entry_px == pytest.approx(2.006 + 0.001)
    assert t.exit_minute == hm(14, 55) and t.forced
    assert t.exit_px == pytest.approx(b.open[MINUTES.index(hm(14, 55))] - 0.001)
    assert t.gross == pytest.approx(b.open[MINUTES.index(hm(14, 55))] / 2.006 - 1)


def test_engine_limits_stop_and_no_carry() -> None:
    n = len(MINUTES)
    b = bars_of([(2.0, 2.0)] * n)
    enter = np.zeros(n, dtype=bool)
    enter[3] = True
    sig = (enter, np.zeros(n, dtype=bool), np.full(n, np.nan))
    up = np.full(n, 2.0)
    res = simulate(b, sig, np.ones(n, bool), up, np.zeros(n), Costs())
    assert not res.trades and res.rejected_up_limit == 1, "开盘价在涨停价买不到"

    prices = [(2.0, 2.0)] * 10 + [(1.98, 1.97)] + [(1.97, 1.97)] * (n - 11)
    b = bars_of(prices)
    stop = np.full(n, np.nan)
    stop[3] = 1.99
    res = simulate(b, (enter, np.zeros(n, dtype=bool), stop), np.ones(n, bool), np.full(n, 9.9), np.zeros(n), Costs(slip_ticks=0))
    assert res.trades[0].exit_minute == MINUTES[11], "收盘跌破止损价，下一根开盘卖"

    late = np.zeros(n, dtype=bool)
    late[MINUTES.index(hm(14, 45))] = True
    res = simulate(b, (late, np.zeros(n, dtype=bool), np.full(n, np.nan)), np.ones(n, bool), np.full(n, 9.9), np.zeros(n), Costs())
    assert not res.trades, "14:40 以后的信号不开仓"

    two = bars_of([(2.0, 2.0)] * (2 * n))
    e2 = np.zeros(2 * n, dtype=bool)
    e2[n - 1] = True
    res = simulate(two, (e2, np.zeros(2 * n, dtype=bool), np.full(2 * n, np.nan)), np.ones(2 * n, bool), np.full(2 * n, 9.9), np.zeros(2 * n), Costs())
    assert not res.trades, "当天最后一根的信号不能拿到第二天开盘成交"


def test_daily_table_uses_only_past() -> None:
    df = synthetic(30).with_columns(pl.lit("X").alias("vt_symbol"))
    a = daily_table(df)
    b = daily_table(df.filter(pl.col("date") <= date(2026, 1, 28)))
    cols = ["eligible", "amount20", "range20", "up_limit", "pre_close"]
    assert a.filter(pl.col("date") <= date(2026, 1, 28)).select(cols).equals(b.select(cols))
    first = a.filter(pl.col("amount20").is_not_null())["date"].min()
    assert first == date(2026, 1, 5) + timedelta(days=20), "前 20 天的均值从第 21 天起才有"
