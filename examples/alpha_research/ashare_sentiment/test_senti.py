"""
情绪龙头第二轮的测试：标记和信号不用未来数据、撮合符合 A 股规则

运行：
    pytest examples/alpha_research/ashare_sentiment/test_senti.py -q
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from senti_data import flags, market                                                    # noqa: E402
from senti_engine import Book, Costs, day_stats, run                                    # noqa: E402
from senti_minute import BARS, k_of                                                     # noqa: E402
from senti_rules import (first_break, hot_table, intraday_day, lhb_inst, next_open,     # noqa: E402
                         sector_leader, space_leader, yizi_open)

FREE = Costs(slippage=0, commission=0, transfer=0, stamp_old=0, stamp_new=0)


def weekdays(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def synthetic(n_stocks: int = 12, n_days: int = 420, seed: int = 0) -> pl.DataFrame:
    """随机日线：约 12% 的日子封涨停（容易连板），其中一部分是一字板；偶尔停牌一天"""
    rng = np.random.default_rng(seed)
    days = weekdays(date(2024, 1, 2), n_days)
    rows = []
    for s in range(n_stocks):
        pre, streak = 10.0 + s, False
        for d in days:
            if rng.random() < 0.02:
                continue
            up, down = round(pre * 1.1, 2), round(pre * 0.9, 2)
            if rng.random() < (0.5 if streak else 0.08):
                close, high = up, up
                low = up if rng.random() < 0.4 else round(pre * 1.02, 2)
                opn = up if low == up else round(pre * 1.03, 2)
                streak = True
            else:
                close = round(float(np.clip(pre * (1 + rng.normal(0, 0.03)), down, up - 0.01)), 2)
                opn = round(float(np.clip(pre * (1 + rng.normal(0, 0.01)), down, up - 0.01)), 2)
                high = up if rng.random() < 0.05 else max(opn, close)
                low = min(opn, close)
                streak = False
            rows.append((f"{s:06d}.SZSE", d, opn, high, low, close, pre, float(rng.integers(1, 100)) * 1e6, 1.0, up, down,
                         "szse_main", "测试", 1000, False, f"L{s % 3}"))
            pre = close
    return pl.DataFrame(rows, schema=["vt_symbol", "date", "open", "high", "low", "close", "pre_close", "amount", "adj_factor",
                                      "up_limit", "down_limit", "board", "name", "list_days", "is_st", "l2"], orient="row")


def test_flags_and_market_have_no_lookahead() -> None:
    raw = synthetic()
    full = flags(raw)
    assert full["lb"].max() >= 3 and full["yz"].max() >= 2, "样本里要有连板和连续一字板"
    mkt = market(full)
    assert mkt["hot"].any() and mkt["cold"].any()
    for cut in (date(2024, 9, 10), date(2025, 3, 3)):
        part = flags(raw.filter(pl.col("date") <= cut))
        assert part.equals(full.filter(pl.col("date") <= cut)), f"标记在 {cut} 截断后变了"
        assert market(part).equals(mkt.filter(pl.col("date") <= cut)), f"市场情绪在 {cut} 截断后变了"


def test_board_count() -> None:
    days = weekdays(date(2025, 1, 6), 6)
    closes = [10.0, 11.0, 12.1, 13.31, 13.0, 14.3]          # 三连板、断板、再涨停
    rows, pre = [], 9.5
    for d, c in zip(days, closes, strict=True):
        up = round(pre * 1.1, 2)
        low = up if d == days[1] else pre
        rows.append(("000001.SZSE", d, pre if low != up else up, max(c, pre), low, c, pre, 1e8, 1.0, up, round(pre * 0.9, 2),
                     "szse_main", "测试", 1000, False, "L0"))
        pre = c
    f = flags(pl.DataFrame(rows, schema=["vt_symbol", "date", "open", "high", "low", "close", "pre_close", "amount", "adj_factor",
                                         "up_limit", "down_limit", "board", "name", "list_days", "is_st", "l2"], orient="row"))
    assert f["zt"].to_list() == [False, True, True, True, False, True]
    assert f["lb"].to_list() == [0, 1, 2, 3, 0, 1]
    assert f["lb_prev"].to_list() == [0, 0, 1, 2, 3, 0]
    assert f["yz"].to_list() == [0, 1, 0, 0, 0, 0]
    assert first_break(f, 3)["date"].to_list() == [days[4]], "三连板后第一天没封住"


def test_daily_signals_have_no_lookahead() -> None:
    panel = flags(synthetic(n_stocks=20, seed=3))
    inst = panel.filter(pl.col("zt")).select("vt_symbol", "date", (pl.col("amount") - 5e7).alias("inst_net"))
    rules = {"首阴": lambda p: first_break(p, 2), "一字开板": yizi_open, "空间龙头": space_leader, "板块龙头": sector_leader,
             "龙虎榜机构": lambda p: lhb_inst(p, inst)}
    cut = date(2025, 2, 14)
    part = panel.filter(pl.col("date") <= cut)
    for name, fn in rules.items():
        whole = fn(panel)
        assert whole.height > 5, name
        assert fn(part).sort("date", "vt_symbol").equals(whole.filter(pl.col("date") <= cut).sort("date", "vt_symbol")), name
        a = next_open(panel, whole).filter(pl.col("date") <= cut).sort("date", "vt_symbol")
        assert next_open(part, fn(part)).sort("date", "vt_symbol").equals(a), f"{name} 的买入"


def test_next_open_skips_limit_open_and_suspension() -> None:
    days = weekdays(date(2025, 1, 6), 3)
    schema = ["vt_symbol", "date", "open", "up_limit"]
    panel = pl.DataFrame([("A", days[0], 10.0, 11.0), ("A", days[1], 11.0, 11.0), ("B", days[0], 10.0, 11.0),
                          ("B", days[2], 10.5, 11.0), ("C", days[0], 10.0, 11.0), ("C", days[1], 10.2, 11.0)], schema=schema, orient="row")
    sig = pl.DataFrame({"vt_symbol": ["A", "B", "C"], "date": [days[0]] * 3})
    e = next_open(panel, sig)
    assert e.select("vt_symbol", "date", "px").rows() == [("C", days[1], 10.2)], "A 开盘就在涨停价、B 第二天停牌，都买不到"


def book_of(rows: list[tuple]) -> Book:
    """rows：(日期, 开, 收, 涨停价, 跌停价, 复权因子)"""
    return Book(pl.DataFrame([("A", *r) for r in rows], schema=["vt_symbol", "date", "open", "close", "up_limit", "down_limit",
                                                                "adj_factor"], orient="row"))


def one(book: Book, day: date, px: float, mode: str, costs: Costs = FREE) -> dict:
    return run(book, pl.DataFrame({"vt_symbol": ["A"], "date": [day], "px": [px]}), mode, costs).row(0, named=True)


def test_engine_exits() -> None:
    d = weekdays(date(2025, 1, 6), 6)
    book = book_of([(d[0], 10.0, 11.0, 11.0, 9.0, 1.0), (d[1], 11.5, 12.1, 12.1, 9.9, 1.0), (d[2], 12.5, 12.0, 13.31, 10.89, 1.0),
                    (d[3], 11.8, 11.5, 13.2, 10.8, 1.0), (d[4], 11.0, 11.2, 12.65, 10.35, 1.0), (d[5], 11.3, 11.4, 12.32, 10.08, 1.0)])
    r = one(book, d[0], 10.0, "x")
    assert r["exit_date"] == d[1] and r["net"] == pytest.approx(0.15), "下一天开盘卖"
    r = one(book, d[0], 10.0, "z")
    assert r["exit_date"] == d[1] and r["net"] == pytest.approx(0.21), "下一天收盘卖"
    r = one(book, d[0], 10.0, "y")
    assert r["exit_date"] == d[3] and r["net"] == pytest.approx(0.18), "连着封了两天，第三天没封住，第四天开盘卖"
    r = one(book, d[2], 12.5, "y")
    assert r["exit_date"] == d[3], "买入当天没封板，和 x 一样"
    assert run(book, pl.DataFrame({"vt_symbol": ["A"], "date": [d[5]], "px": [11.3]}), "x", FREE).is_empty(), "还没到卖出日"


def test_engine_limit_down_dividend_and_costs() -> None:
    d = weekdays(date(2025, 1, 6), 4)
    book = book_of([(d[0], 10.0, 10.0, 11.0, 9.0, 1.0), (d[1], 9.0, 9.0, 11.0, 9.0, 1.0), (d[2], 8.1, 8.5, 9.9, 8.1, 1.0),
                    (d[3], 8.6, 8.6, 9.35, 7.65, 1.0)])
    r = one(book, d[0], 10.0, "x")
    assert r["exit_date"] == d[2] and r["delayed"] and r["net"] == pytest.approx(-0.15), "全天跌停顺延；次日开盘跌停、收盘打开按收盘价"

    book = book_of([(d[0], 10.0, 10.0, 11.0, 9.0, 1.0), (d[1], 9.0, 9.0, 9.9, 8.1, 1.25)])
    assert one(book, d[0], 10.0, "x")["net"] == pytest.approx(9.0 * 1.25 / 10.0 - 1), "除权按复权因子折算"

    book = book_of([(d[0], 10.0, 10.0, 10.005, 9.0, 1.0), (d[1], 10.0, 10.0, 11.0, 9.0, 1.0)])
    c = Costs()
    r = one(book, d[0], 10.0, "x", c)
    paid = 10.005 * (1 + c.commission + c.transfer)
    got = 10.0 * (1 - c.slippage) * (1 - c.commission - c.transfer - c.stamp_new)
    assert r["net"] == pytest.approx(got / paid - 1), "买入价加滑点但不超过涨停价；卖出扣滑点、佣金、过户费、印花税"
    assert r["gross"] == pytest.approx(0.0)
    assert Costs().stamp(date(2023, 8, 25)) == 0.001 and Costs().stamp(date(2023, 8, 28)) == 0.0005


def test_day_stats_clusters_by_day() -> None:
    d = weekdays(date(2025, 1, 6), 2)
    t = pl.DataFrame({"date": [d[0], d[0], d[1]], "net": [0.02, 0.04, 0.01], "gross": [0.02, 0.04, 0.01]})
    s = day_stats(t, "month")
    assert s["trades"] == 3 and s["days"] == 2 and s["net_bp"] == pytest.approx(200.0)


# ----------------------------------------------------------------------
# 盘中
# ----------------------------------------------------------------------
def flat_day(n: int, pre: float = 10.0):
    """n 只股票全天平盘：开、收、成交额，前收、涨停价"""
    close = np.full((n, BARS), pre, dtype=np.float32)
    return close.copy(), close, np.full((n, BARS), 1e5, dtype=np.float32), np.full(n, pre), np.full(n, round(pre * 1.1, 2))


def test_intraday_ignition_picks_follower_and_core() -> None:
    n = 6
    opn, close, amount, pre, up = flat_day(n)
    ind = np.array([0, 0, 0, 0, 0, 1], dtype=np.int32)
    elig = np.ones(n, dtype=bool)
    k1, k2 = k_of(9, 40), k_of(10, 5)
    close[0, k1:] = 11.0                    # 0 号 09:40 封板
    close[1, k2:] = 11.0                    # 1 号 10:05 封板 -> 行业 0 点火（K=2）
    close[2, :] = 10.5                      # 2 号涨 5%，跟风最强
    close[3, :] = 10.1                      # 3 号涨 1%，成交额最大 -> 中军
    amount[3, :] = 9e5
    close[4, :] = 9.9                       # 4 号是跌的
    opn[2, k2 + 1], opn[3, k2 + 1] = 10.55, 10.12
    prev_zt = np.array([False, False, False, False, False, True])
    out = intraday_day(opn, close, amount, pre, up, elig, ind, prev_zt)
    got = {(r[0], r[1]): r[2:5] for r in out}
    assert got[("跟风最强", 2)] == (2, k2, pytest.approx(10.55))
    assert got[("中军", 2)] == (3, k2, pytest.approx(10.12))
    assert ("跟风最强", 3) not in got, "只有 2 只封板，K=3 不点火"
    assert not out[0][5], "昨天涨停的 5 号此刻平盘，盘中情绪不算正"

    opn[2, k2 + 1] = 11.0                   # 下一分钟开盘就在涨停价，买不到
    got = {(r[0], r[1]) for r in intraday_day(opn, close, amount, pre, up, elig, ind, prev_zt)}
    assert ("跟风最强", 2) not in got and ("中军", 2) in got

    elig[1] = False                         # 1 号是 ST：不算封板数，行业不点火
    assert not [r for r in intraday_day(opn, close, amount, pre, up, elig, ind, prev_zt) if r[0] != "半路"]


def test_intraday_half_way() -> None:
    n = 4
    opn, close, amount, pre, up = flat_day(n)
    ind = np.zeros(n, dtype=np.int32)
    elig = np.ones(n, dtype=bool)
    k0, k1 = k_of(9, 45), k_of(10, 30)
    close[0, k0:] = 11.0                    # 0 号先封板
    close[1, k1:] = 10.7                    # 1 号 10:30 第一次到 +7%
    close[2, 5:] = 10.7                     # 2 号 09:35 就到 +7%，那时行业里还没有封板的 -> 不做
    opn[1, k1 + 1] = 10.72
    out = [r for r in intraday_day(opn, close, amount, pre, up, elig, ind, np.zeros(n, dtype=bool)) if r[0] == "半路"]
    assert [(r[2], r[3], r[4]) for r in out] == [(1, k1, pytest.approx(10.72))]

    late = k_of(14, 31)
    opn, close, amount, pre, up = flat_day(n)
    close[0, :] = 11.0
    close[1, late:] = 10.7
    assert not intraday_day(opn, close, amount, pre, up, elig, ind, np.zeros(n, dtype=bool)), "14:30 以后不开新仓"


def test_intraday_has_no_lookahead() -> None:
    rng = np.random.default_rng(7)
    n = 60
    pre = rng.uniform(5, 30, n).round(2)
    up = (pre * 1.1).round(2)
    steps = rng.normal(0.0004, 0.004, (n, BARS)).cumsum(axis=1)
    close = np.minimum(pre[:, None] * (1 + steps), up[:, None]).round(2).astype(np.float32)
    close[rng.random((n, BARS)) < 0.01] = np.nan
    opn = np.roll(close, 1, axis=1)
    opn[:, 0] = pre
    amount = rng.uniform(1e4, 1e6, (n, BARS)).astype(np.float32)
    ind = rng.integers(0, 4, n).astype(np.int32)
    elig = rng.random(n) > 0.1
    prev_zt = rng.random(n) < 0.2
    whole = intraday_day(opn, close, amount, pre, up, elig, ind, prev_zt)
    assert len(whole) >= 5, "随机样本里要有信号"
    for cut in (40, 120, 200):
        o2, c2, a2 = opn.copy(), close.copy(), amount.copy()
        c2[:, cut + 1:] = up[:, None]
        a2[:, cut + 1:] = 9e9
        o2[:, cut + 2:] = 1.0
        part = intraday_day(o2, c2, a2, pre, up, elig, ind, prev_zt)
        assert [r for r in part if r[3] <= cut] == [r for r in whole if r[3] <= cut], f"改掉第 {cut} 分钟以后的 K 线，之前的信号变了"


# ----------------------------------------------------------------------
# 人气榜
# ----------------------------------------------------------------------
def test_hot_table_uses_previous_calendar_day() -> None:
    mon = date(2025, 11, 17)
    panel = pl.DataFrame({"vt_symbol": ["A", "A"], "date": [mon, mon + timedelta(days=1)], "open": [10.0, 10.2],
                          "up_limit": [11.0, 11.2], "eligible": [True, True], "zt_prev": [False, True]})
    rank = pl.DataFrame({"vt_symbol": ["A"] * 4, "date": [mon - timedelta(days=2), mon - timedelta(days=1), mon, mon + timedelta(days=1)],
                         "rank": [300, 5, 1, 2]})
    t = hot_table(panel, rank).sort("date")
    assert t["r1"].to_list() == [5, 1], "周一用周日的排名，周二用周一的；当天的排名不能用"
    assert t["r2"].to_list() == [300, 5]
