"""
底仓做 T 的测试：规则没有未来数据、正 T / 倒 T 撮合、每天次数上限、反手、涨停买不回

运行：
    pytest examples/alpha_research/ashare_etf_intraday/test_etf_t.py -q
"""

import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from etf_data import daily_table                               # noqa: E402
from etf_engine import Costs                                   # noqa: E402
from etf_features import FEATURES, features                    # noqa: E402
from etf_rules import Bars, hm                                 # noqa: E402
from etf_t_engine import simulate_t                            # noqa: E402
from etf_t_rules import all_t_rules                            # noqa: E402
from test_etf_intraday import MINUTES, bars_of, synthetic      # noqa: E402

NO_COST = Costs(slip_ticks=0, commission=0, min_commission=0)


def none(n: int):
    return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.full(n, np.nan)


def run(b: Bars, long, short, costs=NO_COST, **kw):
    n = len(b)
    return simulate_t(b, long, short, np.ones(n, bool), np.full(n, 9.9), np.zeros(n), costs, **kw)


def test_t_rules_have_no_lookahead() -> None:
    df = synthetic(25)
    full = Bars.from_frame(df)
    for rule in all_t_rules():
        whole = rule.fn(full)
        for cut in (300, 611, 1000):
            part = rule.fn(Bars.from_frame(df.head(cut)))
            for side in (0, 1):
                for a, b in zip(whole[side], part[side]):
                    np.testing.assert_array_equal(a[:cut], b, err_msg=f"{rule.name} 截断在 {cut}")


def test_short_t_sells_first_and_buys_back() -> None:
    n = len(MINUTES)
    b = bars_of([(2.0 - 0.001 * i, 2.0 - 0.001 * i) for i in range(n)])
    enter = np.zeros(n, dtype=bool)
    enter[5] = True
    res = run(b, none(n), (enter, np.zeros(n, dtype=bool), np.full(n, np.nan)), Costs(slip_ticks=1, commission=0, min_commission=0))
    t = res.trades[0]
    fe = MINUTES.index(hm(14, 55))
    assert t.side == -1 and t.entry_minute == MINUTES[6] and t.exit_minute == hm(14, 55) and t.forced
    assert t.entry_px == pytest.approx(b.open[6] - 0.001), "先卖吃一跳"
    assert t.exit_px == pytest.approx(b.open[fe] + 0.001), "买回吃一跳"
    assert t.net == pytest.approx((t.entry_px - t.exit_px) / t.entry_px, rel=1e-3) and t.net > 0, "跌了倒 T 赚钱"
    assert t.gross == pytest.approx(-(b.open[fe] / b.open[6] - 1))


def test_max_trips_per_day_and_reverse() -> None:
    n = len(MINUTES)
    b = bars_of([(2.0, 2.0)] * (2 * n))
    every = np.ones(2 * n, dtype=bool)
    res = run(b, (every, np.zeros(2 * n, dtype=bool), np.full(2 * n, np.nan)), none(2 * n), max_hold=1, max_trips=2)
    days = [t.day for t in res.trades]
    assert days == [1, 1, 2, 2], "底仓 = 2 次的量，每天最多做 2 次"

    m = len(MINUTES)
    b = bars_of([(2.0, 2.0)] * m)
    up = np.zeros(m, dtype=bool)
    up[3] = True
    dn = np.zeros(m, dtype=bool)
    dn[8] = True
    long = (up, dn.copy(), np.full(m, np.nan))
    short = (dn, np.zeros(m, dtype=bool), np.full(m, np.nan))
    res = run(b, long, short)
    assert [(t.side, t.entry_minute, t.exit_minute) for t in res.trades] == [
        (1, MINUTES[4], MINUTES[9]), (-1, MINUTES[9], hm(14, 55))], "正 T 了结的同一根开盘反手倒 T"


def test_short_cannot_buy_back_at_limit_up() -> None:
    n = len(MINUTES)
    prices = [(2.0, 2.0)] * 10 + [(2.2, 2.2)] * (n - 10)
    b = bars_of(prices)
    enter = np.zeros(n, dtype=bool)
    enter[3] = True
    exit_ = np.zeros(n, dtype=bool)
    exit_[12] = True
    res = simulate_t(b, none(n), (enter, exit_, np.full(n, np.nan)), np.ones(n, bool), np.full(n, 2.2), np.full(n, 1.8), NO_COST)
    t = res.trades[0]
    assert t.stuck and t.exit_minute == MINUTES[-1], "开盘在涨停价买不回，收盘按收盘价记"

    res = simulate_t(b, (enter, np.zeros(n, dtype=bool), np.full(n, np.nan)), none(n), np.ones(n, bool),
                     np.full(n, 2.0), np.full(n, 1.8), NO_COST)
    assert not res.trades and res.rejected == 1, "正 T 开盘在涨停价买不到"


def test_short_stop() -> None:
    n = len(MINUTES)
    prices = [(2.0, 2.0)] * 10 + [(2.01, 2.02)] + [(2.02, 2.02)] * (n - 11)
    b = bars_of(prices)
    enter = np.zeros(n, dtype=bool)
    enter[3] = True
    stop = np.full(n, np.nan)
    stop[3] = 2.015
    res = run(b, none(n), (enter, np.zeros(n, dtype=bool), stop))
    assert res.trades[0].exit_minute == MINUTES[11], "倒 T 收盘涨过止损价，下一根开盘买回"


def test_features_xs_eligible_only_no_lookahead() -> None:
    bars = pl.concat([synthetic(30, seed=k).with_columns(pl.lit(vt).alias("vt_symbol")) for k, vt in enumerate("ABC")])
    groups = pl.DataFrame({"vt_symbol": ["A", "B", "C"], "group": ["broad", "broad", "sector"]})

    def daily_of(x: pl.DataFrame) -> pl.DataFrame:
        return daily_table(x).with_columns(((pl.col("date") >= date(2026, 1, 26)) & (pl.col("vt_symbol") != "B")).alias("eligible"))

    full = features(bars, daily_of(bars), groups, xs_eligible_only=True)
    cut = datetime(2026, 1, 29, 10, 30)
    pb = bars.filter(pl.col("datetime") <= cut)
    part = features(pb, daily_of(pb), groups, xs_eligible_only=True)
    a = full.filter(pl.col("datetime") <= cut).select("vt_symbol", "datetime", *FEATURES)
    assert a.equals(part.select("vt_symbol", "datetime", *FEATURES))
    row = full.filter((pl.col("vt_symbol") == "B") & (pl.col("datetime") == datetime(2026, 1, 28, 10, 0)))
    a_row = full.filter((pl.col("vt_symbol") == "A") & (pl.col("datetime") == datetime(2026, 1, 28, 10, 0)))
    assert row["g_r1"][0] == pytest.approx(a_row["r1"][0]), "B 不能做，同类平均只算 A"
