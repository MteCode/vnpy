"""
尾盘买、次日卖：决策不能用到 14:50 以后的数据，撮合要守 A 股规则

运行：
    pytest examples/alpha_research/ashare_overnight/test_overnight.py -q
"""

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ashare_multi_factor"))

from overnight_backtest import Settings, eligible, simulate, stats    # noqa: E402
from overnight_panel import FEATURES, day_rows                        # noqa: E402
from overnight_select import add_forward                              # noqa: E402

TIMES = ["09:30"] + [f"{m // 60:02d}:{m % 60:02d}" for m in list(range(9 * 60 + 31, 11 * 60 + 31)) + list(range(13 * 60 + 1, 15 * 60 + 1))]
D0, D1, D2 = date(2026, 3, 2), date(2026, 3, 3), date(2026, 3, 4)


def bars(day: date, base: float = 10.0) -> pl.DataFrame:
    """一天 241 根，价格逐根小幅变化"""
    rows = []
    for i, t in enumerate(TIMES):
        hh, mm = map(int, t.split(":"))
        px = base + 0.01 * ((i * 7) % 13) - 0.02 * (i % 3)
        rows.append((datetime(day.year, day.month, day.day, hh, mm), px, px + 0.02, px - 0.02, px + 0.01, 1000 + i * 3, (1000 + i * 3) * px, False))
    return pl.DataFrame(rows, schema=["datetime", "open", "high", "low", "close", "volume", "amount", "bad_ohlc"], orient="row")


def test_features_do_not_change_when_bars_after_decision_change() -> None:
    """截断测试：14:50 以后的 bar 全部改掉，特征必须完全不变"""
    df = bars(D0)
    late = pl.col("datetime").dt.strftime("%H:%M") > "14:50"
    changed = df.with_columns(*[pl.when(late).then(pl.col(c) * 1.5).otherwise(pl.col(c)).alias(c) for c in ("open", "high", "low", "close", "amount")],
                              pl.when(late).then(pl.col("volume") * 9).otherwise(pl.col("volume")).alias("volume"))
    a, b = day_rows(df), day_rows(changed)
    columns = [c for c in FEATURES if c in a.columns] + ["c_1450", "amt", "high", "low", "amt_last10"]
    assert a.select(columns).to_dicts() == b.select(columns).to_dicts()
    assert a["entry_px"][0] != b["entry_px"][0], "买入价是 14:51 的，应该跟着变"


def test_prices_come_from_the_first_print_after_each_time() -> None:
    df = bars(D0)
    row = day_rows(df).row(0, named=True)
    price = lambda t: df.filter(pl.col("datetime").dt.strftime("%H:%M") == t)["open"][0]    # noqa: E731
    assert row["entry_px"] == price("14:51") and row["x_0930"] == price("09:30") and row["x_1000"] == price("10:01") and row["x_1450"] == price("14:51")
    assert row["c_1450"] == df.filter(pl.col("datetime").dt.strftime("%H:%M") == "14:50")["close"][0]


def panel_row(symbol: str, day: date, entry: float = 10.0, exit_px: float | None = 10.0, adj: float = 1.0, up: float = 11.0, down: float = 9.0, **extra) -> dict:
    return {"vt_symbol": symbol, "date": day, "entry_px": entry, "up_limit": up, "down_limit": down, "adj_factor": adj, "c_1450": entry,
            "close_1500": entry, "x_0930": exit_px, **extra}


RANK_SCHEMA = {"date": pl.Date, "vt_symbol": pl.String, "rank": pl.Int64}


def run(rows: list[dict], picks: list[tuple], **settings):
    ranked = pl.DataFrame(picks, schema=RANK_SCHEMA, orient="row")
    return simulate(pl.DataFrame(rows), ranked, "x_0930", Settings(top_n=1, cash_ratio=1.0, slippage=0.0, **settings))


def test_t_plus_one_and_fees() -> None:
    """当天买的当天不卖；下一天按开盘价卖；佣金、过户费、印花税算对"""
    rows = [panel_row("A", D0, entry=10.0, exit_px=50.0), panel_row("A", D1, entry=10.0, exit_px=11.0)]
    res = run(rows, [(D0, "A", 1)], capital=100_000.0)
    assert [t[2] for t in res.trades] == ["买", "卖"] and res.trades[0][0] == D0 and res.trades[1][0] == D1
    shares = int(100_000 / 10.0 / 1.00025 / 100) * 100
    assert res.trades[1][3] == pytest.approx(shares * 11.0)
    sell_amount = shares * 11.0
    assert res.trades[1][4] == pytest.approx(sell_amount * (0.00025 + 0.00001 + 0.0005))


def test_limit_up_is_skipped_and_next_name_bought() -> None:
    rows = [panel_row("A", D0, entry=11.0, up=11.0), panel_row("B", D0, entry=10.0)]
    res = run(rows, [(D0, "A", 1), (D0, "B", 2)], capital=100_000.0)
    assert [t[1] for t in res.trades] == ["B"] and res.rejects["涨停买不到"] == 1


@pytest.mark.parametrize("case", ["跌停", "停牌"])
def test_unsellable_position_is_retried_next_day(case: str) -> None:
    middle = [panel_row("A", D1, exit_px=9.0, down=9.0)] if case == "跌停" else []
    rows = [panel_row("A", D0), *middle, panel_row("A", D2, exit_px=9.5), panel_row("Z", D1)]
    res = run(rows, [(D0, "A", 1)], capital=100_000.0)
    sells = [t for t in res.trades if t[2] == "卖"]
    assert [t[0] for t in sells] == [D2]
    assert res.rejects["跌停卖不掉" if case == "跌停" else "停牌卖不掉"] == 1


def test_ex_dividend_is_compensated_by_adjustment() -> None:
    """除权日价格腰斩、复权因子翻倍：卖出金额不变"""
    rows = [panel_row("A", D0, entry=10.0, adj=1.0), panel_row("A", D1, entry=5.0, exit_px=5.0, adj=2.0, up=5.5, down=4.5)]
    res = run(rows, [(D0, "A", 1)], capital=100_000.0)
    assert res.trades[1][3] == pytest.approx(res.trades[0][3])


def test_morning_sale_funds_the_afternoon_buy() -> None:
    rows = [panel_row("A", D0), panel_row("A", D1), panel_row("B", D1)]
    res = run(rows, [(D0, "A", 1), (D1, "B", 1)], capital=100_000.0)
    assert [(t[0], t[1], t[2]) for t in res.trades] == [(D0, "A", "买"), (D1, "A", "卖"), (D1, "B", "买")]


def test_eligible_filters() -> None:
    good = {"is_st": False, "list_days": 100, "bad_seen": False, "c_1450": 10.0, "up_limit": 11.0, "down_limit": 9.0, "amt": 1e8, "amt_last10": 1e7}
    bad = [{"is_st": True}, {"list_days": 30}, {"bad_seen": True}, {"c_1450": 11.0}, {"c_1450": 9.0}, {"c_1450": 1.5, "down_limit": 1.0}, {"amt": 1e6}, {"amt_last10": 1e5}]
    assert eligible(pl.DataFrame([good])).height == 1
    for change in bad:
        assert eligible(pl.DataFrame([{**good, **change}])).height == 0, change


def test_forward_return_adjusts_and_leaves_suspended_empty() -> None:
    def row(symbol: str, day: date, adj: float, x: float) -> dict:
        out = {"vt_symbol": symbol, "date": day, "adj_factor": adj, "entry_px": 10.0}
        out.update({c: x for c in ("x_0930", "x_0935", "x_1000", "x_1030", "x_1450")})
        return out

    rows = [row("A", D0, 1.0, 10.0), row("A", D1, 2.0, 5.5), row("B", D0, 1.0, 10.0), row("B", D2, 1.0, 12.0), row("C", D1, 1.0, 10.0), row("C", D2, 1.0, 10.0)]
    out = add_forward(pl.DataFrame(rows))
    get = lambda s, d: out.filter((pl.col("vt_symbol") == s) & (pl.col("date") == d))["g_x_0930"][0]    # noqa: E731
    assert get("A", D0) == pytest.approx(0.10), "5.5 × 2 / 10 - 1"
    assert get("B", D0) is None, "下一个交易日停牌"


def test_stats_on_a_known_curve() -> None:
    days = [date(2026, 1, 1) + timedelta(days=i) for i in range(3)]
    s = stats(pl.DataFrame({"date": days, "equity": [110.0, 99.0, 104.5]}), 100.0)
    assert s["total"] == pytest.approx(0.045) and s["max_dd"] == pytest.approx(-0.10) and s["days"] == 3
