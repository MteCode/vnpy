"""Real vn.py portfolio callbacks on a tiny independent two-day fixture."""

from datetime import datetime

import pandas as pd
import pytest
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData

from qh_portfolio.replay import Universe, replay


def fixture():
    history, rows, sizes, ticks = {}, [], {}, {}
    for day in ["2026-12-01", "2026-12-02"]:
        for symbol, sector, score in [
            ("m2701", "a", 50),
            ("b2701", "a", 45),
            ("y2701", "b", -40),
        ]:
            vt = symbol + ".DCE"
            sizes[vt] = 10
            ticks[vt] = 1
            rows.append(
                dict(
                    day=pd.Timestamp(day),
                    symbol=symbol,
                    vt=vt,
                    product=symbol[0],
                    sector=sector,
                    core=score,
                    cost_bp=12,
                    impact_bp=1,
                    margin=1500,
                )
            )
            for t, p in [
                ("10:05", 1000),
                ("10:10", 1001),
                ("14:50", 1005),
                ("14:55", 1006),
            ]:
                dt = datetime.fromisoformat(day + " " + t)
                history[dt, vt] = BarData(
                    symbol=symbol,
                    exchange=Exchange.DCE,
                    gateway_name="QH",
                    interval=Interval.MINUTE,
                    datetime=dt,
                    open_price=p,
                    high_price=p,
                    low_price=p,
                    close_price=p,
                    volume=5,
                )
    return Universe(
        pd.DataFrame(rows), history, {dt for dt, _ in history}, sizes, ticks
    )


def test_two_sectors_shared_budget_and_settlement():
    # Both contracts fit on day 1. Net costs reduce day 2's available margin.
    engine, daily, stats = replay(fixture(), capital=6000)
    assert stats["max_positions"] == 2
    assert daily.trade_count.tolist() == [4, 2]
    assert daily.margin_estimate.tolist() == [3000, 1500]
    assert daily.net_pnl.iloc[0] == pytest.approx(-2 * (20 + 2007 * 10 * 0.0002))
    assert stats["max_ddpercent"] == pytest.approx(100 * daily.net_pnl.iloc[0] / 6000)
    assert {t.symbol for t in engine.trades.values()} == {"m2701", "y2701"}
    assert [t.datetime.minute for t in engine.trades.values()] == [
        10,
        10,
        55,
        55,
        10,
        55,
    ]
    assert not any(engine.strategy.pos_data.values())


def test_no_fills_on_stale_or_empty_bars():
    data = fixture()
    dt = datetime(2026, 12, 1, 10, 10)
    del data.history[dt, "m2701.DCE"]
    data.history[dt, "y2701.DCE"].volume = 0
    engine, daily, _ = replay(data)
    assert daily.trade_count.tolist() == [0, 4]
    assert len(engine.get_all_orders()) == 6


def test_flat_portfolio_has_daily_curve():
    _, daily, stats = replay(fixture(), capital=1000)
    assert stats["total_trade_count"] == 0
    assert daily.nav.tolist() == [1, 1]


def test_unclosed_session_rejected_before_next_day():
    data = fixture()
    data.history[datetime(2026, 12, 1, 14, 55), "m2701.DCE"].volume = 0
    with pytest.raises(RuntimeError, match="提前终止"):
        replay(data)
