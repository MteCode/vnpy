"""Deterministic tests of the bar engine, risk controls and training inputs."""

import pandas as pd
import numpy as np
from qh_robust import add_regime, replay, Rule, simulate, REGIME
from vnpy.trader.object import BarData
from vnpy.trader.constant import Exchange, Interval


def sample(t, price, volume=50):
    return BarData(
        symbol="m2701",
        exchange=Exchange.DCE,
        interval=Interval.MINUTE,
        gateway_name="QH",
        datetime=pd.Timestamp("2026-12-01 " + t).to_pydatetime(),
        open_price=price,
        close_price=price,
        high_price=price,
        low_price=price,
        volume=volume,
    )


def test_stop_fills_only_after_breach_and_nonzero_volume():
    bars = [
        sample("10:05", 100),
        sample("10:10", 100),
        sample("10:15", 96),
        sample("10:20", 95, 0),
        sample("10:25", 94),
        sample("14:50", 102),
        sample("14:55", 103),
    ]
    early = replay(bars, "DF", "m2701", 10, 1, 1, "stop", 3, False)
    assert early[3:] == (94, "stop")
    assert early[2].minute == 25
    assert replay(bars, "DF", "m2701", 10, 1, 1, "time", 3, False)[3:] == (103, "time")


def test_short_trailing_uses_completed_bars():
    bars = [
        sample("10:05", 100),
        sample("10:10", 100),
        sample("10:15", 95),
        sample("10:20", 99),
        sample("10:25", 101),
        sample("14:50", 101),
        sample("14:55", 100),
    ]
    assert replay(bars, "DF", "m2701", 10, 1, -1, "trail", 3, False)[3:] == (
        101,
        "trail",
    )
    assert replay(bars, "DF", "m2701", 10, 1, -1, "stop", 3, False)[3:] == (100, "time")
    # The 5% gap moves outside the sell limit. A smaller gap can fill.
    assert replay(bars, "DF", "m2701", 10, 1, -1, "time", 3, True) is None
    bars[2] = sample("10:15", 98)
    assert replay(bars, "DF", "m2701", 10, 1, -1, "time", 3, True)[1] == 98


def test_zero_volume_skips_entry():
    bars = [
        sample("10:05", 100),
        sample("10:10", 100, 0),
        sample("14:50", 102),
        sample("14:55", 103),
    ]
    assert replay(bars, "DF", "m2701", 10, 1, 1, "time", 3, False) is None


def test_past_regimes_do_not_change():
    days = pd.bdate_range("2026-06-01", periods=20)
    x = pd.DataFrame(
        dict(
            day=days,
            symbol="m2701",
            prev_range=np.arange(20),
            session_risk_5=np.arange(20),
            adv=np.arange(20),
            session_ratio_10=1,
            prev_intraday=0,
            target=10,
        )
    )
    a = add_regime(x)
    x.loc[18:, "adv"] = 100
    x["target"] = -1
    b = add_regime(x)
    pd.testing.assert_frame_equal(a.iloc[:18][REGIME], b.iloc[:18][REGIME])
    assert a.iloc[10].liquidity_z == (10 - 4.5) / np.arange(10).std(ddof=1)


def test_ten_session_limit_includes_idle_days():
    days = pd.bdate_range("2026-07-01", periods=11)
    g = pd.DataFrame(
        [
            dict(
                product="m",
                core=1,
                sector="oils",
                symbol="m2701",
                unit=10,
                tick=1,
                market="DF",
                entry=100,
                exit=104,
                order_price=100,
                impact_bp=0,
                margin=150,
                session_risk_10=0.02,
            )
        ]
    )

    def fake(sym, market, day, *args):
        return day, 100, day, 104, "time"

    _, _, trades = simulate(
        days,
        {k: tuple(g.itertuples()) for k in days},
        Rule("limit", cap=True),
        50000,
        1,
        fake,
    )
    assert trades.day.tolist() == list(days[[0, 1, 10]])
