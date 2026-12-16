import numpy as np
import pandas as pd
from qh_universe import expiry, features, liquid, sessions
from qh_mine import daily_ic
from qh_universe_report import adjusted


def test_delivery_month():
    day = pd.Timestamp("2026-12-14")
    assert expiry("MA701", day) == 202701
    assert expiry("m2701", day) == 202701
    assert expiry("MA612", day) == 202612
    assert expiry("MA001", pd.Timestamp("2029-11-01")) == 203001


def test_signal_invariance_and_zhengzhou_hours():
    idx = pd.date_range("2026-10-12 09:05", periods=72, freq="5min")
    d = pd.DataFrame(
        dict(
            open=100,
            high=102,
            low=99,
            close=101,
            volume=600,
            oi=np.arange(len(idx)) + 5000,
        ),
        index=idx,
    )
    d = sessions(d, "MA", "ZF")
    assert len(d) == 45
    volume, signal = features(d, "MA", "ZF")
    assert volume.iloc[0] == 45 * 600
    assert len(signal) == 1
    d.iloc[12:] *= 2
    pd.testing.assert_frame_equal(signal, features(d, "MA", "ZF")[1])


def test_liquidity_uses_only_prior_days():
    days = pd.bdate_range("2026-09-01", periods=7)
    idx = (days + pd.Timedelta(minutes=610)).union(days + pd.Timedelta(minutes=895))
    d = pd.DataFrame(dict(volume=10), index=idx)
    d.loc[days[5] + pd.Timedelta(minutes=895), "volume"] = 0
    assert liquid(d, days).tolist() == [False] * 5 + [True, False]


def test_cross_sectional_rank_and_nulls():
    d = pd.DataFrame(
        dict(
            day=pd.Timestamp("2026-09-01"),
            symbol=list("ABCDEFGHIJ"),
            filled=True,
            target=np.arange(10),
            score=-np.arange(10),
            constant=1,
        )
    )
    ic = daily_ic(d, ["score", "constant"])
    np.testing.assert_allclose(ic.score, -1)
    assert ic.constant.isna().all()
    assert adjusted(ic).constant == 1
