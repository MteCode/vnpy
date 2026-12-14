import numpy as np
import pandas as pd
from qh_budget import simulate
from qh_wide import inputs, prior_choice


def test_budget_after_loss_and_stress():
    trades = np.array([[24000, -2000, 200], [23800, 100, 200], [25001, 500, 100]])
    taken, net, dd = simulate(trades, 50000)
    assert taken.tolist() == [True, True, False]
    assert net.sum() == -2300
    np.testing.assert_allclose(dd, -2300 / 50000)
    assert simulate(trades, 50000, 3)[0].tolist() == [True, False, False]


def test_selection_is_lagged_and_excludes_delivery():
    days = pd.date_range("2026-12-01", periods=2)
    v = {
        k: pd.Series(a, index=days)
        for k, a in {
            "rb2612": [9999, 9999],
            "rb2701": [4000, 1000],
            "rb2705": [1000, 6000],
        }.items()
    }
    assert list(prior_choice(v)) == [(days[1], "rb2701")]


def test_wide_features_invariant_to_later_prices():
    idx = pd.date_range("2026-11-02 09:35", periods=8, freq="5min")
    d = pd.DataFrame(
        dict(open=100, high=102, low=99, close=101, oi=np.arange(8) + 10, volume=1000),
        index=idx,
    )
    _, signals = inputs(d, "IF")
    assert signals.iloc[0].F016 > 0
    assert signals.iloc[0].F017 == 0
    d.loc[idx[-2] :, ["close", "high", "volume", "oi"]] = 505
    pd.testing.assert_frame_equal(signals, inputs(d, "IF")[1])


def test_missing_opening_minute():
    idx = pd.date_range("2026-11-02 09:35", periods=5, freq="5min")
    d = pd.DataFrame(
        dict(open=100, high=102, low=99, close=101, oi=1000, volume=500), index=idx
    )
    assert inputs(d, "IF")[1].empty
