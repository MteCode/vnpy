import numpy as np
import pandas as pd
from qh_windows import window_data, TIMES, gates
from qh_robust import consensus
from qh_spread import snapshot, settle
from types import SimpleNamespace


def sample():
    days = pd.bdate_range("2026-07-01", periods=12)
    mins = [*range(545, 620, 5), *range(635, 695, 5), *range(815, 905, 5)]
    idx = pd.DatetimeIndex(
        [day + pd.Timedelta(minutes=i) for day in days for i in mins]
    )
    d = pd.DataFrame(
        dict(
            open=100,
            close=101,
            low=99,
            high=102,
            volume=200,
            oi=np.arange(len(idx)) + 10000,
        ),
        index=idx,
    )
    return days, d


def test_windows_use_completed_bars_only():
    days, d = sample()
    for minute in TIMES:
        orig = window_data(d, minute, days)
        changed = d.copy()
        changed.loc[changed.index > days[-1] + pd.Timedelta(minutes=minute)] *= 2
        check = window_data(changed, minute, days)
        keep = orig.columns.difference(["open_px", "end_px", "filled", "target"])
        pd.testing.assert_frame_equal(orig[keep], check[keep])
        assert orig.open_px.iloc[-1] != check.open_px.iloc[-1]


def test_pair_eligibility_is_lagged():
    days, d = sample()
    a = snapshot(d, days)
    d.loc[days[-1] + pd.Timedelta(minutes=610), "volume"] = 0
    b = snapshot(d, days)
    assert a.eligible.iloc[-1] and b.eligible.iloc[-1]
    pd.testing.assert_frame_equal(a.drop(columns="future"), b.drop(columns="future"))
    assert pd.isna(b.future.iloc[-1])


def test_one_leg_is_recorded():
    def fill(sym, *args):
        if sym == "b":
            return None
        return (0, 100, 1, 101, "time")

    row = SimpleNamespace(
        day=1, market="DF", near="a", far="b", impact1=0, impact2=0, unit=10, tick=1
    )
    legs = settle(row, 1, fill, False)
    assert len(legs) == 1 and legs[0]["gross"] == 10 and legs[0]["cost"] > 20


def test_two_model_agreement():
    a = pd.Series([1, -5, 5, 2])
    b = pd.Series([2, -2, -1, 0])
    np.testing.assert_allclose(consensus(a, b), [1, -2, 0, 0])


def test_window_gate_rejects_concentration():
    common = dict(period="test", minute=670, method="tree")
    p = pd.DataFrame(
        [
            {
                **common,
                "capital": 50000,
                "n": 16,
                "products": 6,
                "dd": -8,
                "ret": 2,
                "mult": m,
                "delay": delay,
            }
            for m, delay in [(1, False), (2, False), (3, False), (1, True)]
        ]
    )
    omit = pd.DataFrame([{**common, "ret": 1}, {**common, "ret": -1}])
    assert not gates(p, omit).pass_gate.iloc[0]
    assert gates(p, omit.iloc[:1]).pass_gate.iloc[0]
