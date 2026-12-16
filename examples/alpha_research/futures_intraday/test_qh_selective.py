import numpy as np
import pandas as pd
from qh_selective import context, rank, orders, simulate, relative


def test_features_no_data_after_order():
    days = pd.bdate_range("2026-03-02", periods=25)
    idx = pd.DatetimeIndex(
        [d + pd.Timedelta(minutes=t) for d in days for t in (600, 605, 610, 895)]
    )
    bars = pd.DataFrame(
        dict(open=100, low=99, high=102, close=101, oi=200, volume=100), index=idx
    )
    before = context(bars, days)
    bars.iloc[-2:] *= 10
    pd.testing.assert_frame_equal(before, context(bars, days))
    assert before.adv.iloc[-1] == 400 and before.depth.iloc[-1] == 100


def test_sector_signal_has_no_label_dependency():
    x = pd.DataFrame(
        dict(
            day=[1, 1, 1, 2],
            sector="chem",
            target=2,
            open_vs_prev=[1, 2, 3, 4],
            open_move=1,
            last_move=2,
            volume_share=4,
            oi_vs_prev=5,
            last_pressure=3,
        )
    )
    assert relative(x).relative_open_vs_prev.tolist() == [-1, 0, 1, 0]
    x.loc[3, "open_vs_prev"] = 100
    assert relative(x).relative_open_vs_prev.tolist() == [-1, 0, 1, 0]


def test_cost_threshold_sector_and_margin():
    x = pd.DataFrame(
        dict(
            symbol=list("abcde"),
            day=1,
            sector=["chem", "chem", "farm", "oils", "steel"],
            core=[40, -39, 30, -28, 24],
            cost_bp=10,
            margin=[15000, 8000, 11000, 10000, 1000],
        )
    )
    g = rank(x, "core")
    assert g.symbol.tolist() == list("abcd")
    assert [(r.symbol, s) for r, s in orders(g, "core", 25000)] == [("a", 1), ("d", -1)]


def test_losses_reduce_next_day_margin_budget():
    row = dict(
        sector="chem",
        core=100,
        margin=24970,
        filled=True,
        gross=-40,
        charge=10,
        market="DF",
        product="pg",
        symbol="pg2701",
        entry=100,
        exit=98,
        unit=20,
        tick=1,
        cost_bp=5,
        adv=10000,
        depth=100,
    )
    day = pd.DataFrame([row])
    first, trades = simulate({1: day, 2: day}, [1, 2], "core", 50000, 1)
    assert len(trades) == 2
    stress, trades = simulate({1: day, 2: day}, [1, 2], "core", 50000, 3)
    assert len(trades) == 1
    np.testing.assert_allclose(first.equity, [49950, 49900])
    np.testing.assert_allclose(stress.equity, [49930, 49930])
