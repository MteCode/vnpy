from datetime import datetime

import pandas as pd
from qh_open import aggregate_rb
from qh_panel import features, select
from qh_refresh import update


def test_opening_print_is_not_a_regular_minute():
    idx = pd.date_range("2026-11-25 09:00", periods=6, freq="min")
    df = pd.DataFrame(
        {"open": [2, 3, 4, 5, 6, 7], "high": 8, "low": 1, "close": 7, "volume": 10},
        index=idx,
    )
    a = aggregate_rb(df)
    assert a.iloc[0].open == 2 and a.iloc[0].volume == 60
    assert aggregate_rb(df.drop(idx[1])).empty


def test_selection_does_not_use_current_volume():
    times = pd.date_range("2026-11-25 09:05", periods=45, freq="5min")
    ix = times.append(times + pd.Timedelta(days=1))
    a = pd.DataFrame({"volume": [2] * 45 + [1] * 45}, index=ix)
    b = pd.DataFrame({"volume": [1] * 45 + [500] * 45}, index=ix)
    assert list(select({"rb2701": a, "rb2705": b}))[0][1] == "rb2701"


def test_opening_ignore_later_price():
    ix = pd.date_range("2026-11-25 09:05", periods=8, freq="5min")
    x = pd.DataFrame(
        dict(open=100, low=99, close=101, high=102, volume=200, amount=200000), index=ix
    )
    f = features(x)
    x.loc[ix[-1], "close"] = 1
    pd.testing.assert_frame_equal(f, features(x))
    assert f.iloc[0].F003 == 0


def test_wrong_cache(tmp_path):
    class Wrong:
        def get_data_dir(self):
            return str(tmp_path / "other")

    assert update(tmp_path, Wrong(), datetime.now())["status"] == "wrong_cache"


def test_night_friday_to_monday_and_no_same_day_lookahead():
    from qh_panel import night_reversal

    fri = pd.date_range("2026-12-04 21:05", periods=24, freq="5min")
    monday = fri + pd.Timedelta(days=3)
    ix = (
        pd.to_datetime(["2026-12-04 09:05", "2026-12-07 09:05"])
        .append(fri)
        .append(monday)
        .sort_values()
    )
    df = pd.DataFrame(dict(open=100, low=99, close=102, volume=5), index=ix)
    df.loc[monday, "close"] = 98
    assert night_reversal(df).iloc[1] == -1
    assert pd.isna(night_reversal(df.drop(fri[10])).iloc[1])


def test_synchronous_ranking():
    from qh_panel import strength

    df = pd.DataFrame([[2, 1, -2, 3], [2, 2, -1, 1], [1, None, 3, 4]])
    assert strength(df).values.tolist() == [[0, 0, -1, 1], [0, 0, 0, 0], [0, 0, 0, 0]]


def test_oi_and_multiscale():
    ix = pd.date_range("2026-11-25 09:05", periods=6, freq="5min")
    df = pd.DataFrame(
        dict(
            open=100,
            low=99,
            close=[100, 101, 102, 103, 104, 105],
            high=106,
            volume=200,
            amount=200000,
            oi=[200, 200, 200, 200, 200, 190],
        ),
        index=ix,
    )
    row = features(df).iloc[0]
    assert (row.F004, row.F005, row.F009) == (-1, -1, 1)
    df.loc[ix[-1], "oi"] = 0
    assert features(df).iloc[0].F004 == 0


def test_contraction_breakout():
    frames = []
    for i in range(11):
        ix = pd.date_range(
            "2026-11-02 09:05", periods=6, freq="5min"
        ) + pd.offsets.BDay(i)
        frames.append(
            pd.DataFrame(
                dict(open=100, low=99, close=100, high=104, volume=200, amount=200000),
                index=ix,
            )
        )
    frames[-1].iloc[:4, 3] = 101
    frames[-1].iloc[-1, 2] = 103
    signals = features(pd.concat(frames))
    assert signals.F007.tolist() == [0] * 10 + [1]
