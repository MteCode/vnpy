"""Synthetic fixtures verify mechanics only; they are not strategy performance evidence."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from research import make_factors, prepare_data, replay, rolling_research, targets  # noqa: E402


@pytest.fixture
def spec():
    return {"product": "rb", "exchange": "SHFE", "size": 10, "pricetick": 1,
            "margin_rate": 0.15, "open_fixed": 2, "open_rate": 0,
            "close_today_fixed": 8, "close_today_rate": 0, "slippage_ticks": 1,
            "stop_ticks": 10, "sessions": [["09:01", "09:40"]], "flatten_at": "14:55",
            "max_margin_fraction": 0.3, "risk_fraction": 0.005, "daily_loss_fraction": 0.01,
            "parameter_source": "synthetic test fixture, not broker fees", "verified_at": "2026-01-01"}


def raw_day(day="2026-01-05", price=3000, symbol="rb2605.SHFE"):
    times = pd.date_range(day + " 09:01", day + " 09:40", freq="min")
    return pd.DataFrame({"datetime": times, "vt_symbol": symbol,
                         "selection_asof": pd.Timestamp(day) - pd.Timedelta(days=1),
                         "open": price, "high": price + 2, "low": price - 2, "close": price,
                         "volume": 100, "upper_limit": price * 1.1, "lower_limit": price * 0.9})


def test_next_open_fill_and_asymmetric_fees(spec):
    data = prepare_data(raw_day(), spec)
    signal = dict.fromkeys(data.datetime[:8], 1)
    engine, daily, trades = replay(data, signal, spec)
    assert trades.iloc[0].datetime == data.iloc[1].datetime
    assert trades.iloc[0].price == 3001
    assert trades.iloc[1].price == 2999
    assert list(trades.fee) == [2, 8]
    assert engine.cash == 50_000 - 20 - 10
    assert daily.net_pnl.sum() == -30


def test_open_uses_next_bar_not_signal_close(spec):
    raw = raw_day()
    raw.loc[1, ["open", "high", "low", "close"]] += 5
    data = prepare_data(raw, spec)
    _, _, trades = replay(data, {data.iloc[0].datetime: 1}, spec)
    assert trades.iloc[0].price == 3006


def test_margin_rejects_unaffordable_single_lot(spec):
    data = prepare_data(raw_day(price=40_000), spec)
    engine, daily, trades = replay(data, dict.fromkeys(data.datetime, 1), spec)
    assert trades.empty
    assert engine.rejections["insufficient_margin_budget"] > 0
    assert daily.net_pnl.sum() == 0


def test_risk_budget_rejects_single_lot(spec):
    spec["stop_ticks"] = 100
    data = prepare_data(raw_day(), spec)
    engine, _, trades = replay(data, dict.fromkeys(data.datetime, 1), spec)
    assert trades.empty
    assert engine.rejections["one_lot_risk_too_large"] > 0


def test_features_do_not_change_when_future_changes(spec):
    raw = raw_day()
    raw["close"] += np.arange(len(raw)) * 0.01
    raw["high"] += np.arange(len(raw)) * 0.01
    before = make_factors(prepare_data(raw, spec))
    raw.loc[30:, ["open", "high", "low", "close"]] += 5
    after = make_factors(prepare_data(raw, spec))
    columns = ["momentum_5", "momentum_20", "range_position", "volume_ratio", "volatility", "vwap_distance"]
    pd.testing.assert_frame_equal(before.loc[:29, columns], after.loc[:29, columns])


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "continuous", "selection", "night", "nan", "overlap"])
def test_rejects_invalid_input(spec, mutation):
    raw = raw_day()
    if mutation == "missing":
        raw = raw.drop(index=10)
    elif mutation == "duplicate":
        raw.loc[1, "datetime"] = raw.loc[0, "datetime"]
    elif mutation == "continuous":
        raw["vt_symbol"] = "rb888.SHFE"
    elif mutation == "selection":
        raw["selection_asof"] = raw.datetime
    elif mutation == "night":
        raw["datetime"] += pd.Timedelta(hours=12)
    elif mutation == "nan":
        raw.loc[1, "volume"] = np.nan
    elif mutation == "overlap":
        raw.loc[1, "vt_symbol"] = "rb2610.SHFE"
    with pytest.raises(ValueError):
        prepare_data(raw, spec)


def test_locked_limit_is_not_filled(spec):
    raw = raw_day()
    raw["upper_limit"] = 3000
    raw.loc[:, ["open", "high", "low", "close"]] = 3000
    data = prepare_data(raw, spec)
    engine, _, trades = replay(data, dict.fromkeys(data.datetime, 1), spec)
    assert trades.empty
    assert engine.rejections["no_liquidity_or_locked_limit"] > 0


def test_cannot_fabricate_end_session_close(spec):
    raw = raw_day()
    raw.loc[35:, "volume"] = 0
    data = prepare_data(raw, spec)
    with pytest.raises(ValueError, match="unclosed"):
        replay(data, dict.fromkeys(data.datetime, 1), spec)


def test_stress_increases_both_slippage_and_fees(spec):
    data = prepare_data(raw_day(), spec)
    signal = dict.fromkeys(data.datetime[:8], 1)
    engine, _, _ = replay(data, signal, spec, stress=2)
    assert engine.cash == 50_000 - 40 - 20


def test_roll_only_while_flat(spec):
    data = prepare_data(pd.concat([raw_day(), raw_day("2026-01-06", symbol="rb2610.SHFE")], ignore_index=True), spec)
    engine, _, trades = replay(data, dict.fromkeys(data.datetime, 1), spec)
    assert set(trades.vt_symbol) == {"rb2605.SHFE", "rb2610.SHFE"}
    assert engine.strategy.pos == 0


def test_model_labels_do_not_cross_breaks_or_dates(spec):
    spec["sessions"] = [["09:01", "09:40"], ["10:01", "10:40"]]
    raw = raw_day()
    later = raw_day()
    later["datetime"] += pd.Timedelta(hours=1)
    data = make_factors(prepare_data(pd.concat([raw, later], ignore_index=True), spec))
    assert data.iloc[34:40].label.isna().all()
    assert data.iloc[-6:].label.isna().all()


def test_walk_forward_can_choose_cash_and_emits_no_live_approval(spec, tmp_path):
    # Tiny oscillations cannot cover fees; this verifies the cash alternative.
    raw = pd.concat([raw_day(str(day.date())) for day in pd.bdate_range("2025-01-01", periods=83)], ignore_index=True)
    for column in ["open", "high", "low", "close"]:
        raw[column] += np.tile(np.sin(np.arange(40)) * 0.05, 83)
    data = prepare_data(raw, spec)
    result = rolling_research(data, spec, tmp_path, train_days=80, validation_days=1, test_days=1)
    assert result["folds"] == 2
    assert result["status"] == "not_qualified"
    assert result["deployment_approved"] is False
    assert result["fills"] == 0


def test_unknown_target_family_raises(spec):
    data = make_factors(prepare_data(raw_day(), spec))
    with pytest.raises(ValueError):
        targets(data, "unknown")
