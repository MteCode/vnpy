import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import numpy as np
import pandas as pd
import pytest
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData

sys.path.insert(0, str(Path(__file__).parent))
from engine import BudgetStrategy, ColumnarHistory  # noqa: E402
from compare_signals import require_signal_coverage  # noqa: E402
from factor_audit import NAMES, bh_adjust, factor_value, hac  # noqa: E402
from weight_diagnostics import fit_yearly  # noqa: E402
from size_audit import partial_ic  # noqa: E402
from strict_engine import StrictAuditedEngine  # noqa: E402
from timing_control import SynchronousStrategy, q  # noqa: E402


def test_coverage_rejects_stale_signals_and_internal_holes():
    calendar = [datetime(2026, 11, d) for d in [3, 4, 5, 6]]
    stale = pl.DataFrame({"datetime": calendar[:3]})
    with pytest.raises(ValueError, match="缺少"):
        require_signal_coverage(stale, calendar[0], calendar[-1], calendar)
    missing = pl.DataFrame({"datetime": [calendar[0], calendar[-1]]})
    with pytest.raises(ValueError, match="缺少"):
        require_signal_coverage(missing, calendar[0], calendar[-1], calendar)
    require_signal_coverage(stale, calendar[0], calendar[2], calendar)


def test_calendar_does_not_require_holiday_signals():
    day = datetime(2019, 1, 2)
    require_signal_coverage(pl.DataFrame({"datetime": [day]}), datetime(2019, 1, 1), day, [day])


def test_budget_stays_capped_after_profits_and_respects_weight_limit():
    obj = object.__new__(BudgetStrategy)
    obj.min_order_value = 2000
    assert obj.calculate_position_plan(200000) == (10, 4750)
    assert obj.calculate_position_plan(10000) == (0, 0)
    obj.get_holding_value = lambda: 42000
    obj.strategy_engine = SimpleNamespace(get_cash_available=lambda: 1000000)
    assert obj.get_portfolio_value() == 1042000
    assert obj.get_cash_available() == 5500


def test_columnar_history_preserves_fields_and_missing_bars():
    dates = [datetime(2026, 1, 5), datetime(2026, 1, 6)]
    bar = BarData(symbol="600000", exchange=Exchange.SSE, datetime=dates[0], interval=Interval.DAILY,
                  gateway_name="TEST", open_price=10, high_price=12, low_price=9, close_price=11,
                  volume=1234, turnover=12500, open_interest=6)
    lab = SimpleNamespace(load_bar_data=lambda *args: [bar])
    store = ColumnarHistory(lab, [bar.vt_symbol], dates, Interval.DAILY, dates[0], dates[-1])
    restored = store.get((dates[0], bar.vt_symbol))
    assert restored == bar
    assert store.get((dates[1], bar.vt_symbol)) is None


def test_virtual_risk_nav_is_not_diluted_by_idle_profits():
    engine = SimpleNamespace(capital=50000, write_log=lambda *args: None)
    obj = BudgetStrategy(engine, "test", [], {})
    obj.get_holding_value = lambda: 0
    obj.on_init()
    obj.risk.update(50000)
    obj.risk.update(60000)
    assert obj.virtual_nav == pytest.approx(1.2)
    obj.risk.update(55000)
    assert obj.virtual_nav == pytest.approx(1.08)
    assert obj.risk.drawdown == pytest.approx(-0.1)


def test_every_factor_is_invariant_to_future_rows():
    rng = np.random.default_rng(42)
    close = 10+np.cumsum(rng.normal(0, 0.01, (100, 5)), axis=0)
    data = {"open": close.copy(), "high": close+0.1, "low": close-0.1, "close": close,
            "vwap": close.copy(), "volume": rng.uniform(1e5, 1e6, close.shape), "factor": np.ones(close.shape)}
    changed = {key: value.copy() for key, value in data.items()}
    for value in changed.values():
        value[75:] *= 10
    for name in NAMES:
        np.testing.assert_allclose(factor_value(name, data)[:75], factor_value(name, changed)[:75], equal_nan=True)


def test_bh_keeps_multiple_comparisons_and_hac_accounts_for_dependence():
    np.testing.assert_allclose(bh_adjust([0.01, 0.04, 0.03, 0.2]), [0.04, 0.0533333333, 0.0533333333, 0.2])
    x = 0.1+np.sin(np.arange(500)*0.05)*0.02
    assert abs(hac(x)["hac_t"]) < abs(x.mean()/(x.std()/np.sqrt(len(x))))


def test_annual_weight_fit_purges_forward_labels_and_ignores_later_ic():
    dates = pd.bdate_range("2018-01-01", "2019-01-31")
    raw = pd.DataFrame({"date": dates, "factor": "x", "directed_ic": np.linspace(0.01, 0.1, len(dates))})
    before = fit_yearly(raw, {"x": -1})
    cutoff = pd.Timestamp(before.iloc[0].train_end)
    assert before.iloc[0].last_label_end < "2019-01-01"
    raw.loc[raw.date > cutoff, "directed_ic"] = -1000
    pd.testing.assert_frame_equal(before, fit_yearly(raw, {"x": -1}))


def test_size_control_removes_shared_market_cap_relationship():
    rng = np.random.default_rng(42)
    size = rng.normal(size=(60, 300))
    factor = size+rng.normal(scale=0.1, size=size.shape)
    target = size+rng.normal(scale=0.1, size=size.shape)
    assert abs(np.nanmean(partial_ic(factor, target, size))) < 0.1
    assert np.isnan(partial_ic(size, target, size)).all()


def test_strict_buy_uses_execution_day_factor_and_real_round_lots():
    engine = StrictAuditedEngine(SimpleNamespace())
    engine.execution_adjustments = []
    engine.cash = 50000
    engine.datetime = datetime(2026, 1, 5)
    bar = BarData(symbol="600000", exchange=Exchange.SSE, datetime=engine.datetime,
                  gateway_name="TEST", open_price=10.5, close_price=10.5, high_price=11, low_price=10,
                  volume=100000, open_interest=10)
    engine.history_data = {(engine.datetime, bar.vt_symbol): bar}
    engine.sizes[bar.vt_symbol] = 1
    engine.strategy = SimpleNamespace(get_pos_symbols=lambda: [], allocation_cap=50000, cash_ratio=0.95,
                        min_order_value=2000, calculate_position_plan=lambda *a: (10, 4750), position_scale=lambda: 1)
    order = SimpleNamespace(vt_symbol=bar.vt_symbol, volume=300)
    assert engine.adjust_buy(order)
    assert order.volume*(10.5/10) == pytest.approx(300)
    assert engine.execution_adjustments


def test_sequential_buys_count_earlier_fills_against_global_budget():
    engine = StrictAuditedEngine(SimpleNamespace())
    engine.cash = engine.capital = 1_000_000
    engine.datetime = datetime(2026, 1, 5)
    symbols = ["600000.SSE", "600001.SSE", "600999.SSE"]
    engine.strategy = BudgetStrategy(engine, "budget", symbols, {"min_order_value": 2000})
    engine.strategy.on_init()
    engine.strategy.pos_data["600999.SSE"] = 4200
    engine.history_data = {}
    for symbol in symbols:
        bar = BarData(symbol=symbol[:6], exchange=Exchange.SSE, datetime=engine.datetime, gateway_name="TEST",
                      open_price=10, high_price=11, low_price=9, close_price=10, open_interest=10, volume=100000)
        engine.bars[symbol] = bar
        engine.history_data[engine.datetime, symbol] = bar
        engine.sizes[symbol] = 1
        engine.priceticks[symbol] = 0.01
        engine.pre_closes[symbol] = 10
    engine.strategy.buy("600000.SSE", 10.2, 400)
    engine.strategy.buy("600001.SSE", 10.2, 400)
    engine.cross_order()
    assert len(engine.trades) == 1
    assert engine.strategy.get_holding_value() <= 47500
    assert engine.rejects["execution_budget_or_lot"] == 1


def sync_example(close, monkeypatch, rotation=False):
    monkeypatch.setattr(q, "TOP_K", 10)
    symbols = ["600000.SSE", "600001.SSE"]
    dates = [datetime(2019, 1, n) for n in ([2, 3, 4] if rotation else [2, 3])]
    contracts = {s: {"size": 1, "pricetick": 0.01, "long_rate": 0, "short_rate": 0} for s in symbols}
    engine = StrictAuditedEngine(SimpleNamespace(load_contract_setttings=lambda: contracts))
    engine.set_parameters(vt_symbols=symbols, interval=Interval.DAILY, start=dates[0], end=dates[-1], capital=50000)
    signal_rows = []
    history = {}
    for i, dt in enumerate(dates):
        selected = symbols[:1] if i == 0 and rotation else symbols[1:] if rotation else symbols
        for j, symbol in enumerate(selected):
            signal_rows.append({"datetime": dt, "vt_symbol": symbol, "signal": float(-j if not i or close > 10 else j)})
        for symbol in symbols:
            closing = close if i == 1 else 10
            history[dt, symbol] = BarData(symbol=symbol[:6], exchange=Exchange.SSE, datetime=dt, gateway_name="TEST",
                    open_price=10, high_price=max(10, closing)+1, low_price=min(10, closing)-1,
                    close_price=closing, open_interest=closing, volume=100000, turnover=1e7)
    engine.add_strategy(SynchronousStrategy, {"min_order_value": 2000, "top_k": 1 if rotation else 2,
                        "max_weight": 1.0, "rebalance_days": 1 if rotation else 5}, pl.DataFrame(signal_rows))
    engine.history_data, engine.dts = history, set(dates)
    engine.checked_result()
    return list(engine.trades.values())


def test_same_open_proxy_does_not_use_today_close_or_today_ranking(monkeypatch):
    first = sync_example(10, monkeypatch)
    changed = sync_example(30, monkeypatch)
    assert [(t.datetime, t.vt_symbol, t.price, t.volume) for t in first] == [
        (t.datetime, t.vt_symbol, t.price, t.volume) for t in changed]


def test_sync_rotation_matches_sells_before_buying_with_received_cash(monkeypatch):
    trades = sync_example(10, monkeypatch, rotation=True)
    assert len(trades) == 3
    assert trades[1].vt_symbol == "600000.SSE" and trades[2].vt_symbol == "600001.SSE"
    assert trades[1].datetime == trades[2].datetime == datetime(2019, 1, 4)
    assert trades[2].volume >= 4000
