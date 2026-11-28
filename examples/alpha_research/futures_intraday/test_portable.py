import importlib.util
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from build_delivery import build  # noqa: E402
from download_edb import fetch  # noqa: E402
from research_engine import FuturesEngine  # noqa: E402
from run_portable_backtest import SPEC, execute  # noqa: E402
from shared_core import IntradayCore  # noqa: E402
from vnpy_intraday_channel import IntradayChannelStrategy  # noqa: E402


def qmt_module():
    path = HERE.parent / "ashare_multi_factor/qmt_builtin/futures_intraday_qmt.py"
    spec = importlib.util.spec_from_file_location("qmt_futures_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def session_frame():
    times = pd.DatetimeIndex([])
    for start, end in SPEC["sessions"]:
        times = times.append(pd.date_range("2026-01-05 " + start, "2026-01-05 " + end, freq="min"))
    close = [3000 + i * 0.4 for i in range(len(times))]
    return pd.DataFrame({"datetime": times, "vt_symbol": "rb2605.SHFE", "day": pd.Timestamp("2026-01-05"),
                         "open": close, "close": close, "high": [v + 0.1 for v in close],
                         "low": [v - 0.1 for v in close], "volume": 100,
                         "upper_limit": 4000, "lower_limit": 2000,
                         "session_last": times.strftime("%H:%M").isin(["10:15", "11:30", "15:00"])})


@pytest.fixture
def settings():
    return {"symbol": "rb2701.SF", "capital": 50_000, "contract_size": 10, "price_tick": 1,
            "margin_rate": 0.20, "open_fee": 12, "close_today_fee": 12, "stop_ticks": 10,
            "bar_timestamp": "end", "broker_parameters_confirmed": True}


@pytest.fixture
def controller(tmp_path, monkeypatch, settings):
    module = qmt_module()
    monkeypatch.setattr(module, "SETTINGS_PATH", tmp_path / "settings.json")
    sent = []
    canceled = []
    records = {"ACCOUNT": [SimpleNamespace(m_strAccountID="TEST_ACCOUNT", m_nBrokerType=1,
                                           m_dBalance=50_000, m_dAvailable=50_000)],
               "POSITION": [], "ORDER": [], "DEAL": []}
    api = {"query": lambda account, kind, datatype, *args: records[datatype],
           "passorder": lambda *args: sent.append(args), "cancel": lambda *args: canceled.append(args)}
    obj = module.QmtFuturesController(SimpleNamespace(), "TEST_ACCOUNT", settings, api)
    return module, obj, records, sent, canceled


def test_vnpy_and_qmt_closed_bar_signals_are_identical(controller):
    _, qmt, _, _, _ = controller
    data = session_frame()
    engine = FuturesEngine(data, {}, SPEC)
    engine.add_strategy(IntradayChannelStrategy, {"bar_timestamp": "end"})
    strategy = engine.strategy
    strategy.on_init()
    signals = []
    for bar, row in zip(engine.history_data, data.to_dict("records"), strict=True):
        strategy.on_bar(bar)
        qmt.feed_closed(bar.datetime, row, 0, 0, 50_000, 50_000)
        assert strategy.last_decision == qmt.last_decision
        signals.append(strategy.last_decision[1])
    assert 1 in signals
    # Re-reading the same timestamp can never produce a second action.
    assert qmt.feed_closed(bar.datetime, row, 0, 0, 50_000, 50_000) is None


def test_shared_strategy_fills_flat_before_breaks_and_ledgers_match():
    engine, daily, trades = execute(session_frame())
    assert not trades.empty
    assert engine.strategy.pos == 0
    assert engine.cash == engine.strategy.strategy_cash
    assert daily.end_pos.eq(0).all()
    assert set(trades.datetime.dt.strftime("%H:%M")) >= {"10:02", "10:11"}


def test_native_gui_engine_charges_fixed_fees_and_slippage_consistently():
    from run_vnpy_backtester import FixedFeeEngine
    from vnpy.trader.constant import Interval
    frame = session_frame()
    strict = FuturesEngine(frame, {}, SPEC)
    engine = FixedFeeEngine()
    engine.output = lambda _: None
    engine.set_parameters(vt_symbol="rb2605.SHFE", interval=Interval.MINUTE,
                          start=datetime(2026, 1, 5), end=datetime(2026, 1, 5),
                          rate=0, slippage=1, size=10, pricetick=1, capital=50_000)
    engine.add_strategy(IntradayChannelStrategy, {"bar_timestamp": "start"})
    engine.history_data = strict.history_data
    for bar in engine.history_data:
        bar.datetime -= timedelta(minutes=1)
    engine.run_backtesting()
    daily = engine.calculate_result()
    assert engine.trades
    assert daily.commission.sum() == len(engine.trades) * 12
    assert daily.slippage.sum() == len(engine.trades) * 10
    assert abs(engine.strategy.strategy_cash - 50_000 - daily.net_pnl.sum()) < 1e-6


@pytest.mark.parametrize("position,target,today,expected", [(0,1,True,0),(0,-1,True,3),
    (1,0,True,2),(-1,0,True,5),(1,0,False,1),(-1,0,False,4),(1,1,True,None)])
def test_qmt_futures_open_close_mapping(position, target, today, expected):
    assert qmt_module().operation(position, target, today) == expected


def test_missing_broker_routing_confirmation_halts_without_duplicate(controller):
    _, obj, _, sent, _ = controller
    now = datetime(2026, 1, 5, 10, 1)
    obj.pending = {"tag": "missing", "time": now - timedelta(seconds=11)}
    assert obj.check_pending(now)
    assert obj.halted
    assert not sent
    assert obj.check_pending(now + timedelta(seconds=5))
    assert not sent


def test_pending_order_cancels_once_and_waits_for_ack(controller):
    _, obj, records, _, canceled = controller
    now = datetime(2026, 1, 5, 10, 1)
    obj.pending = {"tag": "known", "time": now - timedelta(seconds=11)}
    records["ORDER"] = [SimpleNamespace(m_strRemark="known", m_nOrderStatus=50, m_strOrderSysID="test_id")]
    assert obj.check_pending(now)
    assert len(canceled) == 1
    assert obj.check_pending(now + timedelta(seconds=1))
    assert len(canceled) == 1
    records["ORDER"][0].m_nOrderStatus = 54
    assert not obj.check_pending(now + timedelta(seconds=2))
    assert obj.pending is None


def test_rejected_order_halts_entry(controller):
    _, obj, records, sent, _ = controller
    now = datetime(2026, 1, 5, 10, 1)
    obj.pending = {"tag": "rejected", "time": now}
    records["ORDER"] = [SimpleNamespace(m_strRemark="rejected", m_nOrderStatus=57, m_strOrderSysID="")]
    assert not obj.check_pending(now)
    assert obj.halted and not sent


def test_qmt_real_submission_uses_future_lots_and_checks_pending(controller):
    _, obj, _, sent, _ = controller
    now = datetime(2026, 1, 5, 10, 1)
    obj.context = SimpleNamespace(
        get_full_tick=lambda codes: {obj.symbol: {"time": now.timestamp()*1000,
                                                  "askPrice": [3001], "bidPrice": [3000]}},
        get_instrumentdetail=lambda code: {"UpStopPrice": 3300, "DownStopPrice": 2700})
    obj.core.bars.append((3001, 2999, 3000, 100))
    obj.submit(0, now)
    assert len(sent) == 1
    args = sent[0]
    assert args[:2] == (0, 1101)
    assert args[3:7] == ("rb2701.SF", 11, 3001, 1)
    assert args[8] == 1
    assert obj.pending is not None


def test_budget_is_rechecked_at_live_order_price(controller):
    _, obj, records, sent, _ = controller
    now = datetime(2026, 1, 5, 10, 1)
    obj.context = SimpleNamespace(
        get_full_tick=lambda codes: {obj.symbol: {"time": now.timestamp()*1000,
                                                  "askPrice": [3001], "bidPrice": [3000]}},
        get_instrumentdetail=lambda code: {"UpStopPrice": 3300, "DownStopPrice": 2700})
    records["ACCOUNT"][0].m_dAvailable = 50
    obj.submit(0, now)
    assert not sent


def test_qmt_fill_accounting_is_idempotent(controller):
    _, obj, records, _, _ = controller
    opening = SimpleNamespace(m_strInstrumentID="rb2701", m_strOrderSysID="one", m_strTradeID="1",
                              m_nDirection=48, m_nOffsetFlag=48, m_dPrice=3000, m_nVolume=1)
    closing = SimpleNamespace(m_strInstrumentID="rb2701", m_strOrderSysID="two", m_strTradeID="2",
                              m_nDirection=49, m_nOffsetFlag=51, m_dPrice=3010, m_nVolume=1)
    records["DEAL"] = [closing, opening]  # API order is not guaranteed to be chronological.
    obj.reconcile_deals()
    assert obj.cash == 50_000 + 100 - 24
    assert obj.position == 0
    obj.reconcile_deals()
    assert obj.cash == 50_000 + 100 - 24


def test_shared_stop_and_daily_loss_limit():
    core = IntradayCore()
    dt = datetime(2026, 1, 5, 9, 1)
    core.update(dt, 3001, 2999, 3000, 100, 0, 0, 50_000, 50_000)
    assert core.update(dt + timedelta(minutes=1), 2991, 2989, 2990, 100, 1, 3000, 49_900, 49_900) == 0
    assert core.last_reason == "stop_loss"
    core.update(dt + timedelta(minutes=2), 3001, 2999, 3000, 100, 0, 0, 49_400, 49_400)
    assert core.halted
    core.update(dt + timedelta(minutes=3), 3001, 2999, 3000, 100, 0, 0, 50_100, 50_100)
    assert core.halted


def test_public_downloader_caches_and_preserves_start_timestamp(tmp_path, monkeypatch):
    csv = "datetime_nano,open,high,low,close,volume,open_oi,close_oi\n1767574800000000000,3000,3001,2999,3000,100,1,1\n"
    response = SimpleNamespace(text=csv, content=csv.encode(), raise_for_status=lambda: None)
    monkeypatch.setattr("download_edb.requests.get", lambda *a, **kw: response)
    monkeypatch.setattr("download_edb.time.sleep", lambda _: None)
    frame = fetch("SHFE.rb2605", 60, pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-05"), tmp_path)
    assert frame.iloc[0].source_time == pd.Timestamp("2026-01-05 09:00:00")
    monkeypatch.setattr("download_edb.requests.get", lambda *a, **kw: pytest.fail("Cache should prevent network access"))
    assert len(fetch("SHFE.rb2605", 60, pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-05"), tmp_path)) == 1


def test_delivery_embeds_identical_core_and_compiles_without_secrets():
    build()
    core = (HERE / "shared_core.py").read_text(encoding="utf-8")
    block = re.search(r"# FUTURES_CORE-BEGIN\n.*?# FUTURES_CORE-END\n", core, re.S).group(0)
    directory = HERE / "output/delivery"
    for name, encoding in [("vnpy_intraday_channel.py", "utf-8"), ("futures_intraday_qmt_gbk.py", "gbk")]:
        text = (directory / name).read_text(encoding=encoding)
        assert block in text
        assert "from shared_core import" not in text
        assert "DRY_RUN = True" not in text
        compile(text, name, "exec")
