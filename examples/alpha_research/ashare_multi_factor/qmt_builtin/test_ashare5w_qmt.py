"""Five-wan budget tests; no QMT connection or real orders."""
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import ashare20w_qmt as q  # noqa: E402

@pytest.fixture(autouse=True)
def legacy_order_fixture(monkeypatch):
    # 旧组合回放使用无日期、无柜台的历史快照。实盘门控单独用完整回报测试。
    monkeypatch.setattr(q, "prepare_order", lambda *args: True)
    monkeypatch.setattr(q, "account_ready", lambda day: True)
    monkeypatch.setattr(q, "dated_details", lambda kind, field, day: q.get_trade_detail_data(q.ACCOUNT,"stock",kind))
    monkeypatch.setattr(q.g, "day", "", raising=False)
    monkeypatch.setattr(q.g, "dd_dirty", False, raising=False)



def setup_client(monkeypatch, held_value=0.0, orders=(), price=5.0):
    positions = ([SimpleNamespace(m_strInstrumentID="600999", m_strExchangeID="SH", m_nVolume=1000,
                                 m_nCanUseVolume=1000, m_dOpenPrice=held_value/1000, m_dMarketValue=held_value)]
                 if held_value else [])
    sent = []
    account = SimpleNamespace(m_dAvailable=1_000_000.0)
    monkeypatch.setattr(q, "get_trade_detail_data", lambda a, k, what: {
        "position": positions, "order": list(orders), "account": [account]}.get(what, []), raising=False)
    monkeypatch.setattr(q, "passorder", lambda *args: sent.append(args), raising=False)
    monkeypatch.setattr(q, "g", SimpleNamespace(day="", sell_sent_at=None, phase="checked", order_check_at=None,
                        ranks={f"600{i:03d}.SH": i for i in range(60)}, planned_sells=set(),
                        refill_limit=None, exited={}, signal_day="20261127"))
    ctx = SimpleNamespace(get_stock_name=lambda code: "股票",
                          get_full_tick=lambda codes: {c: {"lastPrice": price, "volume": 100,
                                                          "askPrice": [price]} for c in codes},
                          get_instrumentdetail=lambda code: {})
    return ctx, sent


def test_default_five_wan_keeps_ten_positions_and_hard_weight_cap():
    assert q.MAX_CAPITAL == 50000.0
    assert q.MIN_ORDER_VALUE == 2000.0
    assert q.position_plan(50000) == (10, 4750.0)
    assert q.position_plan(1_000_000) == (10, 4750.0)
    assert q.position_plan(5000) == (0, 0)
    assert q.DRY_RUN is False


@pytest.mark.parametrize("capital", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_capital_never_creates_a_position(capital):
    assert q.position_plan(capital) == (0, 0.0)


def test_buy_size_uses_limit_price_and_minimum_fee():
    assert q.buy_volume(4.75, 4750) == 900
    assert q.buy_volume(50, 4750) == 0
    assert q.buy_volume(5, 2000) == 0  # 400 股本金用完，费用不够；300 股低于最低委托
    assert q.buy_volume(5, 2006) == 400
    assert q.buy_cash_needed(5, 400) == pytest.approx(2005.02)


def test_large_account_cash_cannot_raise_five_wan_allocation(monkeypatch):
    ctx, sent = setup_client(monkeypatch)
    q.try_buy(ctx)
    assert len(sent) == 10
    assert all(order[6] % 100 == 0 for order in sent)
    assert all(order[5]*order[6] <= 7500 for order in sent)
    assert sum(q.buy_cash_needed(o[5], o[6]) for o in sent) <= 47500


@pytest.mark.parametrize("held_value", [48000, 50000, 200000])
def test_existing_exposure_blocks_new_buys_after_budget_reduction(monkeypatch, held_value):
    ctx, sent = setup_client(monkeypatch, held_value=held_value)
    q.try_buy(ctx)
    assert sent == []


def test_total_budget_counts_existing_positions(monkeypatch):
    ctx, sent = setup_client(monkeypatch, held_value=42000)
    q.try_buy(ctx)
    assert sent
    assert 42000+sum(q.buy_cash_needed(o[5], o[6]) for o in sent) <= 47500


def test_pending_buy_reserves_even_when_account_cash_is_large(monkeypatch):
    pending = SimpleNamespace(m_strInstrumentID="600000", m_strExchangeID="SH", m_strRemark=q.STRATEGY_NAME,
                              m_nOffsetFlag=48, m_nOrderStatus=50, m_nVolumeTotalOriginal=1000,
                              m_nVolumeTraded=0, m_dLimitPrice=5.05)
    ctx, sent = setup_client(monkeypatch, held_value=42000, orders=[pending])
    q.try_buy(ctx)
    assert not sent  # 在途约 5052 元，余下不足最低委托


def test_missing_pending_order_fields_waits_for_complete_report(monkeypatch):
    pending = SimpleNamespace(m_strInstrumentID="600000", m_strExchangeID="SH", m_strRemark=q.STRATEGY_NAME,
                              m_nOffsetFlag=48, m_nOrderStatus=50)
    ctx, sent = setup_client(monkeypatch, orders=[pending])
    q.try_buy(ctx)
    assert not sent and q.g.phase == "checked"


def test_filled_buy_without_position_report_still_uses_budget(monkeypatch):
    filled = SimpleNamespace(m_strInstrumentID="600000", m_strExchangeID="SH", m_strRemark=q.STRATEGY_NAME,
                             m_nOffsetFlag=48, m_nOrderStatus=56, m_nVolumeTotalOriginal=1000,
                             m_nVolumeTraded=1000, m_dLimitPrice=5.05)
    ctx, sent = setup_client(monkeypatch, held_value=42000, orders=[filled])
    q.try_buy(ctx)
    assert not sent


def test_budget_reduction_does_not_multiply_legacy_book_drawdown(monkeypatch):
    ctx, _ = setup_client(monkeypatch, held_value=200000)
    q.g.dd_loaded = q.g.dd_state_known = True
    q.g.dd_day = "20261127"
    q.g.dd_index = q.g.dd_peak = 1.0
    q.g.dd_fire_day = q.g.dd_empty_wait = ""
    q.g.dd_last = ("20261127", 200000.0, 200000.0, {"600999.SH": 1000})
    monkeypatch.setattr(q, "trading_days", lambda ctx: ["20261127", "20261130", "20261201"])
    monkeypatch.setattr(q, "today_deals", lambda day: [])
    monkeypatch.setattr(q, "save_dd_state", lambda: "测试内存状态")
    q.drawdown_close(ctx, datetime(2026, 11, 30, 15, 5))
    assert q.g.dd_last[2] == 200000
    q.own_positions()[0][1].m_dMarketValue = 196000
    q.drawdown_close(ctx, datetime(2026, 12, 1, 15, 5))
    assert q.g.dd_index == pytest.approx(0.98)  # 旧仓亏 2%，不能除以 5 万误算成 8%
    assert not q.g.dd_fire_day
