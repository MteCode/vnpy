"""真实策略入口的离线回放。只注入 QMT API，不调用外部柜台。"""

import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import ashare20w_qmt as q


@pytest.fixture
def feed(monkeypatch):
    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return f.now

    f = NS(
        now=dt.datetime(2026, 12, 15, 9, 31),
        sent=[],
        store={},
        order=[],
        deal=[],
        position=[],
    )
    f.account = [
        NS(
            m_strAccountID="test",
            m_strTradingDate="20261215",
            m_strStatus="正常",
            m_dAvailable=50000,
            m_dBalance=50000,
        )
    ]
    f.ctx = NS(
        is_last_bar=lambda: True,
        get_stock_name=lambda code: "测试",
        get_trading_dates=lambda *args: [
            "20261210",
            "20261211",
            "20261214",
            "20261215",
        ],
        get_instrumentdetail=lambda code: {},
        get_full_tick=lambda codes: {
            c: {"lastPrice": 5, "volume": 100, "askPrice": [5], "bidPrice": [5]}
            for c in codes
        },
    )
    monkeypatch.setattr(q._dt, "datetime", Clock)
    monkeypatch.setattr(q, "ACCOUNT", "test")
    monkeypatch.setattr(
        q,
        "g",
        NS(
            disabled=False,
            dd_last=None,
            dd_day="",
            dd_loaded=True,
            dd_state_known=True,
            dd_index=1.0,
            dd_peak=1.0,
            dd_fire_day="",
            dd_empty_wait="",
            exited={},
            pending_exit={},
            stale=False,
        ),
    )
    monkeypatch.setattr(
        q, "get_trade_detail_data", lambda a, k, w: getattr(f, w), raising=False
    )
    monkeypatch.setattr(
        q, "get_py_key", lambda key: (f.store.get(key, ""), 0, ""), raising=False
    )
    monkeypatch.setattr(
        q,
        "save_py_key",
        lambda key, v: (f.store.__setitem__(key, v) or 0, ""),
        raising=False,
    )
    monkeypatch.setattr(
        q, "passorder", lambda *args: f.sent.append(args), raising=False
    )
    q.new_day(f.ctx, "20261215")
    q.g.nav_ok = True
    q.g.ranks = {"600000.SH": 0}
    return f


def row(status=57, qty=0, why="120141"):
    return NS(
        m_nOrderStatus=status,
        m_nOffsetFlag=48,
        m_strAccountID="test",
        m_strInsertDate="20261215",
        m_strTradeDate="20261215",
        m_strTradeID="1",
        m_strOrderSysID="a",
        m_strRemark=q.STRATEGY_NAME,
        m_strInstrumentID="600000",
        m_strExchangeID="SH",
        m_nVolumeTotalOriginal=500,
        m_nVolumeTraded=qty,
        m_nVolume=qty,
        m_strCancelInfo=why,
        m_dLimitPrice=5.05,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("m_strAccountID", "other"),
        ("m_strStatus", "未登录"),
        ("m_strStatus", ""),
        ("m_strTradingDate", "20261214"),
        ("m_strTradingDate", ""),
    ],
)
def test_account_block(feed, field, value):
    setattr(feed.account[0], field, value)
    q.handlebar(feed.ctx)
    assert not feed.sent and q.g.phase == "idle"
    assert not q.order(feed.ctx, "600000.SH", "买", 500, 5.05, "测试")


def test_one_retry_across_restart_and_partial_fill(feed):
    assert q.order(feed.ctx, "600000.SH", "买", 500, 5.05, "测试")
    old = row()
    old.m_strInsertDate = "20261204"
    feed.order.extend([old, row()])
    feed.now += dt.timedelta(seconds=16)
    assert not q.audit_orders(feed.ctx, feed.now)
    assert len(feed.sent) == 2 and feed.sent[-1][5] <= feed.sent[0][5]
    q.g.journal = None
    feed.order.append(row(55, 100))
    feed.deal.append(row(55, 100))
    assert not q.audit_orders(feed.ctx, feed.now)
    feed.order[-1] = row(56, 500)
    assert not q.audit_orders(feed.ctx, feed.now)
    fill = row(56, 400)
    fill.m_strTradeID = "2"
    feed.deal.extend([fill, fill])
    assert q.audit_orders(feed.ctx, feed.now)
    assert len(feed.sent) == 2


@pytest.mark.parametrize(
    "status,qty,why",
    [(57, 0, "资金不足"), (55, 200, "120141"), (50, 0, ""), (56, 500, "")],
)
def test_never_resend_permanent_or_unconfirmed(feed, status, qty, why):
    q.order(feed.ctx, "600000.SH", "买", 500, 5.05, "测试")
    feed.order.append(row(status, qty, why))
    feed.now += dt.timedelta(seconds=20)
    assert not q.audit_orders(feed.ctx, feed.now)
    assert len(feed.sent) == 1


def test_other_order_does_not_prove_routing(feed):
    q.order(feed.ctx, "600000.SH", "买", 500, 5.05, "测试")
    q.order(feed.ctx, "600001.SH", "买", 500, 5.05, "测试")
    feed.order.append(row(50))
    feed.now += dt.timedelta(seconds=11)
    assert not q.audit_orders(feed.ctx, feed.now)
    assert q.g.stopped


@pytest.mark.parametrize("hm", [(11, 3), (13, 0)])
def test_late_risk_only(feed, hm):
    feed.position = [
        NS(
            m_strInstrumentID="600000",
            m_strExchangeID="SH",
            m_nVolume=500,
            m_nCanUseVolume=500,
            m_dOpenPrice=10,
            m_dMarketValue=2500,
        )
    ]
    if hm[0] == 13:
        feed.now = feed.now.replace(hour=11, minute=31)
        q.handlebar(feed.ctx)
        assert not feed.sent
    feed.now = feed.now.replace(hour=hm[0], minute=hm[1])
    q.handlebar(feed.ctx)
    q.handlebar(feed.ctx)
    assert [a[0] for a in feed.sent] == [24]
    assert not q.g.rebalance_today and q.g.refill_limit == 0


def test_recover_single_missed_close(feed):
    day = "20261214"
    q.g.dd_day = "20261211"
    q.g.dd_last = (q.g.dd_day, 2000, 50000, {"600000.SH": 500})
    feed.position = [
        NS(
            m_strInstrumentID="600000",
            m_strExchangeID="SH",
            m_nVolume=500,
            m_dMarketValue=2500,
        )
    ]
    days = q.trading_days(feed.ctx)
    assert not q.recover_gap(feed.ctx, q.g.day, days)
    q.checkpoint(day)

    class Series:
        index = [day]

        def __len__(self):
            return 1

        def __getitem__(self, k):
            return NS(tolist=lambda: [5])

    feed.ctx.get_market_data_ex = lambda *a, **kw: {"600000.SH": Series()}
    assert q.recover_gap(feed.ctx, q.g.day, days)
    assert q.g.dd_index == pytest.approx(1.01)
    assert q.g.dd_day == day
    assert q.recover_gap(feed.ctx, q.g.day, days)
    assert q.g.dd_index == pytest.approx(1.01)
    assert q.decode_dd_state(feed.store[q.DD_STATE_KEY])[3][0] == day


def test_guarded_repair_does_not_double_count(feed, monkeypatch):
    days = q.trading_days(feed.ctx)
    p = dict(
        start=days[0],
        day=days[2],
        account=q.ACCOUNT,
        capital=q.MAX_CAPITAL,
        volumes={"600000.SH": 100},
        value=500,
        index=0.9700,
        peak=1.0300,
        rates=[(days[1], 0.01), (days[2], 0.02)],
    )
    monkeypatch.setattr(q, "DD_REPAIR", p)
    q.g.dd_index = 0.97001
    q.g.dd_peak = 1.03001
    q.g.dd_day = days[2]
    q.g.dd_last = (days[2], 501, q.MAX_CAPITAL, p["volumes"])
    assert not q.repair_legacy(days) and not feed.store
    q.g.dd_last = (days[2], 500, q.MAX_CAPITAL, p["volumes"])
    assert q.repair_legacy(days)
    assert q.g.dd_index == pytest.approx(0.97001 * 1.01 * 1.02)
    assert (
        q.decode_dd_state(feed.store[q.checkpoint_key("backup_" + days[2])])[0]
        == 0.97001
    )
    q.g.repair_done = False
    assert q.repair_legacy(days)
    assert q.g.dd_index == pytest.approx(0.97001 * 1.01 * 1.02)


def test_failed_write_does_not_submit(feed, monkeypatch):
    monkeypatch.setattr(q, "save_py_key", lambda key, v: (1, "unavailable"))
    with pytest.raises(ValueError):
        q.order(feed.ctx, "600000.SH", "买", 500, 5.05, "测试")
    assert not feed.sent


@pytest.mark.parametrize(
    "field,value",
    [
        ("m_strStatus", "未登录成功"),
        ("m_strStatus", "登录成功后断开"),
        ("m_strStatus", "未知"),
        ("m_strAccountID", "other"),
        ("m_strTradingDate", "20261214"),
        ("m_dBalance", float("inf")),
        ("m_dAvailable", float("nan")),
    ],
)
def test_login_success_keeps_other_guards(feed, field, value):
    a = feed.account[0]
    a.m_strStatus = "登录成功"
    assert q.account_ready(q.g.day)
    setattr(a, field, value)
    assert not q.account_ready(q.g.day)
    assert not q.order(feed.ctx, "600000.SH", "买", 500, 5.05, "状态校验")
    assert not feed.sent


def test_close_timer_login_transition_and_heartbeat(feed, monkeypatch, capsys):
    feed.now = feed.now.replace(hour=15, minute=5)
    monkeypatch.setattr(q, "bars_target_day", lambda *a: "")
    feed.account[0].m_strStatus = "未登录"
    q.update_bars(feed.ctx)
    assert not feed.store
    feed.account[0].m_strStatus = " 登录成功 "
    q.update_bars(feed.ctx)
    q.update_bars(feed.ctx)
    assert q.decode_dd_state(feed.store[q.DD_STATE_KEY])[3][0] == "20261215"
    log = capsys.readouterr().out
    assert "HEARTBEAT account=BLOCKED" in log and "账户检查通过" in log
    assert log.count("HEARTBEAT account=OK") == 1
    assert not feed.sent


def test_restore_missed_close_requires_market_confirmation(feed, monkeypatch):
    days = q.trading_days(feed.ctx) + ["20261216"]
    p = dict(
        start=days[0],
        day=days[2],
        account=q.ACCOUNT,
        capital=q.MAX_CAPITAL,
        volumes={"600000.SH": 100},
        value=500,
        index=0.9700,
        peak=1.0300,
        rates=[(days[1], 0.01), (days[2], 0.02)],
        missed_close={"day": days[3], "value": 510},
    )
    monkeypatch.setattr(q, "DD_REPAIR", p)
    q.g.dd_index = 0.97001
    q.g.dd_peak = 1.03001
    q.g.dd_day = days[2]
    q.g.dd_last = (days[2], 500, q.MAX_CAPITAL, p["volumes"])
    feed.position = [
        NS(m_strInstrumentID="600000", m_strExchangeID="SH", m_nVolume=100)
    ]
    monkeypatch.setattr(q, "close_value", lambda *args: 509)
    assert not q.recover_gap(feed.ctx, days[-1], days)
    assert q.g.dd_day == days[2]
    monkeypatch.setattr(q, "close_value", lambda *args: 510)
    assert q.recover_gap(feed.ctx, days[-1], days)
    assert q.g.dd_day == days[3]
    assert q.g.dd_index == pytest.approx(
        0.97001 * 1.01 * 1.02 * (1 + 10 / q.MAX_CAPITAL)
    )
    assert not feed.sent
