from types import SimpleNamespace as Row
import importlib.util
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("flatten_core", HERE / "flatten_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def stock(qty=507, available=507, code="000001", exchange="SZ"):
    return Row(m_nVolume=qty, m_nCanUseVolume=available, m_strInstrumentID=code, m_strExchangeID=exchange)


def future(qty=2, available=2, direction=48, hedge=49):
    return Row(m_nPosition=qty, m_nCanCloseVol=available, m_nDirection=direction,
               m_nHedgeFlag=hedge, m_strInstrumentID="rb2701", m_strExchangeID="SF")


class Harness:
    def __init__(self, kind="STOCK", positions=None):
        self.positions = [stock()] if positions is None else positions
        self.orders, self.sent, self.store, self.downloads = [], [], {}, []
        self.quote = dict(time=100000, askPrice=[11.0], bidPrice=[10.0], askVol=[1], bidVol=[1])
        self.context = Row(get_full_tick=lambda codes: {codes[0]: self.quote},
                           subscribe_quote=lambda *args: 1,
                           get_instrumentdetail=lambda code: dict(UpStopPrice=15, DownStopPrice=5, PriceTick=1))
        self.api = dict(query=self.query, send=self.send, get=lambda key: (self.store.get(key, ""), 0, ""),
                        save=self.save, download=lambda *args: self.downloads.append(args))
        self.controller = core.FlattenController(self.context, "test", kind, "FLAT_TEST", "batch1", self.api)

    def query(self, account, kind, what):
        return [Row()] if what == "ACCOUNT" else self.orders if what == "ORDER" else self.positions

    def save(self, key, value):
        self.store[key] = value
        return 0, ""

    def send(self, *args):
        self.sent.append(args)

    def broker(self, status, volume=0, sysid="123"):
        self.orders = [Row(m_strRemark=self.sent[-1][9], m_nOrderStatus=status,
                           m_strOrderSysID=sysid, m_nVolumeTraded=volume)]


def test_stock_preserves_odd_lot_and_no_buy_operation():
    h = Harness()
    h.controller.poll(100)
    assert h.sent[0][:7] == (24, 1101, "test", "000001.SZ", 11, 10.0, 507)


@pytest.mark.parametrize("code,market,qty", [
    ("510300", "SH", 500), ("520590", "SH", 100), ("581000", "SH", 200),
    ("159998", "SZ", 900), ("118001", "SH", 17), ("123001", "SZ", 20),
])
def test_cash_account_sells_etf_and_listed_convertible_bond_in_position_units(code, market, qty):
    h = Harness(positions=[stock(qty, qty, code, market)])
    h.controller.poll(100)
    assert h.sent[0][:7] == (24, 1101, "test", f"{code}.{market}", 11, 10.0, qty)


def test_cash_account_reports_unsupported_residual_and_continues_with_eligible_stock(capsys):
    h = Harness(positions=[stock(100, 100, "718510", "SH"), stock(300, 300)])
    h.controller.poll(100)
    assert len(h.sent) == 1 and h.sent[0][3] == "000001.SZ"
    assert "SKIP_POSITION account=****test 718510.SH" in capsys.readouterr().out

    h.broker(56, 300)
    h.positions = [stock(100, 100, "718510", "SH")]
    h.controller.poll(103)
    assert h.controller.done and len(h.sent) == 1
    output = capsys.readouterr().out
    assert "ROUND_DONE" in output and "718510.SH" in output


def test_stock_without_buy_side_size_waits_and_requests_a_tick_backfill():
    h = Harness()
    now = datetime(2026, 12, 9, 10).timestamp()
    h.quote.update(time=int(now * 1000), bidVol=[0])
    h.controller.poll(now)
    assert not h.sent and not h.controller.done and len(h.downloads) == 1


def test_live_subscription_can_replace_stale_snapshot():
    h = Harness("FUTURE", [future()])
    callbacks = {}
    now = datetime(2026, 12, 9, 10).timestamp()

    def subscribe(code, period, adjustment, result, callback):
        assert (period, adjustment, result) == ("tick", "none", "dict")
        callbacks[code] = callback
        return 1

    h.context.subscribe_quote = subscribe
    h.quote["time"] = int((now - 60) * 1000)
    h.controller.poll(now)
    assert not h.sent
    assert len(h.downloads) == 1
    callbacks["rb2701.SF"]({"RB2701.SF": {**h.quote, "time": int((now + 3) * 1000)}})
    h.controller.poll(now + 3)
    assert h.sent[0][:7] == (6, 1101, "test", "rb2701.SF", 11, 10.0, 1)


def test_expired_futures_quote_downloads_recent_ticks_with_cooldown():
    h = Harness("FUTURE", [future()])
    now = datetime(2026, 12, 9, 10, 5).timestamp()

    h.controller.poll(now)
    h.controller.poll(now + 2)
    assert h.downloads == [("rb2701.SF", "tick", "20261209100000", "20261209100500")]
    assert not h.sent and not h.controller.done

    h.controller.poll(now + 60)
    assert h.downloads[-1] == ("rb2701.SF", "tick", "20261209100100", "20261209100600")
    assert len(h.downloads) == 2 and not h.sent


@pytest.mark.parametrize("age, size, expected", [(1, 4, True), (35, 4, False), (1, 0, False)])
def test_backfill_readback_only_uses_current_tick_with_size(age, size, expected, capsys):
    h = Harness("FUTURE", [future()])
    now = datetime(2026, 12, 9, 14, 24).timestamp()
    h.quote["time"] = int((now - 100) * 1000)
    tick = {**h.quote, "time": int((now - age) * 1000), "bidPrice": [9.0], "bidVol": [size]}

    def get_market_data_ex(fields, codes, **kwargs):
        assert fields == ["time", "bidPrice", "askPrice", "bidVol", "askVol"]
        assert codes == ["rb2701.SF"]
        assert kwargs["period"] == "tick" and kwargs["count"] == 1
        assert not kwargs["fill_data"] and not kwargs["subscribe"]
        return {"RB2701.SF": pd.DataFrame([tick])}

    h.context.get_market_data_ex = get_market_data_ex
    h.controller.poll(now)
    assert not h.sent
    h.controller.poll(now + 3)
    assert bool(h.sent) is expected
    if expected:
        assert h.sent[0][5:7] == (9.0, 1)
        assert "quote=tick_readback" in capsys.readouterr().out


def test_backfilled_tick_is_checked_again_at_submit():
    h = Harness("FUTURE", [future()])
    now = datetime(2026, 12, 9, 14, 24).timestamp()
    data = {"rb2701.SF": pd.DataFrame([{**h.quote, "time": int((now - 28) * 1000)}])}
    h.context.get_market_data_ex = lambda *args, **kwargs: data
    h.controller.poll(now)
    assert h.controller.backfilled_ticks
    h.controller.poll(now + 3)
    assert not h.sent


def test_failed_subscription_retries_and_push_survives_snapshot_error():
    h = Harness("FUTURE", [future()])
    callbacks = []
    now = datetime(2026, 12, 9, 10).timestamp()

    def subscribe(code, period, adjustment, result, callback):
        callbacks.append(callback)
        return -1 if len(callbacks) == 1 else 2

    def snapshot_unavailable(codes):
        raise RuntimeError("market snapshot temporarily unavailable")

    h.context.subscribe_quote = subscribe
    h.context.get_full_tick = snapshot_unavailable
    h.controller.poll(now)
    h.controller.poll(now + 2)
    assert len(callbacks) == 1 and not h.sent

    h.controller.poll(now + 30)
    assert len(callbacks) == 2 and not h.sent
    callbacks[-1]({"RB2701.SF": {**h.quote, "time": int((now + 32) * 1000)}})
    h.controller.poll(now + 32)
    assert len(h.sent) == 1 and len(callbacks) == 2


def test_futures_without_size_at_best_price_waits():
    h = Harness("FUTURE", [future(direction=49)])
    now = datetime(2026, 12, 9, 10).timestamp()
    h.quote["time"] = int(now * 1000)
    h.quote["askVol"] = [0]
    h.controller.poll(now)
    assert not h.sent and not h.controller.done


@pytest.mark.parametrize("direction,operation,price", [(48, 6, 10), (49, 8, 11)])
def test_futures_direction_and_can_close(direction, operation, price):
    h = Harness("FUTURE", [future(qty=8, available=3, direction=direction)])
    h.controller.poll(100)
    assert h.sent[0][0] == operation
    assert h.sent[0][5:7] == (price, 1)
    assert sum(h.controller.remaining.values()) == 3


def test_locked_stock_is_not_reported_flat(capsys):
    h = Harness(positions=[stock(500, 0)])
    h.controller.poll(100)
    assert not h.sent and h.controller.done
    assert "500" in capsys.readouterr().out


@pytest.mark.parametrize("position,kind", [(future(hedge=51), "FUTURE"), (future(direction=99), "FUTURE")])
def test_unsupported_instrument_or_hedge_sends_nothing(position, kind):
    h = Harness(kind, [position])
    with pytest.raises(ValueError):
        h.controller.poll(100)
    assert not h.sent


@pytest.mark.parametrize("value", [-1, 1.5, float("nan"), float("inf")])
def test_invalid_quantity(value):
    with pytest.raises(ValueError):
        core.integer(value)


@pytest.mark.parametrize("change", [dict(time=1000), dict(bidPrice=[0]), dict(bidPrice=[20]), dict(bidPrice=[10.5])])
def test_bad_quote_does_not_send(change):
    h = Harness()
    h.quote.update(change)
    h.controller.poll(100)
    assert not h.sent and not h.controller.done


def test_pending_and_missing_routing_never_duplicate():
    h = Harness()
    h.controller.poll(100)
    h.controller.poll(103)
    with pytest.raises(ValueError, match="routing"):
        h.controller.poll(111)
    assert len(h.sent) == 1


@pytest.mark.parametrize("status", [49, 50, 55, 99])
def test_existing_or_unknown_order_blocks(status):
    h = Harness()
    h.orders = [Row(m_nOrderStatus=status)]
    with pytest.raises(ValueError, match="Existing"):
        h.controller.poll(100)
    assert not h.sent and not h.controller.done


def test_partial_fill_is_not_resent():
    h = Harness()
    h.controller.poll(100)
    h.broker(55, 200)
    h.controller.poll(103)
    assert len(h.sent) == 1
    h.broker(53, 200)
    with pytest.raises(ValueError, match="partially"):
        h.controller.poll(105)
    assert len(h.sent) == 1


def test_fill_waits_for_position_then_closes_next_single_lot():
    h = Harness("FUTURE", [future()])
    h.controller.poll(100)
    h.broker(56, 1)
    h.controller.poll(103)
    assert len(h.sent) == 1
    h.positions = [future(1, 1)]
    h.controller.poll(105)
    assert len(h.sent) == 2 and all(o[0] == 6 and o[6] == 1 for o in h.sent)


def test_batch_guard_blocks_restart():
    h = Harness()
    h.controller.poll(100)
    another = core.FlattenController(h.context, "test", "STOCK", "FLAT_TEST", "batch1", h.api)
    with pytest.raises(ValueError, match="batch already"):
        another.poll(105)
    assert len(h.sent) == 1


def test_persistence_failure_sends_nothing():
    h = Harness()
    h.api["save"] = lambda key, value: (1, "failed")
    with pytest.raises(ValueError, match="guard"):
        h.controller.poll(100)
    assert not h.sent


@pytest.mark.parametrize("name", ["flatten_stock_qmt", "flatten_futures_qmt"])
def test_embedded_sources_are_standalone_and_equal(name):
    text = (HERE / (name + ".py")).read_text(encoding="utf-8")
    source = (HERE / "flatten_core.py").read_text(encoding="utf-8")
    start, end = "# FLATTEN_CORE-BEGIN", "# FLATTEN_CORE-END"
    assert text.split(start)[1].split(end)[0] == source.split(start)[1].split(end)[0]
    assert 'DRY_RUN = False' in text and 'globals().get("account"' in text
    compile(text, name, "exec")
    compile((HERE / (name + "_gbk.py")).read_bytes(), name, "exec")
