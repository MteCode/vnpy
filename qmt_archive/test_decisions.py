import zlib
from decimal import Decimal as D
from qmt_archive import positions, decisions


def test_opening():
    snap = {
        "总市值": "195954",
        "positions": {
            "a": {"市值": "195954", "当前拥股": "100", "持仓成本": "181769.59"},
            "b": {"当前拥股": "0", "持仓成本": "-200"},
        },
    }
    start = positions.opening_gain(snap)
    assert start == D("14184.41")
    assert positions.ratio(start + D("692.47"), 200000) == "+7.44%"
    del snap["positions"]["a"]["持仓成本"]
    assert positions.opening_gain(snap) is None


def test_frame():
    payload = (
        "ashare20w|20261218104401000000|20261217|002890.SZ|BUY|"
        + "补仓".encode().hex()
        + "|9|1300|11.93|11.82"
    )
    frame = f"DA1|{payload}#{len(payload)}:{zlib.adler32(payload.encode()):08x}!"
    ev = list(decisions.events("20261218", frame))
    assert ev[0][4] == "补仓" and ev[0][9] == 9
    assert not list(decisions.events("20261218", frame.replace("1300", "1400")))
    assert not list(decisions.events("20261217", frame))


def test_legacy():
    ev = list(
        decisions.events(
            "20261218",
            "[ashare20w] ?301616.SZ 600 股，最新价 32.19，限?31.81（排名掉出前15?",
        )
    )
    o = {
        "买卖标记": "限价卖出",
        "证券代码": "301616",
        "委托量": "600",
        "委托价格": "31.81",
    }
    assert decisions.match(o, ev)[4] == "排名掉出前15"
    assert decisions.match(o, ev * 2) is None
    assert decisions.match(dict(o, 委托量="700"), ev) is None


def test_partial():
    f = {"操作": "卖出", "成交数量": "200", "成交金额": "1300", "手续费": "2"}
    old = {"当前拥股": "500", "持仓成本": "2500"}
    assert decisions.outcome(f, old, {"当前拥股": "300"}, [f]) == ("已实现", D("298"))
    assert decisions.outcome(f, old, {}, [f])[1] is None
