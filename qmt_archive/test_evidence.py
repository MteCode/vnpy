import hashlib
import zlib
import pytest
from qmt_archive import archive as a, evidence as e


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "ACCOUNT_HASH", hashlib.sha256(b"test").hexdigest()[:16])
    handle = a.connect(tmp_path)
    yield handle
    handle.close()


def test_fixed(db, tmp_path):
    path = tmp_path / "Deal.csv"
    header = "资金账号,成交日期,证券代码,合同编号,成交编号,成交金额,成交数量,成交价格,操作,手续费,投资备注\n"
    line = "test,20261218,A,1,2,100,10,10,买入,1.50,ashare20w\n"
    path.write_bytes((header + line + line.replace("test", "other")).encode("gbk"))
    a.save(
        db,
        "stock",
        "1162",
        "Deal",
        "20261218",
        "A|1|2",
        "20990101000000",
        {"操作": "买入", "成交金额": "100.00", "成交价格": "10", "成交数量": "10"},
    )
    db.commit()
    for _ in range(2):
        assert not e.fixed(db, tmp_path, a.parse, a.save)
    records = a.load(db, "stock", "1162", "Deal")["20261218"]
    assert len(records) == 1 and records[0][2]["手续费"] == "1.50"
    path.write_bytes((header + line.replace("100", "101")).encode("gbk"))
    assert e.fixed(db, tmp_path, a.parse, a.save) == ["Deal.csv"]
    assert records == a.load(db, "stock", "1162", "Deal")["20261218"]
    path.write_bytes(b"partial")
    assert e.fixed(db, tmp_path, a.parse, a.save) == ["Deal.csv"]


def test_capture(db, tmp_path):
    folder = tmp_path / "userdata/log"
    folder.mkdir(parents=True)
    p = folder / "XtClient_FormulaOutput_20261218.log"
    for data in [b"abc", b"abc", b"abcd"]:
        p.write_bytes(data)
        e.capture(db, tmp_path, "20261218")
    assert sorted(
        zlib.decompress(b) for (b,) in db.execute("select compressed from evidence")
    ) == [b"abc", b"abcd"]


def test_order(db):
    for stamp, state in [("093000", "已报"), ("093002", "已撤"), ("093000", "已报")]:
        e.record(
            db,
            a.save,
            "Order",
            {
                "资金账号": "test",
                "委托日期": "20261218",
                "证券代码": "A",
                "合同编号": "3",
                "委托时间": "09:30:00",
                "委托状态": state,
                "成交数量": "0",
            },
            "20261218" + stamp,
        )
    assert db.execute("select count(*) from trade_events").fetchone() == (2,)
    assert a.load(db, "stock", "1162", "Order")["20261218"][0][2]["委托状态"] == "已撤"
