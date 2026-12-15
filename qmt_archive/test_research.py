import json

from qmt_archive.archive import connect, save, load, report
from qmt_archive.research import import_log, store_scores, attribute
from qmt_archive.replay import q


def test_complete_only(tmp_path, capsys):
    db = connect(tmp_path)
    factors = {
        "600000.SH": {"klow": 1.0, "ivol_60": 2.0},
        "000001.SZ": {"klow": 2.0, "ivol_60": 1.0},
    }
    base = q.score_table(factors, q.WEIGHTS)
    day = "20261215"
    q.emit_scores(day, "20261214", factors, dict(base), base)
    text = capsys.readouterr().out
    import_log(db, text.split("MF2|END")[0])
    assert not db.execute("select 1 from scores").fetchall()
    import_log(db, text + text)
    store_scores(db, day, "20261214", [("000001", 0, 0, {})], "日线回放")
    rows = db.execute("select code,factors,source from scores order by rank").fetchall()
    assert len(rows) == 2 and rows[0][2] == "QMT"
    assert json.loads(dict((r[0], r[1]) for r in rows)["600000"])["klow"] == -0.5
    report(db, tmp_path)
    assert (tmp_path / "scores" / (day + ".csv")).exists()
    db.close()


def test_same_payload_later_snapshot_and_fees(tmp_path):
    db = connect(tmp_path)
    for h in ("110000", "150500"):
        save(
            db,
            "stock",
            "1162",
            "Snapshot",
            "20261211",
            "",
            "20261211" + h,
            {"交易日": "20261211"},
        )
    assert load(db, "stock", "1162", "Snapshot")["20261211"][0][1].endswith("150500")
    trade = {"操作": "卖出", "成交金额": 100, "手续费": 0.2, "证券代码": "600000"}
    attribute(db, "20261211", {"600000": 90}, {"000001": 0}, [("", "", trade)], 9.79)
    assert (
        round(db.execute("select sum(pnl) from attribution").fetchone()[0], 2) == 9.79
    )
    assert (
        db.execute(
            "select pnl from attribution where code='费用及核对差额'"
        ).fetchone()[0]
        == -0.01
    )
    db.close()


def test_repair_old_repeated_text_only_when_unambiguous(tmp_path):
    db = connect(tmp_path)
    keys = "amihud_20,amount_20,"
    values = "00120034005600780123"
    log = (
        "MF1|BEGIN|20261215|20261214|1|"
        + keys
        + keys
        + "vol_5!MF1|1|600000|1.02|0.1|"
        + values[:12]
        + values[:12]
        + "!MF1|END|20261215|20261214!"
    )
    import_log(db, log)
    row = db.execute("select factors from scores").fetchone()
    assert list(json.loads(row[0])) == ["amihud_20", "amount_20", "vol_5"]
    db.close()


def test_mf2_checks_length_and_checksum(tmp_path):
    db = connect(tmp_path)
    begin = q.score_frame("BEGIN|20261215|20261214|1|amihud_20,amount_20,vol_5")
    record = q.score_frame("1|600000|1.02|0.1|001200340056")
    end = q.score_frame("END|20261215|20261214")
    import_log(db, begin + record.replace("0012", "0021") + end)
    assert not db.execute("select 1 from scores").fetchall()
    import_log(db, begin + record.replace("00120034", "0012003400120034") + end)
    assert db.execute("select code from scores").fetchall() == [("600000",)]
    db.close()
