from contextlib import closing
from datetime import datetime
import sqlite3

import pytest

from qmt_archive import monitor as m


BASE = "http://127.0.0.1:8765"


def test_heartbeat():
    rows = m.log_rows(
        "2026-12-18 15:30:26,000 output = [ashare20w] HEARTBEAT account=OK stopped=0 nav_day=20261218 unsaved=0 phase=idle ranks=4422\n2026-12-18 15:39:10,111 [ashare20w] 下次调仓 20261225"
    )
    now = datetime(2026, 12, 18, 15, 40)
    assert m.heartbeat(rows, now)["state"] == "心跳正常"
    assert m.heartbeat(rows, now)["next"] == "20261225"
    assert m.heartbeat(rows, now.replace(hour=16))["state"] == "心跳超时"
    assert m.heartbeat([], now)["state"] == "未知"
    assert "12345678" not in m.clean("账号 12345678")
    assert "demo123" not in m.clean("密码：demo123")


def test_routes_restricted():
    with m.app.test_client() as c:
        assert c.get("/", base_url=BASE).status_code == 200
        assert c.get("/", base_url="http://outside.local:8765").status_code == 403
        assert c.post("/api/overview", base_url=BASE).status_code == 405
        assert (
            c.get(
                "/api/overview", base_url=BASE, headers={"Sec-Fetch-Site": "cross-site"}
            ).status_code
            == 403
        )
        assert c.get("/history.sqlite3", base_url=BASE).status_code == 404
        assert c.get("/api/logs/notaday", base_url=BASE).status_code == 404


def test_readonly_overlay(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "DB", tmp_path / "history.sqlite3")
    monkeypatch.setattr(m.a, "STOCK", tmp_path)
    monkeypatch.setattr(m, "CLIENT", tmp_path)
    monkeypatch.setattr(m.a, "HOME", tmp_path)
    with closing(m.a.connect(tmp_path)) as db:
        m.decisions.collect(db)
        for day, price in [("20261203", 10), ("20261204", 11)]:
            snap = {
                "总市值": price * 100,
                "交易日": day,
                "手续费": 0,
                "positions": {
                    "000001": {
                        "证券名称": "样本",
                        "当前拥股": 100,
                        "市值": price * 100,
                        "持仓成本": 900,
                    }
                },
            }
            m.a.save(db, "stock", "1162", "Snapshot", day, "", day + "153000", snap)
        db.commit()
    with closing(m.readonly()) as ro, closing(sqlite3.connect(":memory:")) as mem:
        with pytest.raises(sqlite3.OperationalError):
            ro.execute("delete from records")
        report = m.overview(ro, mem, datetime(2026, 12, 4, 15, 31))
        assert report["opening"] == 100 and report["rows"][-1][3] == 100
        assert report["held"][0]["持仓盈亏"] == 200
        assert not report["live"]
        assert ro.execute("select count(*) from daily").fetchone()[0] == 0


def test_snapshot_pair(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setattr(
        m.evidence, "ACCOUNT_HASH", hashlib.sha256(b"fake").hexdigest()[:16]
    )
    now = datetime(2026, 12, 18, 10, 15)
    (tmp_path / "Account-20261218_101500.csv").write_text(
        "资金账号,交易日,总资产,总市值,今日盈亏,手续费\nfake,20261218,500,120,1,0\n",
        encoding="gbk",
    )
    path = tmp_path / "PositionStatics-20261218_101500.csv"
    src = "资金账号,证券代码,市值,当前拥股\nfake,000001,120,10\n"
    path.write_text(src.replace("120", "100"), encoding="gbk")
    assert m.current_pair(tmp_path, now) is None
    path.write_text(src, encoding="gbk")
    assert m.current_pair(tmp_path, now)[0] == "20261218101500"
