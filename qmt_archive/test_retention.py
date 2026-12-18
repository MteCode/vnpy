import pytest
from qmt_archive import archive, retention as keep


def test_frozen_attachments_and_reports(tmp_path):
    (tmp_path / "scores").mkdir()
    score = tmp_path / "scores" / "20261218.csv"
    link = '<a href="scores/20261218.csv">scores</a><a href="equity.csv">equity</a>'
    paths = []
    for suffix in ("old", "new"):
        score.write_text(suffix)
        (tmp_path / "equity.csv").write_text(suffix)
        (tmp_path / "latest.html").write_text(link + suffix)
        paths.append(keep.freeze(tmp_path, "20261218_120000_" + suffix))
    assert len(set(paths)) == 2
    for path, suffix in zip(paths, ("old", "new"), strict=True):
        assert path.read_text().endswith(suffix)
        assert (path.parent / "equity.csv").read_text() == suffix
        assert (path.parent / path.read_text().split('"')[1]).read_text() == suffix


def test_period_versions_and_evidence(tmp_path):
    db = archive.connect(tmp_path)
    try:
        for d, mv in [("20261231", 100), ("20270101", 120), ("20270104", 108)]:
            p = {
                "证券名称": "测试",
                "当前拥股": "10",
                "市值": str(mv),
                "持仓成本": "99",
            }
            archive.save(
                db,
                "stock",
                "1162",
                "Snapshot",
                d,
                "",
                d + "153000",
                {
                    "总市值": str(mv),
                    "交易日": d,
                    "手续费": "0",
                    "positions": {"000001": p},
                },
            )
        archive.calculate(db, "stock", "1162")
        (tmp_path / "execution_audit.csv").write_text("交易日\n", encoding="utf8")
        root = tmp_path / "history"
        for t in ["20270104_160000", "20270104_170000"]:
            keep.period_reports(db, tmp_path, t, archive.load)
        assert len(list(root.glob("daily/*/*.html"))) == 3
        assert len(list(root.glob("weekly/*/*.html"))) == 2
        assert len(list(root.glob("monthly/*/*.html"))) == 2
        assert keep.week("20270101") == "2026-W53"
        old = next(root.glob("weekly/2026-W53/*.html"))
        before = old.read_bytes()
        assert "+20.00 元" in before.decode()
        name = "XtClient_FormulaOutput_20270101.log"
        for raw in (b"first", b"first", b"second"):
            archive.evidence.preserve(db, "20270101", name, "20270101120001", raw)
            keep.export_logs(db, root)
        assert sorted(p.read_bytes() for p in root.glob("strategy/*/*.log")) == [
            b"first",
            b"second",
        ]
        keep.period_reports(db, tmp_path, "20270105_080000", archive.load)
        assert len(list(root.glob("weekly/2026-W53/*.html"))) == 2
        assert old.read_bytes() == before
    finally:
        db.close()


def test_task_log_keeps_failed_and_successful_runs(tmp_path, monkeypatch):
    from unittest.mock import Mock

    clock = Mock()
    clock.now.return_value = keep.datetime(2026, 12, 18, 15, 45)
    monkeypatch.setattr(keep, "datetime", clock)
    assert keep.tracked(tmp_path, "archive", lambda: 0) == 0
    with pytest.raises(ZeroDivisionError):
        keep.tracked(tmp_path, "archive", lambda: 1 / 0)
    logs = [
        p.read_text(encoding="utf8") for p in tmp_path.glob("history/tasks/*/*.log")
    ]
    assert len(logs) == 2
    assert any("exit=0" in t for t in logs)
    assert any("FAILED archive" in t for t in logs)
