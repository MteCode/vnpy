import unittest
from tempfile import TemporaryDirectory
from qmt_archive.archive import calculate, connect, save, report


class ArchiveTest(unittest.TestCase):
    def test_replay(self):
        with TemporaryDirectory() as root:
            from pathlib import Path

            db = connect(Path(root))

            def put(day, tm, kind, row):
                save(db, "stock", "1162", kind, day, "key", day + tm, row)

            def snap(day, tm, mv, pnl, qty):
                put(
                    day,
                    tm,
                    "Snapshot",
                    {
                        "交易日": day,
                        "总市值": mv,
                        "今日盈亏": pnl,
                        "手续费": 1,
                        "positions": {"A": {"当前拥股": qty}},
                    },
                )

            snap("20261210", "150100", 1000, 0, 100)
            snap("20261211", "133900", 1950, 0, 200)
            snap("20261214", "150100", 2100, 150, 200)
            for _ in range(2):
                put(
                    "20261211",
                    "093100",
                    "Deal",
                    {
                        "证券代码": "A",
                        "成交数量": 100,
                        "操作": "买入",
                        "成交金额": 1000,
                        "投资备注": "ashare20w",
                    },
                )
                calculate(db, "stock", "1162")
            self.assertEqual(
                db.execute("select count(*) from records").fetchone()[0], 4
            )
            rows = db.execute(
                "select pnl,equity,drawdown,note from daily order by day"
            ).fetchall()
            self.assertEqual(rows[1][0], -51)
            self.assertAlmostEqual(rows[1][2], -51 / 200000)
            self.assertEqual(rows[1][3], "次日反推")
            self.assertEqual(rows[2][1], 200099)
            report(db, Path(root))
            db.close()
