"""Read-only local capability inventory; no login, account query or order calls."""
import argparse
import importlib.util
import json
import sqlite3
from datetime import datetime
from pathlib import Path


def audit(database=None, qmt_datadir=None):
    database = database or Path.home() / ".vntrader" / "database.db"
    result = {"checked_at": datetime.now().astimezone().isoformat(),
              "modules": {name: importlib.util.find_spec(name) is not None for name in
                          ["vnpy_ctastrategy", "vnpy_ctabacktester", "vnpy_ctp", "xtquant", "sklearn"]},
              "futures_database_overview": [], "qmt_futures_files": {}}
    if database.exists():
        connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT symbol,exchange,interval,count,start,end FROM dbbaroverview "
                "WHERE exchange IN ('SHFE','DCE','CZCE','CFFEX','INE','GFEX')"
            ).fetchall()
            result["futures_database_overview"] = [dict(row) for row in rows]
        finally:
            connection.close()
    if qmt_datadir:
        for market in ["SF", "DF", "ZF", "IF", "INE", "GF"]:
            path = qmt_datadir / market / "60"
            result["qmt_futures_files"][market] = len(list(path.glob("*.DAT"))) if path.exists() else 0
    result["status"] = "data_found_needs_validation" if (
        result["futures_database_overview"] or any(result["qmt_futures_files"].values())
    ) else "waiting_for_futures_minute_data"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--qmt-datadir", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "environment.json")
    args = parser.parse_args()
    report = audit(args.database, args.qmt_datadir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
