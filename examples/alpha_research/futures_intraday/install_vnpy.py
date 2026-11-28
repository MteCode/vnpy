"""Install the standalone CTA class and import downloaded day bars into vn.py.

No gateway is created. No account login or order path is called.
"""
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.database import get_database
from vnpy.trader.object import BarData
from vnpy.trader.setting import SETTINGS
from vnpy.trader.utility import TRADER_DIR, get_file_path

from build_delivery import build

HERE = Path(__file__).parent


def install():
    build()
    data = pd.read_parquet(HERE / "data/edb_rb/bars.parquet")
    if data.empty or data.duplicated(["vt_symbol", "source_time"]).any():
        raise ValueError("Empty or duplicate input bars")
    backup = HERE / "data/backups" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True, exist_ok=True)
    database_path = get_file_path(SETTINGS["database.database"] or "database.db")
    if database_path.exists():
        source = sqlite3.connect(database_path.resolve().as_uri() + "?mode=ro", uri=True)
        destination = sqlite3.connect(backup / "database.db")
        try:
            source.backup(destination)
        finally:
            source.close()
            destination.close()
    target = TRADER_DIR / "strategies/vnpy_intraday_channel.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.copy2(target, backup / target.name)
    shutil.copy2(HERE / "output/delivery/vnpy_intraday_channel.py", target)
    database = get_database()
    imported = []
    for symbol, frame in data.groupby("vt_symbol"):
        name, exchange = symbol.split(".")
        bars = [BarData(symbol=name, exchange=Exchange(exchange), interval=Interval.MINUTE,
                        datetime=row.source_time.to_pydatetime().replace(tzinfo=ZoneInfo("Asia/Shanghai")),
                        open_price=row.open, high_price=row.high, low_price=row.low,
                        close_price=row.close, volume=row.volume,
                        open_interest=getattr(row, "close_oi", 0), gateway_name="EDB_IMPORT")
                for row in frame.itertuples()]
        # Native vn.py bars use START times. Keep the end-time research parquet separate.
        existing = database.load_bar_data(name, Exchange(exchange), Interval.MINUTE, bars[0].datetime, bars[-1].datetime)
        expected = {b.datetime.replace(tzinfo=None): b for b in bars}
        for bar in existing:
            key = bar.datetime.astimezone(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)
            if key in expected:
                other = expected[key]
                if any(abs(getattr(bar, field) - getattr(other, field)) > 1e-6
                       for field in ["open_price", "high_price", "low_price", "close_price", "volume"]):
                    raise ValueError(f"Existing database has conflicting bars for {symbol} at {key}; backup retained")
        database.save_bar_data(bars)
        restored = database.load_bar_data(name, Exchange(exchange), Interval.MINUTE, bars[0].datetime, bars[-1].datetime)
        if len(restored) < len(bars):
            raise AssertionError("Database readback count mismatch")
        imported.append({"vt_symbol": symbol, "bars": len(bars),
                         "start": str(bars[0].datetime), "end": str(bars[-1].datetime)})
    report = {"strategy_installed": str(target), "database": str(database_path),
              "backup": str(backup), "imported": imported, "orders_submitted": 0}
    (HERE / "output/vnpy_installation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    install()
