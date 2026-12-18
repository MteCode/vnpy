"""Lightweight intraday capture. Daily reconciliation stays in archive.py."""

import logging
from datetime import datetime

if __package__:
    from .archive import HOME, STOCK, connect, evidence, parse, save, retention
else:
    from archive import HOME, STOCK, connect, evidence, parse, save, retention


def main():
    now = datetime.now()
    if now.weekday() >= 5 or not "0900" <= now.strftime("%H%M") <= "1535":
        return 0
    db = connect()
    try:
        logging.basicConfig(
            filename=HOME / "archive.log",
            level=logging.INFO,
            format="%(asctime)s %(message)s",
        )
        errors = evidence.fixed(db, STOCK, parse, save)
        logging.info("Intraday CSV collection errors %s", errors)
        return int(bool(errors))
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(retention.tracked(HOME, "collect", main))
