"""Run separately so a quote connection timeout cannot block historical replay."""

import json
import re
from datetime import datetime, timedelta
from pathlib import Path


def update(root, xt, now):
    if Path(xt.get_data_dir()).resolve() != root.resolve():
        return {"status": "wrong_cache"}
    pattern = re.compile(r"(rb|hc|bu|fu)[0-9]{4}")
    codes = sorted(
        p.stem + ".SF"
        for p in (root / "SF" / "300").glob("*.DAT")
        if pattern.fullmatch(p.stem) and p.stem[-4:] >= now.strftime("%y%m")
    )
    if not codes:
        return {"status": "no_contracts"}
    start = (now - timedelta(days=14)).strftime("%Y%m%d000000")
    end = now.strftime("%Y%m%d%H%M%S")
    sent = {}
    for freq in ("5m", "1m", "1d"):
        sent[freq] = bool(xt.download_history_data2(codes, freq, start, end))
    return {"status": "requested", "symbols": len(codes), "response": sent}


if __name__ == "__main__":
    try:
        from xtquant import xtdata

        state = update(
            next(Path("D:/QH-QMT").glob("*/datadir")), xtdata, datetime.now()
        )
    except Exception as e:
        state = {"status": "unavailable", "error": type(e).__name__}
    print(json.dumps(state))
