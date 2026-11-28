"""Check existing Tushare credentials against tiny futures data requests.

Uses the installed SDK's configured endpoint. Never logs or persists the token.
"""
import json
from datetime import datetime
from pathlib import Path

import tushare as ts
from tushare.util.upass import get_token


def main():
    output = Path(__file__).parent / "output" / "tushare_probe"
    output.mkdir(parents=True, exist_ok=True)
    token = get_token()
    if not token:
        raise SystemExit("No existing Tushare token found; do not paste credentials in chat")
    api = ts.pro_api(token=token, timeout=15)
    requests = [
        ("daily", "fut_daily", {"ts_code": "RB2601.SHF", "start_date": "20251117", "end_date": "20251117"}),
        ("commodity_minutes", "ft_mins", {"ts_code": "RB2601.SHF", "freq": "1min",
                                           "start_date": "2025-11-17 09:00:00", "end_date": "2025-11-17 15:01:00"}),
        ("index_minutes", "ft_mins", {"ts_code": "IF2512.CFX", "freq": "1min",
                                       "start_date": "2025-11-17 09:00:00", "end_date": "2025-11-17 15:01:00"}),
    ]
    report = {"checked_at": datetime.now().astimezone().isoformat(), "checks": []}
    for label, endpoint, params in requests:
        row = {"check": label, "api": endpoint, "params": params}
        try:
            frame = api.query(endpoint, **params)
            row.update(status="ok" if not frame.empty else "empty_unconfirmed", rows=len(frame),
                       columns=list(frame.columns))
            if not frame.empty:
                frame.to_parquet(output / f"{label}.parquet", index=False)
                time_column = "trade_time" if "trade_time" in frame else "trade_date"
                if time_column in frame:
                    row["first"] = str(frame[time_column].min())
                    row["last"] = str(frame[time_column].max())
        except Exception as exc:
            row.update(status="error", message=str(exc).replace(token, "[REDACTED]")[:500])
        report["checks"].append(row)
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
