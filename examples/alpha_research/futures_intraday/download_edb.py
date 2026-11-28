"""Resumeable public EDB downloads. No credentials, account access or orders."""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://edb.shinnytech.com/md/kline"


def fetch(symbol, period, start, end, directory):
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{symbol.replace('.', '_')}_{period}_{start:%Y%m%d}_{end:%Y%m%d}"
    parquet, metadata = directory / (name + ".parquet"), directory / (name + ".json")
    if parquet.exists() and metadata.exists():
        return pd.read_parquet(parquet)
    params = {"symbol": symbol, "period": period, "start_time": start.strftime("%Y-%m-%d 00:00:00"),
              "end_time": end.strftime("%Y-%m-%d 23:59:59")}
    response = requests.get(URL, params=params, timeout=(10, 45))
    response.raise_for_status()
    data = pd.read_csv(io.StringIO(response.text))
    required = {"datetime_nano", "open", "high", "low", "close", "volume"}
    if not required.issubset(data.columns):
        raise ValueError(f"Unexpected EDB schema for {symbol}")
    if not data.empty:
        data["source_time"] = pd.to_datetime(data.datetime_nano, unit="ns", utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        data["source_symbol"] = symbol
        if data.source_time.duplicated().any():
            raise ValueError(f"Duplicate timestamps for {symbol}")
        data = data.sort_values("source_time")
    record = {"endpoint": URL, "params": params, "rows": len(data),
              "downloaded_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
              "sha256": hashlib.sha256(response.content).hexdigest()}
    data.to_parquet(parquet, index=False)
    metadata.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"downloaded {name}: {len(data)} rows", flush=True)
    time.sleep(0.2)
    return data


def download(start, end, output, product="rb"):
    # Fixed standard delivery cycle, declared before performance is inspected.
    if product == "rb":
        exchange = "SHFE"
        symbols = ["SHFE.rb2601", "SHFE.rb2605", "SHFE.rb2610", "SHFE.rb2701"]
    elif product == "m":
        exchange = "DCE"
        symbols = ["DCE.m2601", "DCE.m2605", "DCE.m2609", "DCE.m2701"]
    else:
        raise ValueError("Supported research products: rb, m")
    daily = []
    for symbol in symbols:
        part = fetch(symbol, 86400, start - pd.Timedelta(days=7), end, output / "raw")
        if not part.empty:
            part["day"] = part.source_time.dt.normalize()
            daily.append(part)
    if not daily:
        raise ValueError("No daily data returned; cannot select execution contracts")
    daily = pd.concat(daily, ignore_index=True)
    # Prior trading day's volume selects the next observed day's contract.
    eligible = daily[daily.volume > 0].sort_values(["day", "volume", "source_symbol"])
    ranking = eligible.groupby("day").tail(1).set_index("day")["source_symbol"]
    mapping = pd.DataFrame({"day": ranking.index, "source_symbol": ranking.shift(1).values,
                            "selection_asof": pd.Series(ranking.index, index=ranking.index).shift(1).values})
    mapping = mapping.dropna()
    mapping["selection_asof"] += pd.Timedelta(hours=16)
    mapping = mapping[mapping.day.between(start, end)]
    mapping.to_parquet(output / "execution_mapping.parquet", index=False)
    daily.to_parquet(output / "daily.parquet", index=False)
    minutes = []
    for symbol, dates in mapping.groupby("source_symbol"):
        first, last = dates.day.min(), dates.day.max()
        for left in pd.date_range(first, last, freq="7D"):
            right = min(left + pd.Timedelta(days=6), last)
            part = fetch(symbol, 60, left, right, output / "raw")
            if not part.empty:
                minutes.append(part)
    if not minutes:
        raise ValueError("No minute data returned")
    data = pd.concat(minutes, ignore_index=True)
    data["day"] = data.source_time.dt.normalize()
    data = data.merge(mapping, on=["day", "source_symbol"], how="inner", validate="many_to_one")
    clock = data.source_time.dt.strftime("%H:%M")
    daytime = clock.between("09:00", "10:14") | clock.between("10:30", "11:29") | clock.between("13:30", "14:59")
    data = data[daytime].copy()
    # EDB timestamps are bar START times (09:00..14:59). Engine uses END times.
    data["datetime"] = data.source_time + pd.Timedelta(minutes=1)
    data["vt_symbol"] = data.source_symbol.str.removeprefix(exchange + ".") + "." + exchange
    data = data.sort_values("datetime")
    if data.datetime.duplicated().any():
        raise ValueError("Multiple execution bars for one timestamp")
    counts = data.groupby("day").size()
    complete_days = counts[counts == 225].index
    coverage = mapping.copy()
    coverage["bars"] = coverage.day.map(counts).fillna(0).astype(int)
    coverage["complete_day"] = coverage.day.isin(complete_days)
    coverage.to_csv(output / "coverage.csv", index=False)
    data.to_parquet(output / "daytime_all.parquet", index=False)
    complete = data[data.day.isin(complete_days)].copy()
    complete.to_parquet(output / "bars.parquet", index=False)
    report = {"product": product, "exchange": exchange,
              "requested_start": str(start.date()), "requested_end": str(end.date()),
              "first_actual": str(data.datetime.min()), "last_actual": str(data.datetime.max()),
              "rows": len(data), "complete_rows": len(complete), "mapped_days": len(mapping),
              "complete_days": len(complete_days), "incomplete_or_missing_days": int((~coverage.complete_day).sum()),
              "uncovered_tail_calendar_days": int((end - data.day.max()).days),
              "symbols": sorted(data.vt_symbol.unique()), "mapping_rule": "previous observed trading day volume",
              "price_limits_available": False,
              "note": "No assumed exchange limits. Reject flat bars in preliminary execution; broker parameters unverified."}
    (output / "download_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2025-12-01")
    parser.add_argument("--end", default="2026-11-27")
    parser.add_argument("--product", choices=["rb", "m"], default="rb")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data" / "edb_rb")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.product == "m" and args.output == Path(__file__).parent / "data" / "edb_rb":
        parser.error("For m set --output explicitly to avoid overwriting rb data")
    download(pd.Timestamp(args.start), pd.Timestamp(args.end), args.output, args.product)


if __name__ == "__main__":
    main()
