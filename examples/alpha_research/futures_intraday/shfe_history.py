"""Public market data only. Run manually, cache completed SHFE daily partitions."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import time

import pandas as pd
import tushare as ts
from tushare.util.upass import get_token

OUT = Path(__file__).resolve().parent / "data" / "shfe_history"
START = "20211201"
REGEX = r"(RB|HC|BU|FU)[0-9]{4}\.SHF"


def query(name, **kw):
    for attempt in range(3):
        try:
            api = ts.pro_api(token=get_token(), timeout=15)
            api._DataApi__http_url = "https://api.waditu.com/dataapi"
            time.sleep(0.55)
            return api.query(name, **kw)
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(name + " failed: " + type(exc).__name__) from None
            time.sleep(2**attempt)


def daily(days):
    path = OUT / "daily" / (days[0] + "_" + days[-1] + ".parquet")
    if path.is_file():
        return pd.read_parquet(path)
    d = query("fut_daily", exchange="SHFE", start_date=days[0], end_date=days[-1])
    if len(d) >= 2000:
        mid = len(days) // 2
        if not mid:
            raise ValueError("daily response limit")
        d = pd.concat([daily(days[:mid]), daily(days[mid:])])
    d = d[d.ts_code.str.fullmatch(REGEX)].copy()
    if d.duplicated(["trade_date", "ts_code"]).any():
        raise ValueError("duplicate contract day")
    if set(d.trade_date) == set(days):
        d.to_parquet(path, index=False)
    return d


def main():
    (OUT / "daily").mkdir(parents=True, exist_ok=True)
    end = date.today().strftime("%Y%m%d")
    calendar = query(
        "trade_cal", exchange="SHFE", start_date=START, end_date=end, is_open="1"
    )
    contracts = query(
        "fut_basic",
        exchange="SHFE",
        fut_type="1",
        fields="ts_code,symbol,fut_code,multiplier,trade_unit,per_unit,list_date,delist_date,last_ddate",
    )
    contracts = contracts[
        contracts.ts_code.str.fullmatch(REGEX)
        & (contracts.delist_date >= START)
        & (contracts.list_date <= end)
    ]
    contracts.to_csv(OUT / "contracts.csv", index=False, encoding="utf-8-sig")
    calendar.to_csv(OUT / "calendar.csv", index=False)
    days = sorted(calendar.cal_date.unique())
    chunks = [days[i : i + 6] for i in range(0, len(days), 6)]
    with ThreadPoolExecutor(3) as pool:
        frames = []
        for i, frame in enumerate(pool.map(daily, chunks), 1):
            frames.append(frame)
            if i % 40 == 0:
                print(i, len(chunks), flush=True)
    data = pd.concat(frames, ignore_index=True).sort_values(["trade_date", "ts_code"])
    data["product"] = data.ts_code.str[:-8]
    data.to_parquet(OUT / "daily.parquet", index=False)
    print(
        data.groupby("product").agg(
            {"ts_code": "nunique", "trade_date": ["min", "max", "nunique", "size"]}
        )
    )


if __name__ == "__main__":
    main()
