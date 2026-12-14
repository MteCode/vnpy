from pathlib import Path
import pandas as pd

from qh_open import raw
from shfe_history import OUT


def schedule(data, cal):
    """One instrument per product using only the prior SHFE trading day's volume."""
    targets = cal[["cal_date", "pretrade_date"]].copy()
    targets = targets[targets.cal_date >= "20220101"]
    universe = data.merge(targets, left_on="trade_date", right_on="pretrade_date")
    elig = universe[
        (universe.vol > 0) & (universe.ts_code.str[2:6] > universe.cal_date.str[2:6])
    ]
    picks = elig.sort_values(
        ["vol", "ts_code"], ascending=[False, True]
    ).drop_duplicates(["cal_date", "product"])
    grid = pd.MultiIndex.from_product(
        [sorted(targets.cal_date), ["RB", "HC", "BU", "FU"]],
        names=["cal_date", "product"],
    ).to_frame(index=False)
    result = grid.merge(
        picks[["cal_date", "product", "trade_date", "ts_code", "vol", "oi"]], how="left"
    )
    return result.rename(
        columns={"trade_date": "selected_asof", "vol": "prev_volume", "oi": "prev_oi"}
    )


def complete_days(times, minutes):
    hh = times.hour * 60 + times.minute
    ok = (
        ((hh > 540) & (hh <= 615))
        | ((hh > 630) & (hh <= 690))
        | ((hh > 810) & (hh <= 900))
    ) & (hh % minutes == 0)
    counts = times[ok].drop_duplicates().normalize().value_counts()
    return set(counts[counts == 225 // minutes].index.strftime("%Y%m%d"))


def check():
    d = pd.read_parquet(OUT / "daily.parquet")
    cal = pd.read_csv(OUT / "calendar.csv", dtype=str)
    c = pd.read_csv(OUT / "contracts.csv", dtype=str)
    print(
        "duplicates",
        d.duplicated(["ts_code", "trade_date"]).sum(),
        "unmapped",
        len(set(d.ts_code) - set(c.ts_code)),
    )
    print("missing fields", d[["vol", "oi", "settle", "close"]].isna().sum().to_dict())
    r = schedule(d, cal)
    root = next(Path("D:/QH-QMT").glob("*/datadir")) / "SF"
    rb = pd.read_parquet(
        Path(__file__).parent / "data/edb_rb/bars.parquet",
        columns=["datetime", "vt_symbol"],
    )
    edb = {
        k.split(".")[0]: complete_days(pd.DatetimeIndex(v.datetime), 1)
        for k, v in rb.groupby("vt_symbol")
    }
    for col in ["local_5m", "local_1m", "edb_1m"]:
        r[col] = False
    for code, v in r.groupby("ts_code"):
        sym = code[:-4].lower()
        r.loc[v.index, "edb_1m"] = v.cal_date.isin(edb.get(sym, set()))
        for step in [1, 5]:
            p = root / str(60 * step) / (sym + ".DAT")
            if p.is_file():
                idx = pd.to_datetime(raw(p)[:, 0], unit="s") + pd.Timedelta(hours=8)
                r.loc[v.index, f"local_{step}m"] = v.cal_date.isin(
                    complete_days(idx, step)
                )
    r["need_1m"] = ~(r.local_1m | r.edb_1m)
    r["need_5m"] = ~r.local_5m & r.need_1m
    r.to_csv(OUT / "minute_plan.csv", index=False)
    print("unmapped days", r.ts_code.isna().sum())
    print(
        r.groupby("product").agg(
            {
                "ts_code": "nunique",
                "local_5m": "sum",
                "local_1m": "sum",
                "edb_1m": "sum",
                "need_1m": "sum",
                "need_5m": "sum",
            }
        )
    )
    print(r.tail(4).to_string(index=False))


if __name__ == "__main__":
    check()
