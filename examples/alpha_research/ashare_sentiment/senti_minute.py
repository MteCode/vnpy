"""
情绪龙头第二轮：把全市场 1 分钟线整理成「天 × 股票 × 241 分钟」的矩阵，供盘中规则逐日扫描

QMT 1 分钟线的时间是这根 K 线的结束时刻，每天 241 根：09:30（集合竞价）、09:31 ~ 11:30、13:01 ~ 15:00。
第 k 根：09:30 -> 0，11:30 -> 120，13:01 -> 121，15:00 -> 240。价格不复权，和清洗日线同口径。

运行：
    python senti_minute.py      # 写 alpha_lab/sentiment/minute/{open,high,close,amount}.f32 和 meta.json
"""

import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from senti_data import LAB_ROOT, OUT

MINUTE_DIR: Path = LAB_ROOT / "minute" / "1m"
STORE: Path = OUT / "minute"
FIELDS: tuple[str, ...] = ("open", "high", "close", "amount")
BARS: int = 241
FIRST_DAY: date = date(2025, 9, 16)     # 09-15 只有尾盘几根


def bar_index() -> pl.Expr:
    """datetime -> 第几根（0 ~ 240），不在交易时段的为 null"""
    hm = pl.col("datetime").dt.hour().cast(pl.Int32) * 60 + pl.col("datetime").dt.minute().cast(pl.Int32)
    return (pl.when((hm >= 570) & (hm <= 690)).then(hm - 570)
            .when((hm >= 781) & (hm <= 900)).then(hm - 660).otherwise(None))


def k_of(hour: int, minute: int) -> int:
    hm = hour * 60 + minute
    return hm - 570 if hm <= 690 else hm - 660


class MinuteStore:
    """按天取矩阵：day(i) -> {字段: [股票数, 241] 的 float32 数组}，没有 K 线的位置是 NaN"""

    def __init__(self, root: Path = STORE) -> None:
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        self.days: list[date] = [date.fromisoformat(d) for d in meta["days"]]
        self.symbols: list[str] = meta["symbols"]
        shape = (len(self.days), len(self.symbols), BARS)
        self.data = {f: np.memmap(root / f"{f}.f32", dtype=np.float32, mode="r", shape=shape) for f in FIELDS}

    def day(self, i: int) -> dict[str, np.ndarray]:
        return {f: np.asarray(self.data[f][i]) for f in FIELDS}


def main() -> None:
    t0 = time.time()
    panel = pl.read_parquet(OUT / "panel.parquet", columns=["vt_symbol", "date"]).filter(pl.col("date") >= FIRST_DAY)
    files = {p.name[:-8]: p for p in MINUTE_DIR.glob("*.parquet")}
    symbols = sorted(s for s in panel["vt_symbol"].unique().to_list() if s in files)
    last = pl.read_parquet(files["000001.SZSE"], columns=["datetime"])["datetime"].max().date()
    days = [d for d in panel["date"].unique().sort().to_list() if d <= last]
    day_idx = pl.DataFrame({"date": days, "d": np.arange(len(days), dtype=np.int32)})

    STORE.mkdir(parents=True, exist_ok=True)
    shape = (len(days), len(symbols), BARS)
    maps = {f: np.memmap(STORE / f"{f}.f32", dtype=np.float32, mode="w+", shape=shape) for f in FIELDS}
    for m in maps.values():
        m[:] = np.nan
    rows = 0
    for s, vt in enumerate(symbols):
        df = pl.read_parquet(files[vt], columns=["datetime", *FIELDS]).with_columns(
            pl.col("datetime").dt.date().alias("date"), bar_index().alias("k"),
        ).drop_nulls("k").join(day_idx, on="date", how="inner").unique(["d", "k"], keep="last")
        d, k = df["d"].to_numpy(), df["k"].to_numpy()
        for f in FIELDS:
            maps[f][d, s, k] = df[f].to_numpy().astype(np.float32)
        rows += df.height
        if s % 500 == 0:
            print(f"{s}/{len(symbols)}，{(time.time() - t0) / 60:.1f} 分钟", flush=True)
    for m in maps.values():
        m.flush()
    (STORE / "meta.json").write_text(json.dumps({"days": [d.isoformat() for d in days], "symbols": symbols}), encoding="utf-8")
    print(f"完成：{len(days)} 天（{days[0]} ~ {days[-1]}），{len(symbols)} 只，{rows:,} 根，用时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
