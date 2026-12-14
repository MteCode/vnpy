"""
情绪龙头第二轮的事后分析（不在 68 种规则里，只用来解释结果）

1. 全市场打板的上下界：盘中第一次摸涨停就在涨停价买，次日开盘卖。
   乐观 = 摸板就买到；悲观 = 摸板后开过板才买到；一直封死的基本排不进去。
   和 2026-10-15 小盘股那次（ashare_multi_factor/daban_study.py）同一个算法，这次是主板 + 创业板全部。
2. 人气榜 × 收盘封没封板：D 日的人气前 N，按 D 日收盘价买、次日卖。
   用的是 D 日全天的排名，14:55 时还不知道，有未来信息，只能当线索。

运行：
    python senti_extra.py       # 结果写到 alpha_lab/sentiment/extra_*.csv
"""

from datetime import timedelta

import numpy as np
import polars as pl

from senti_data import OUT, TOL
from senti_engine import Book, Costs, day_stats, run
from senti_minute import MinuteStore
from senti_rules import K_LAST, ffill_rows, load_rank
from senti_scan import AB_TEST, day_vectors

SEGMENTS = (("前段", pl.col("date") < AB_TEST), ("后段", pl.col("date") >= AB_TEST))


def board_touches(panel: pl.DataFrame, store: MinuteStore) -> pl.DataFrame:
    """每次盘中第一次摸涨停：vt_symbol、date、k（第几分钟）、px（涨停价）、cracked（摸板后开过板）"""
    v = day_vectors(panel, store)
    rows = []
    for i, day in enumerate(store.days):
        m = store.day(i)
        close = ffill_rows(m["close"])
        up = v["up"][i]
        ok = v["eligible"][i] & np.isfinite(up)
        with np.errstate(invalid="ignore"):
            touch = (m["high"] >= (up - TOL)[:, None]) & ok[:, None]
            below = (close < (up - TOL)[:, None]) | (m["open"] < (up - TOL)[:, None])
        first = touch.argmax(axis=1)
        for s in np.flatnonzero(touch.any(axis=1)):
            k = int(first[s])
            if k == 0 or k > K_LAST:        # 开盘就涨停的不算；14:30 以后不做
                continue
            cracked = bool(close[s, k] < up[s] - TOL) or bool(below[s, k + 1:].any())
            rows.append((store.symbols[s], day, k, float(up[s]), cracked))
    return pl.DataFrame(rows, schema=["vt_symbol", "date", "k", "px", "cracked"], orient="row")


def board_bounds(panel: pl.DataFrame, book: Book, rank: pl.DataFrame) -> pl.DataFrame:
    e = board_touches(panel, MinuteStore())
    r1 = rank.select("vt_symbol", (pl.col("date") + timedelta(days=1)).alias("date"), pl.col("rank").alias("r1"))
    tr = run(book, e, "x", Costs()).join(e, on=["vt_symbol", "date"]).join(
        panel.select("vt_symbol", "date", "zt", "lb_prev"), on=["vt_symbol", "date"]).join(r1, on=["vt_symbol", "date"], how="left")
    print(f"盘中第一次摸涨停 {tr.height:,} 次，收盘封住 {tr['zt'].mean():.0%}，摸板后开过板 {tr['cracked'].mean():.0%}")
    groups = {"全部": pl.lit(True), "首板": pl.col("lb_prev") == 0, "二板": pl.col("lb_prev") == 1, "三板以上": pl.col("lb_prev") >= 2,
              "昨天人气前 30": pl.col("r1") <= 30, "昨天人气前 100": pl.col("r1") <= 100}
    fills = {"乐观：摸板就买到": pl.lit(True), "悲观：开过板才买到": pl.col("cracked"), "一直封死（买不到）": ~pl.col("cracked")}
    out = []
    for gname, g in groups.items():
        for fname, f in fills.items():
            for seg, cond in SEGMENTS:
                s = day_stats(tr.filter(g & f & cond), "month")
                out.append((gname, fname, seg, s["trades"], s["net_bp"], s["gross_bp"], s["t"], s["win"]))
    return pl.DataFrame(out, schema=["group", "fill", "segment", "trades", "net_bp", "gross_bp", "t", "win"], orient="row")


def hot_at_close(panel: pl.DataFrame, rank: pl.DataFrame) -> pl.DataFrame:
    """D 日人气前 N，分收盘封板 / 没封板，D 收盘到次日开盘、次日收盘的涨幅（不扣成本，万分之一）"""
    nxt = panel.sort(["vt_symbol", "date"]).with_columns(
        *[pl.col(c).shift(-1).over("vt_symbol").alias(f"n_{c}") for c in ("open", "close", "adj_factor")])
    ratio = pl.col("n_adj_factor") / pl.col("adj_factor") / pl.col("close")
    x = rank.join(nxt, on=["vt_symbol", "date"], how="inner").filter(pl.col("eligible")).with_columns(
        (pl.col("n_open") * ratio - 1).alias("c2o"), (pl.col("n_close") * ratio - 1).alias("c2c"))

    def stat(g: pl.DataFrame, column: str) -> tuple[float, float]:
        v = g.group_by("date").agg(pl.col(column).mean()).drop_nulls()[column].to_numpy()
        return float(v.mean() * 1e4), float(v.mean() / v.std(ddof=1) * np.sqrt(len(v)))

    out = []
    for n in (3, 10, 30, 100):
        for sealed in (True, False):
            for seg, cond in SEGMENTS:
                g = x.filter((pl.col("rank") <= n) & (pl.col("zt") == sealed) & cond)
                out.append((n, "收盘封板" if sealed else "收盘没封板", seg, g.height, *stat(g, "c2o"), *stat(g, "c2c")))
    return pl.DataFrame(out, schema=["top", "state", "segment", "trades", "to_open_bp", "t_open", "to_close_bp", "t_close"], orient="row")


def main() -> None:
    panel = pl.read_parquet(OUT / "panel.parquet").filter(pl.col("date") >= pl.date(2025, 9, 1))
    rank = load_rank()
    a = board_bounds(panel, Book(panel), rank)
    b = hot_at_close(panel, rank)
    a.write_csv(OUT / "extra_board_bounds.csv")
    b.write_csv(OUT / "extra_hot_at_close.csv")
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=200, float_precision=1):
        print(a)
        print(b)


if __name__ == "__main__":
    main()
