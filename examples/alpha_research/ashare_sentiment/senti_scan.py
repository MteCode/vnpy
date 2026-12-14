"""
情绪龙头第二轮：A 人气榜 12 种、B 盘中板块点火 20 种、C 日线事件 36 种，前段挑、后段确认（做法见 SENTIMENT.md）

运行：
    python senti_scan.py              # 三部分都跑，结果写到 alpha_lab/sentiment/
    python senti_scan.py --part C     # 只跑一部分
"""

import argparse
import time
from datetime import date

import numpy as np
import polars as pl

from senti_data import OUT
from senti_engine import Book, Costs, day_stats, run
from senti_minute import MinuteStore
from senti_rules import (HOT_RULES, first_break, hot_table, intraday_day, lhb_inst, load_inst_net, load_rank, next_open,
                         prev_limit_up, sector_leader, space_leader, yizi_open)

C_START: date = date(2017, 1, 1)
C_TEST: date = date(2023, 1, 1)
AB_TEST: date = date(2026, 7, 1)
MIN_TRADES: int = 100
REF: str = "对照"

KEYS = ["part", "rule", "param", "exit", "gate"]
GATE_COLUMN = {"热": "hot", "冷": "cold"}


def variants(part: str, base: pl.DataFrame, gates: list[str], start: date, split: date, unit: str) -> list[dict]:
    """base：这一部分的全部成交，带 rule、param、exit、hot、cold 列。每个 规则 × 参数 × 卖出 × 开关 一行"""
    rows = []
    for (rule, param, ex), g in base.group_by(["rule", "param", "exit"], maintain_order=True):
        for gate in gates:
            t = g if gate == "不设" else g.filter(pl.col(GATE_COLUMN[gate]))
            dev = day_stats(t.filter((pl.col("date") >= start) & (pl.col("date") < split)), unit)
            test = day_stats(t.filter(pl.col("date") >= split), unit)
            rows.append({"part": part, "rule": rule, "param": param, "exit": ex, "gate": gate, **dev,
                         **{f"{k}_test": v for k, v in test.items()}})
    return rows


def select(table: pl.DataFrame) -> pl.DataFrame:
    """前段合格 train_ok；每条规则取前段 t 最高的合格者 picked；后段净收益 > 0 且 t >= 1 为 test_ok"""
    ok = ((pl.col("net_bp") > 0) & (pl.col("t") >= 2) & (pl.col("trades") >= MIN_TRADES) & (pl.col("pos") >= 2 / 3)
          & ~pl.col("rule").str.starts_with(REF)).fill_null(False)
    table = table.with_columns(ok.alias("train_ok"))
    best = pl.col("t").filter(pl.col("train_ok")).max().over(["part", "rule"])
    table = table.with_columns((pl.col("train_ok") & (pl.col("t") == best)).fill_null(False).alias("picked"))
    return table.with_columns(
        (pl.col("picked") & (pl.col("net_bp_test") > 0) & (pl.col("t_test") >= 1)).fill_null(False).alias("test_ok"))


def traded(book: Book, entries: pl.DataFrame, exits: tuple[str, ...], costs: Costs, **labels: str) -> pl.DataFrame:
    """entries 的每一笔按各种卖出方式成交，带上 entries 里的 hot、cold 标记和 labels"""
    flags = entries.select("vt_symbol", "date", "hot", "cold").unique(["vt_symbol", "date"])
    frames = []
    for ex in exits:
        tr = run(book, entries.unique(["vt_symbol", "date"]), ex, costs).join(flags, on=["vt_symbol", "date"], how="left")
        frames.append(tr.with_columns(pl.lit(ex).alias("exit"), *[pl.lit(v).alias(k) for k, v in labels.items()]))
    return pl.concat(frames)


# ----------------------------------------------------------------------
def scan_c(panel: pl.DataFrame, mkt: pl.DataFrame, book: Book, costs: Costs) -> tuple[pl.DataFrame, list[dict]]:
    signals = {
        "首阴 3": first_break(panel, 3), "首阴 5": first_break(panel, 5), "一字开板": yizi_open(panel),
        "龙虎榜机构": lhb_inst(panel, load_inst_net()), "空间龙头": space_leader(panel), "板块龙头": sector_leader(panel),
        f"{REF}：全部涨停股": prev_limit_up(panel),
    }
    mood = mkt.select(pl.col("date").alias("sig_date"), "hot", "cold")
    frames = []
    for name, sig in signals.items():
        e = next_open(panel, sig.filter(pl.col("date") >= C_START)).join(mood, on="sig_date", how="left")
        frames.append(traded(book, e, ("x", "y"), costs, rule=name, param=""))
        print(f"  C {name}：信号 {sig.filter(pl.col('date') >= C_START).height:,}，开盘买得到 {e.height:,}", flush=True)
    base = pl.concat(frames)
    return base, variants("C", base, ["不设", "热", "冷"], C_START, C_TEST, "year")


def scan_a(panel: pl.DataFrame, book: Book, costs: Costs) -> tuple[pl.DataFrame, list[dict]]:
    rank = load_rank()
    tab = hot_table(panel, rank).with_columns(pl.lit(False).alias("hot"), pl.lit(False).alias("cold"))
    print(f"  A 人气排名 {rank['date'].min()} ~ {rank['date'].max()}，买入日 {tab['date'].min()} ~ {tab['date'].max()}，"
          f"平均每天 {tab.height / tab['date'].n_unique():.0f} 只有排名且开盘买得到", flush=True)
    everything = traded(book, tab, ("x", "z"), costs, rule=f"{REF}：全部能做的股票", param="")
    marks = tab.select("vt_symbol", "date", "r1", "r2", "zt_prev")
    joined = everything.join(marks, on=["vt_symbol", "date"], how="left")
    frames = [everything]
    for name, cond in HOT_RULES.items():
        frames.append(joined.filter(cond).drop("r1", "r2", "zt_prev").with_columns(pl.lit(name).alias("rule")))
    base = pl.concat(frames)

    bucket = (pl.when(pl.col("r1") <= 3).then(pl.lit("1 前 3")).when(pl.col("r1") <= 10).then(pl.lit("2 第 4 ~ 10"))
              .when(pl.col("r1") <= 30).then(pl.lit("3 第 11 ~ 30")).when(pl.col("r1") <= 100).then(pl.lit("4 第 31 ~ 100"))
              .when(pl.col("r1") <= 300).then(pl.lit("5 第 101 ~ 300")).when(pl.col("r1") <= 1000).then(pl.lit("6 第 301 ~ 1000"))
              .otherwise(pl.lit("7 1000 名以后")))
    rows = []
    for (ex, b), g in joined.with_columns(bucket.alias("bucket")).group_by(["exit", "bucket"], maintain_order=True):
        rows.append({"exit": ex, "bucket": b, **day_stats(g, "month")})
    pl.DataFrame(rows).sort(["exit", "bucket"]).write_csv(OUT / "scan_A_buckets.csv")
    return base, variants("A", base, ["不设"], tab["date"].min(), AB_TEST, "month")


def day_vectors(panel: pl.DataFrame, store: MinuteStore) -> dict[str, np.ndarray]:
    """每天每只股票开盘前就知道的量，排成 [天数, 股票数]，和分钟矩阵对齐"""
    shape = (len(store.days), len(store.symbols))
    d_idx = pl.DataFrame({"date": store.days, "d": np.arange(shape[0], dtype=np.int32)})
    s_idx = pl.DataFrame({"vt_symbol": store.symbols, "s": np.arange(shape[1], dtype=np.int32)})
    codes = sorted(panel["l2"].drop_nulls().unique().to_list())
    sub = panel.join(d_idx, on="date", how="inner").join(s_idx, on="vt_symbol", how="inner").with_columns(
        pl.col("l2").replace_strict({c: i for i, c in enumerate(codes)}, default=-1, return_dtype=pl.Int32).alias("ind"))
    d, s = sub["d"].to_numpy(), sub["s"].to_numpy()
    out = {"pre": np.full(shape, np.nan), "up": np.full(shape, np.nan), "eligible": np.zeros(shape, dtype=bool),
           "ind": np.full(shape, -1, dtype=np.int32), "prev_zt": np.zeros(shape, dtype=bool)}
    for name, column in (("pre", "pre_close"), ("up", "up_limit"), ("eligible", "eligible"), ("ind", "ind"), ("prev_zt", "zt_prev")):
        out[name][d, s] = sub[column].to_numpy()
    return out


def scan_b(panel: pl.DataFrame, book: Book, costs: Costs) -> tuple[pl.DataFrame, list[dict]]:
    store = MinuteStore()
    v = day_vectors(panel, store)
    rows = []
    for i, day in enumerate(store.days):
        m = store.day(i)
        for rule, need, s, k, px, mood in intraday_day(m["open"], m["close"], m["amount"], v["pre"][i], v["up"][i],
                                                       v["eligible"][i], v["ind"][i], v["prev_zt"][i]):
            rows.append((rule, f"K={need}" if need else "", store.symbols[s], day, k, px, mood))
    entries = pl.DataFrame(rows, schema={"rule": pl.String, "param": pl.String, "vt_symbol": pl.String, "date": pl.Date,
                                         "k": pl.Int32, "px": pl.Float64, "hot": pl.Boolean}, orient="row").with_columns(
        pl.lit(False).alias("cold"))
    entries.write_parquet(OUT / "entries_B.parquet")
    frames = []
    for (rule, param), e in entries.group_by(["rule", "param"], maintain_order=True):
        frames.append(traded(book, e, ("x", "y"), costs, rule=rule, param=param))
        print(f"  B {rule} {param}：{e.height:,} 笔，平均每天 {e.height / len(store.days):.1f}，"
              f"信号时刻中位数第 {int(e['k'].median())} 分钟", flush=True)
    base = pl.concat(frames)
    return base, variants("B", base, ["不设", "热"], store.days[0], AB_TEST, "month")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    args = ap.parse_args()
    costs = Costs()
    t0 = time.time()
    panel = pl.read_parquet(OUT / "panel.parquet")
    mkt = pl.read_parquet(OUT / "market.parquet")
    book = Book(panel)
    print(f"面板 {panel.height:,} 行，{panel['date'].min()} ~ {panel['date'].max()}，用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)

    for part in args.part:
        base, rows = scan_c(panel, mkt, book, costs) if part == "C" else (
            scan_a(panel, book, costs) if part == "A" else scan_b(panel, book, costs))
        base.write_parquet(OUT / f"trades_{part}.parquet")
        table = select(pl.DataFrame(rows, infer_schema_length=None))
        table.write_csv(OUT / f"scan_{part}.csv")
        cols = ["rule", "param", "exit", "gate", "trades", "days", "net_bp", "gross_bp", "t", "pos", "win", "train_ok", "picked",
                "trades_test", "net_bp_test", "gross_bp_test", "t_test", "test_ok"]
        with pl.Config(tbl_rows=100, tbl_cols=30, fmt_str_lengths=30, tbl_width_chars=280, float_precision=2):
            print(table.select(cols))
        print(f"{part} 部分：{table.filter(~pl.col('rule').str.starts_with(REF)).height} 种，前段合格 {table['train_ok'].sum()}，"
              f"后段确认 {table['test_ok'].sum()}；用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
