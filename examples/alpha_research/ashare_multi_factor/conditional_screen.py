"""
在现行模型筛过的股票里找能挑出赢家的因子

现行模型（walkforward 信号）全市场 RankIC 约 0.09，但收益几乎全在最差的一组：
按信号分 10 组，组 1~6 的未来 5 日超额差不多（+0.15% 上下），组 10 是 -0.7%，
前 10 名并不比前 60% 的平均好多少（2019-2022，见 STRATEGY.md）。它是个"排雷"模型，
所以往里加提高全市场 IC 的因子（factor_increment.py）对只做多前 10 名的策略没有帮助。

这里换个问法：每个调仓日先取现行信号排名前 KEEP（默认 60%）、成交额够的股票，
在这个池子里看每个候选因子排前 10 / 前 50 的股票比池子平均多赚多少（次日开盘买、持有 5 天）。
因子方向用挖掘期（2019-2020）池内 RankIC 的符号定，验证期（2021-2022）照用；2023 年以后不看。

用法：
    python conditional_screen.py
    python conditional_screen.py --keep 0.4 --only a101_6 mined_01
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

import factor_library as fl
from factor_increment import data_needs, signal_matrix
from factor_mining import QLIB_DATA, cache_dir, evaluate, lead, neutralize, parse_formula, cs_rank

PERIODS: dict[str, tuple[str, str]] = {"train": ("2019-01-01", "2020-12-31"), "valid": ("2021-01-01", "2022-12-31")}
TOPS: tuple[int, ...] = (10, 50)
HOLD: int = 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="在现行模型筛过的股票里找能挑出赢家的因子")
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    p.add_argument("--qlib-data", default=QLIB_DATA)
    p.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    p.add_argument("--signal", default="walkforward_ts", help="现行模型的信号")
    p.add_argument("--keep", type=float, default=0.6, help="取现行信号排名前多少比例的股票")
    p.add_argument("--min-amount", type=float, default=5e6, help="当天成交额下限（元），与策略 min_turnover 一致")
    p.add_argument("--only", nargs="*", default=[])
    return p.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def pool_mask(comp: np.ndarray, liquid: np.ndarray, keep: float) -> np.ndarray:
    """每天：有信号、成交额够的股票里，信号排名前 keep 的"""
    s: np.ndarray = np.where(liquid, comp, np.nan)
    return cs_rank(s) >= 1 - keep


def top_excess(f: np.ndarray, label: np.ndarray, pool: np.ndarray, rows: np.ndarray, top: int) -> np.ndarray:
    """逐个调仓日：池内因子值最高的 top 只的平均收益 - 池子平均收益"""
    out: np.ndarray = np.full(rows.size, np.nan)
    for k, i in enumerate(rows):
        ok: np.ndarray = np.flatnonzero(pool[i] & ~np.isnan(f[i]) & ~np.isnan(label[i]))
        if ok.size < top * 5:
            continue
        pick: np.ndarray = ok[np.argpartition(-f[i, ok], top - 1)[:top]]
        out[k] = label[i, pick].mean() - label[i, ok].mean()
    return out


def pool_rank_ic(f: np.ndarray, label: np.ndarray, pool: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """池内逐日 RankIC"""
    a: np.ndarray = cs_rank(np.where(pool[rows], f[rows], np.nan))
    b: np.ndarray = cs_rank(np.where(pool[rows] & ~np.isnan(a), label[rows], np.nan))
    a = np.where(np.isnan(b), np.nan, a)
    a = a - np.nanmean(a, axis=1, keepdims=True)
    b = b - np.nanmean(b, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(a * b, axis=1) / np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))


def t_stat(x: np.ndarray) -> tuple[float, float]:
    s: np.ndarray = x[~np.isnan(x)]
    if s.size < 20:
        return np.nan, np.nan
    return float(s.mean()), float(s.mean() / s.std(ddof=1) * np.sqrt(s.size))


def load_inputs(args: argparse.Namespace) -> tuple[fl.Panel, np.ndarray, dict]:
    """面板、现行信号矩阵、因子注册表（factor_library 的因子 + 挖掘出的因子 + 现行信号本身）"""
    out_dir: Path = cache_dir(args.lab, "factor_lib", args.qlib_data)
    log("载入面板")
    data, dates, symbols = fl.load_panel(args.qlib_data, out_dir / "panel.npz")
    basic = fl.load_basic(Path(args.tushare), dates, symbols, out_dir / "basic.npz")
    index = fl.load_index(dates, out_dir / "index_daily.parquet")
    p = fl.Panel(data, dates, symbols, basic, index)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_rank: np.ndarray = cs_rank(np.log(fl.ts_mean(p.amount, 20)))

    comp: np.ndarray = signal_matrix(Path(args.lab) / "signal" / f"{args.signal}.parquet", dates, symbols)
    registry: dict = dict(fl.FACTORS)
    mined: dict = json.loads((Path(args.lab) / "mining" / "mined_factors.json").read_text(encoding="utf-8"))
    tree: dict[str, np.ndarray] = {"open": p.o, "high": p.h, "low": p.l, "close": p.c, "vwap": p.vw,
                                   "volume": p.v, "ret": p.ret}
    for r in mined["selected"]:
        registry[r["name"]] = ("mined", lambda _p, fm=r["formula"]: neutralize(evaluate(parse_formula(fm), tree), z_rank))
    registry[args.signal] = ("model", lambda _p: comp)
    return p, comp, registry


def main() -> None:
    args: argparse.Namespace = parse_args()
    out_dir: Path = cache_dir(args.lab, "factor_lib", args.qlib_data)
    p, comp, registry = load_inputs(args)
    dates: list[str] = p.dates

    with np.errstate(invalid="ignore", divide="ignore"):
        label: np.ndarray = lead(p.o, HOLD + 1) / lead(p.o, 1) - 1
    label[~np.isfinite(label)] = np.nan

    pool: np.ndarray = pool_mask(comp, p.amount >= args.min_amount, args.keep)
    d: np.ndarray = np.array(dates)
    rows: dict[str, np.ndarray] = {k: np.flatnonzero((d >= a) & (d <= b))[::HOLD] for k, (a, b) in PERIODS.items()}
    log(f"池子：{args.signal} 前 {args.keep:.0%}、成交额 >= {args.min_amount:,.0f}；"
        f"平均 {np.mean(pool.sum(axis=1)[rows['valid']]):.0f} 只/天")
    names: list[str] = args.only or list(registry)
    if args.signal not in names:
        names = [args.signal] + names

    out: list[dict] = []
    for n, name in enumerate(names, 1):
        cat, fn = registry[name]
        t0: float = time.time()
        try:
            f: np.ndarray = np.asarray(fn(p), dtype=np.float64)
        except Exception as e:      # 个别因子缺数据（如 tushare 指标没有）时跳过，记下原因
            log(f"[{n}/{len(names)}] {name} 算不出来：{type(e).__name__}: {e}")
            continue
        f[~np.isfinite(f)] = np.nan
        ic_train, _ = t_stat(pool_rank_ic(f, label, pool, rows["train"]))
        sign: float = 1.0 if (np.isnan(ic_train) or ic_train >= 0 or cat == "model") else -1.0
        f = f * sign
        rec: dict = {"name": name, "category": cat, "data": "日线" if cat in ("mined", "model") else data_needs(fn),
                     "sign": sign}
        for k, rws in rows.items():
            rec[f"{k}_ic"], rec[f"{k}_ic_t"] = t_stat(pool_rank_ic(f, label, pool, rws))
            for top in TOPS:
                m, t = t_stat(top_excess(f, label, pool, rws, top))
                rec[f"{k}_top{top}"], rec[f"{k}_top{top}_t"] = m * 100, t
        out.append(rec)
        log(f"[{n}/{len(names)}] {name:30s} 方向{sign:+.0f}  池内IC 挖掘{rec['train_ic']:+.4f} 验证{rec['valid_ic']:+.4f}  "
            f"前50超额% 挖掘{rec['train_top50']:+.2f}（t {rec['train_top50_t']:+.1f}）"
            f" 验证{rec['valid_top50']:+.2f}（t {rec['valid_top50_t']:+.1f}）  {time.time() - t0:.1f}s")

    df: pl.DataFrame = pl.DataFrame(out)
    path: Path = out_dir / f"conditional_{args.signal}_keep{int(args.keep * 100)}.csv"
    df.write_csv(path)
    good: pl.DataFrame = df.filter(
        (pl.col("train_top50_t") > 2) & (pl.col("valid_top50_t") > 2) & (pl.col("valid_top10") > 0)
    ).sort("valid_top50", descending=True)
    log(f"{df.height} 个因子，池内前 50 名在挖掘期、验证期都显著跑赢池子（t>2）且前 10 名为正的 {good.height} 个。报告：{path}")
    with pl.Config(tbl_rows=80, tbl_width_chars=220, tbl_hide_dataframe_shape=True, float_precision=2):
        print(df.filter(pl.col("category") == "model").select(
            ["name", "train_top10", "train_top50", "valid_top10", "valid_top10_t", "valid_top50", "valid_top50_t"]))
        print(good.select(["name", "category", "data", "sign", "train_ic", "valid_ic", "train_top10", "train_top50",
                           "train_top50_t", "valid_top10", "valid_top10_t", "valid_top50", "valid_top50_t"]))


if __name__ == "__main__":
    main()
