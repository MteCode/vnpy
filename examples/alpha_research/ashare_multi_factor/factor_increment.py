"""
候选因子相对现行模型的增量

现行模型（walkforward 信号：43 个因子按 RankIC 加权）已经包含反转、波动、流动性等，
factor_library 里通过验证的因子很多与它高度重合，单看因子自己的 IC 会高估它能带来的改进。
这里逐个因子算（只用挖掘期、验证期，测试期不看——选完再一次性测）：

    corr       与现行信号的平均截面秩相关
    ic         因子自己的 RankIC
    resid_ic   因子排名对现行信号排名逐日截面回归取残差后的 RankIC：现行模型解释不了的那部分
    resid_t    resid_ic 的 t 值

挖掘期只有信号覆盖的 2019-2020（walk-forward 信号从 2019 年起）。
另标出每个因子用到的数据（只用日线 / 要换手率市值 / 要指数），决定能否在 QMT 里原样算出来：
QMT 内置 Python 拿得到日线和指数，拿不到历史流通股本，换手率类因子移植有风险。

用法：
    python factor_increment.py                         # factor_library 报告里通过验证的全部因子
    python factor_increment.py --only mined_01 rsi
"""

import argparse
import inspect
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

import factor_library as fl
from factor_mining import QLIB_DATA, SPLITS, cache_dir, cs_rank, daily_rank_ic, ic_stats, lead, neutralize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="候选因子相对现行模型的增量")
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    p.add_argument("--qlib-data", default=QLIB_DATA)
    p.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    p.add_argument("--signal", default="walkforward_ts", help="现行模型的信号")
    p.add_argument("--only", nargs="*", default=[])
    return p.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def signal_matrix(path: Path, dates: list[str], symbols: list[str]) -> np.ndarray:
    """vnpy 信号（datetime, vt_symbol, signal）对齐成面板的 日期 × 股票 矩阵"""
    sig: pl.DataFrame = pl.read_parquet(path)
    d_idx: dict[str, int] = {d: i for i, d in enumerate(dates)}
    s_idx: dict[str, int] = {s: j for j, s in enumerate(symbols)}
    sig = sig.with_columns(
        pl.col("datetime").dt.strftime("%Y-%m-%d").replace_strict(d_idx, default=None).alias("i"),
        (pl.when(pl.col("vt_symbol").str.ends_with(".SSE")).then(pl.lit("SH")).otherwise(pl.lit("SZ"))
         + pl.col("vt_symbol").str.slice(0, 6)).replace_strict(s_idx, default=None).alias("j"),
    ).drop_nulls(["i", "j"])
    out: np.ndarray = np.full((len(dates), len(symbols)), np.nan)
    out[sig["i"].to_numpy(), sig["j"].to_numpy()] = sig["signal"].to_numpy()
    return out


def data_needs(fn) -> str:
    """因子函数用到的数据：日线 / 换手率市值（tushare 每日指标）/ 指数"""
    try:
        src: str = inspect.getsource(fn)
    except (OSError, TypeError):
        return "日线"
    needs: list[str] = []
    if "p.basic" in src or "p.turn" in src:
        needs.append("换手率市值")
    if "p.index" in src:
        needs.append("指数")
    return "+".join(needs) or "日线"


def main() -> None:
    args: argparse.Namespace = parse_args()
    out_dir: Path = cache_dir(args.lab, "factor_lib", args.qlib_data)

    log("载入面板")
    data, dates, symbols = fl.load_panel(args.qlib_data, out_dir / "panel.npz")
    basic = fl.load_basic(Path(args.tushare), dates, symbols, out_dir / "basic.npz")
    index = fl.load_index(dates, out_dir / "index_daily.parquet")
    p = fl.Panel(data, dates, symbols, basic, index)

    with np.errstate(invalid="ignore", divide="ignore"):
        label: np.ndarray = lead(p.o, 6) / lead(p.o, 1) - 1
        z_rank: np.ndarray = cs_rank(np.log(fl.ts_mean(p.amount, 20)))
    label[~np.isfinite(label)] = np.nan

    comp: np.ndarray = signal_matrix(Path(args.lab) / "signal" / f"{args.signal}.parquet", dates, symbols)
    covered: np.ndarray = np.flatnonzero(np.sum(~np.isnan(comp), axis=1) > 0)
    d: np.ndarray = np.array(dates)
    periods: dict[str, np.ndarray] = {
        "train": np.intersect1d(np.flatnonzero((d >= SPLITS["train"][0]) & (d <= SPLITS["train"][1])), covered),
        "valid": np.flatnonzero((d >= SPLITS["valid"][0]) & (d <= SPLITS["valid"][1])),
    }
    log(f"现行信号 {args.signal} 覆盖 {dates[covered[0]]} ~ {dates[covered[-1]]}；"
        f"挖掘期取 {dates[periods['train'][0]]} ~ {dates[periods['train'][-1]]}（{periods['train'].size} 天）")
    rc: np.ndarray = cs_rank(comp)
    for k, rows in periods.items():
        s = ic_stats(daily_rank_ic(comp, label, rows))
        log(f"现行信号自己的 RankIC（{k}）：{s['ic']:+.4f}，t {s['t']:.1f}")

    registry: dict = dict(fl.FACTORS)
    mined: dict = json.loads((Path(args.lab) / "mining" / "mined_factors.json").read_text(encoding="utf-8"))
    from factor_mining import evaluate, parse_formula
    tree: dict[str, np.ndarray] = {"open": p.o, "high": p.h, "low": p.l, "close": p.c, "vwap": p.vw,
                                   "volume": p.v, "ret": p.ret}
    for r in mined["selected"]:
        registry[r["name"]] = ("mined", lambda _p, fm=r["formula"]: neutralize(evaluate(parse_formula(fm), tree), z_rank))

    report: pl.DataFrame = pl.read_csv(out_dir / "ic_report_all.csv", infer_schema_length=0)
    names: list[str] = args.only or report.filter(pl.col("pass_valid") == "true")["name"].to_list()

    rows: list[dict] = []
    for n, name in enumerate(names, 1):
        cat, fn = registry[name]
        t0: float = time.time()
        f: np.ndarray = fn(p).astype(np.float64)
        f[~np.isfinite(f)] = np.nan
        rf: np.ndarray = cs_rank(f)
        resid: np.ndarray = fl.cs_resid(rf, rc)
        rec: dict = {"name": name, "category": cat, "data": "日线" if cat == "mined" else data_needs(fn)}
        for k, rws in periods.items():
            own = ic_stats(daily_rank_ic(f, label, rws))
            inc = ic_stats(daily_rank_ic(resid, label, rws))
            corr = float(np.nanmean(daily_rank_ic(f, comp, rws)))
            rec.update({f"{k}_corr": corr, f"{k}_ic": own["ic"], f"{k}_resid_ic": inc["ic"], f"{k}_resid_t": inc["t"]})
        rows.append(rec)
        log(f"[{n}/{len(names)}] {name:32s} {rec['data']:8s} 相关 {rec['valid_corr']:+.2f}  "
            f"验证IC {rec['valid_ic']:+.4f}  增量IC 挖掘{rec['train_resid_ic']:+.4f} 验证{rec['valid_resid_ic']:+.4f}"
            f"（t {rec['valid_resid_t']:+.1f}）  {time.time() - t0:.1f}s")

    out: pl.DataFrame = pl.DataFrame(rows)
    path: Path = out_dir / f"increment_vs_{args.signal}.csv"
    out.write_csv(path)

    # 挖掘期与验证期增量同号、验证期显著，才算有增量
    good: pl.DataFrame = out.filter(
        (pl.col("valid_resid_ic").sign() == pl.col("train_resid_ic").sign())
        & (pl.col("valid_resid_t").abs() > 3)
    ).sort(pl.col("valid_resid_ic").abs(), descending=True)
    log(f"{out.height} 个因子，增量在挖掘期、验证期同号且验证期 |t|>3 的 {good.height} 个。报告：{path}")
    with pl.Config(tbl_rows=60, tbl_width_chars=200, tbl_hide_dataframe_shape=True):
        print(good.select(["name", "category", "data", "valid_corr", "valid_ic", "train_resid_ic",
                           "valid_resid_ic", "valid_resid_t"]))


if __name__ == "__main__":
    main()
