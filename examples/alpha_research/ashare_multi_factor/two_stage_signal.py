"""
两段式信号：现行模型排雷，候选因子在剩下的股票里挑

    第 1 段  现行信号（walkforward）排名前 KEEP、当天成交额够的股票进池子
    第 2 段  池子里按所选因子的截面排名（按 conditional_screen 定的方向，多个因子等权平均）打分

写成实验室信号（datetime, vt_symbol, signal），池内 signal = 1 + 池内得分（1~2，因子缺值的 0.5），
池外 = 现行信号的截面排名 - 1（-1~0），策略照常按 signal 从高到低选股、按排名缓冲卖出。
每一步只用当天及以前的数据：因子是滚动窗口，现行信号是逐年滚动训练的。

用法：
    python two_stage_signal.py --factors a101_6:+1 rsi:-1 --name twostage_x
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from conditional_screen import load_inputs, log, pool_mask
from factor_mining import QLIB_DATA, cs_rank


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="两段式信号：现行模型排雷，候选因子在剩下的股票里挑")
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    p.add_argument("--qlib-data", default=QLIB_DATA)
    p.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    p.add_argument("--signal", default="walkforward_ts", help="第 1 段用的现行信号")
    p.add_argument("--keep", type=float, default=0.6)
    p.add_argument("--min-amount", type=float, default=5e6)
    p.add_argument("--factors", nargs="+", required=True, help="因子名:方向，例如 a101_6:+1 rsi:-1")
    p.add_argument("--name", required=True, help="输出信号名")
    return p.parse_args()


def two_stage(comp: np.ndarray, pool: np.ndarray, factors: list[np.ndarray]) -> np.ndarray:
    """池内按因子平均排名打 1~2 分，池外按现行信号排名打 -1~0 分，没有现行信号的为空"""
    ranks: list[np.ndarray] = [cs_rank(np.where(pool, f, np.nan)) for f in factors]
    with np.errstate(invalid="ignore"):
        inner: np.ndarray = np.nanmean(np.stack(ranks), axis=0) if len(ranks) > 1 else ranks[0]
    inner = np.where(pool & np.isnan(inner), -0.5, inner)         # 池内因子缺值的排在池内最后（仍在池外前面）
    out: np.ndarray = np.where(pool, 1 + inner, cs_rank(comp) - 1)
    return np.where(np.isnan(comp), np.nan, out)


def to_signal(m: np.ndarray, dates: list[str], symbols: list[str]) -> pl.DataFrame:
    """日期 × 股票矩阵 → 实验室信号表（SH600000 → 600000.SSE）"""
    i, j = np.nonzero(~np.isnan(m))
    vt: list[str] = [s[2:] + (".SSE" if s.startswith("SH") else ".SZSE") for s in symbols]
    return pl.DataFrame({
        "datetime": pl.Series([dates[k] for k in i]).str.to_datetime("%Y-%m-%d", time_unit="us"),
        "vt_symbol": [vt[k] for k in j],
        "signal": m[i, j],
    }).sort(["datetime", "vt_symbol"])


def main() -> None:
    args: argparse.Namespace = parse_args()
    p, comp, registry = load_inputs(args)
    pool: np.ndarray = pool_mask(comp, p.amount >= args.min_amount, args.keep)

    mats: list[np.ndarray] = []
    for spec in args.factors:
        name, sign = spec.rsplit(":", 1)
        f: np.ndarray = np.asarray(registry[name][1](p), dtype=np.float64) * float(sign)
        f[~np.isfinite(f)] = np.nan
        mats.append(f)
        log(f"因子 {name} 方向 {float(sign):+.0f}")

    sig: pl.DataFrame = to_signal(two_stage(comp, pool, mats), p.dates, p.symbols)
    out: Path = Path(args.lab) / "signal" / f"{args.name}.parquet"
    sig.write_parquet(out)
    log(f"信号 {args.name}：{sig.height:,} 行，{sig['datetime'].min():%Y-%m-%d} ~ {sig['datetime'].max():%Y-%m-%d}；{out}")


if __name__ == "__main__":
    main()
