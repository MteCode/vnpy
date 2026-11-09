"""
两段式信号：现行模型排雷，候选因子在剩下的股票里挑

    第 1 段  现行信号（walkforward）排名前 KEEP、当天成交额够的股票进池子
    第 2 段  池子里按所选因子的截面排名（多个因子等权平均）打分

写成实验室信号（datetime, vt_symbol, signal），池内 signal = 1 + 池内得分（1~2，因子缺值的 0.5），
池外 = 现行信号的截面排名 - 1（-1~0），策略照常按 signal 从高到低选股、按排名缓冲卖出。
每一步只用当天及以前的数据：因子是滚动窗口，现行信号是逐年滚动训练的。

因子来源：
    --source panel  研究用：factor_library / 挖掘因子，在 Qlib 面板（日历网格、窗口内有一半数据即可）上算
    --source lab    上线用：在实验室日线上逐只算，去掉停牌日后取最近 20 根K线，
                    与 QMT 内置版（ashare20w_qmt.py 的 stock_factors）口径一致。可用因子见 LAB_FACTORS

用法：
    python two_stage_signal.py --source panel --factors sum_abs_rtn_amount_20d:+1 amount_ma_20d:-1 --name twostage_amihud_amt
    python two_stage_signal.py --source lab --factors amihud_20:+1 amount_20:-1 --name twostage_live
"""

import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from conditional_screen import load_inputs, log, pool_mask
from factor_mining import QLIB_DATA, cs_rank

# 实验室日线上的因子（逐只、去掉停牌日；rolling_sum 要求窗口内 20 个值都在，与 QMT 的 ts_sum 一致）
LAB_FACTORS: dict[str, pl.Expr] = {
    # Amihud 非流动性：20 日 |日收益| 之和 / 20 日成交额之和（= factor_library 的 sum_abs_rtn_amount_20d）
    "amihud_20": (pl.col("close") / pl.col("close").shift(1) - 1).abs().rolling_sum(20) / pl.col("turnover").rolling_sum(20),
    # 20 日成交额（= factor_library 的 amount_ma_20d × 20，排名相同）
    "amount_20": pl.col("turnover").rolling_sum(20),
}
WARMUP_DAYS: int = 60          # 自然日，够 21 根K线


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="两段式信号：现行模型排雷，候选因子在剩下的股票里挑")
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    p.add_argument("--qlib-data", default=QLIB_DATA)
    p.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    p.add_argument("--signal", default="walkforward_ts", help="第 1 段用的现行信号")
    p.add_argument("--source", choices=["panel", "lab"], default="lab")
    p.add_argument("--keep", type=float, default=0.6)
    p.add_argument("--min-amount", type=float, default=5e6)
    p.add_argument("--factors", nargs="+", required=True, help="因子名:方向，例如 amihud_20:+1 amount_20:-1")
    p.add_argument("--name", required=True, help="输出信号名")
    return p.parse_args()


def parse_factors(specs: list[str]) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for spec in specs:
        name, sign = spec.rsplit(":", 1)
        out.append((name, float(sign)))
    return out


TIE: float = 1e-6      # 池内得分相同（两个因子的平均名次相同很常见）时按现行信号排，QMT 版同样处理


def two_stage(comp: np.ndarray, pool: np.ndarray, factors: list[np.ndarray]) -> np.ndarray:
    """
    池内按因子平均排名打 1~2 分，池外按现行信号排名打 -1~0 分，没有现行信号的为空

    与 QMT 版 two_stage_scores 逐只一致（同样的运算顺序，平局同样按现行信号排）
    """
    ranks: list[np.ndarray] = [cs_rank(np.where(pool, f, np.nan)) for f in factors]
    with np.errstate(invalid="ignore"):
        cnt: np.ndarray = np.sum([~np.isnan(r) for r in ranks], axis=0)
        total: np.ndarray = np.nansum(np.stack(ranks), axis=0)
        inner: np.ndarray = np.where(cnt > 0, total / np.maximum(cnt, 1), -0.5)   # 池内因子全缺的排在池内最后
    inner = inner + TIE * np.nan_to_num(cs_rank(np.where(pool, comp, np.nan)))
    out: np.ndarray = np.where(pool, 1 + inner, cs_rank(comp) - 1)
    return np.where(np.isnan(comp), np.nan, out)


def qlib_to_vt(symbols: list[str]) -> list[str]:
    """SH600000 → 600000.SSE"""
    return [s[2:] + (".SSE" if s.startswith("SH") else ".SZSE") for s in symbols]


def to_signal(m: np.ndarray, dates: list[datetime], vt_symbols: list[str]) -> pl.DataFrame:
    """日期 × 股票矩阵 → 实验室信号表"""
    i, j = np.nonzero(~np.isnan(m))
    return pl.DataFrame({
        "datetime": pl.Series([dates[k] for k in i], dtype=pl.Datetime("us")),
        "vt_symbol": [vt_symbols[k] for k in j],
        "signal": m[i, j],
    }).sort(["datetime", "vt_symbol"])


def lab_factor_frame(bars: pl.DataFrame, names: list[str]) -> pl.DataFrame:
    """
    一只股票的实验室日线 → (datetime, turnover, 各因子)

    与 QMT clean_bars 一致：去掉收盘价或成交量为 0 的停牌日，窗口取最近 20 根K线
    """
    df: pl.DataFrame = bars.filter((pl.col("close") > 0) & (pl.col("volume") > 0)).sort("datetime")
    return df.select("datetime", "turnover", *[LAB_FACTORS[n].alias(n) for n in names])


def to_matrix(df: pl.DataFrame, col: str, d_idx: dict, s_idx: dict, shape: tuple[int, int]) -> np.ndarray:
    """(datetime, vt_symbol, col) → 日期 × 股票矩阵；不在信号里的日期、股票丢掉"""
    k: pl.DataFrame = df.select(
        pl.col("datetime").replace_strict(d_idx, default=-1, return_dtype=pl.Int64).alias("i"),
        pl.col("vt_symbol").replace_strict(s_idx, default=-1, return_dtype=pl.Int64).alias("j"),
        pl.col(col).cast(pl.Float64).fill_null(np.nan).alias("v"),
    ).filter((pl.col("i") >= 0) & (pl.col("j") >= 0))
    out: np.ndarray = np.full(shape, np.nan)
    out[k["i"].to_numpy(), k["j"].to_numpy()] = k["v"].to_numpy()
    return out


def lab_inputs(args: argparse.Namespace, specs: list[tuple[str, float]]) -> tuple[list, list[str], np.ndarray, np.ndarray, list]:
    """实验室日线算因子，对齐到现行信号的 日期 × 股票：(日期, 代码, 现行信号, 成交额, [带方向的因子])"""
    sig: pl.DataFrame = pl.read_parquet(Path(args.lab) / "signal" / f"{args.signal}.parquet")
    dates: list = sorted(sig["datetime"].unique().to_list())
    vts: list[str] = sorted(sig["vt_symbol"].unique().to_list())
    d_idx: dict = {d: k for k, d in enumerate(dates)}
    s_idx: dict = {s: k for k, s in enumerate(vts)}
    shape: tuple[int, int] = (len(dates), len(vts))
    names: list[str] = [n for n, _ in specs]

    log(f"实验室日线算因子 {names}：{len(vts)} 只")
    start: datetime = dates[0] - timedelta(days=WARMUP_DAYS)
    frames: list[pl.DataFrame] = []
    for vt in vts:
        path: Path = Path(args.lab) / "daily" / f"{vt}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"信号里有 {vt}，实验室没有它的日线：{path}")
        bars: pl.DataFrame = pl.read_parquet(path, columns=["datetime", "close", "volume", "turnover"])
        frames.append(lab_factor_frame(bars.filter(pl.col("datetime") >= start), names)
                      .with_columns(pl.lit(vt).alias("vt_symbol")))
    fac: pl.DataFrame = pl.concat(frames)

    comp: np.ndarray = to_matrix(sig.rename({"signal": "v"}), "v", d_idx, s_idx, shape)
    amount: np.ndarray = to_matrix(fac, "turnover", d_idx, s_idx, shape)
    mats: list[np.ndarray] = []
    for name, sign in specs:
        f: np.ndarray = to_matrix(fac, name, d_idx, s_idx, shape) * sign
        f[~np.isfinite(f)] = np.nan
        mats.append(f)
    return dates, vts, comp, amount, mats


def panel_inputs(args: argparse.Namespace, specs: list[tuple[str, float]]) -> tuple[list, list[str], np.ndarray, np.ndarray, list]:
    """Qlib 面板上算因子（研究用）"""
    p, comp, registry = load_inputs(args)
    mats: list[np.ndarray] = []
    for name, sign in specs:
        f: np.ndarray = np.asarray(registry[name][1](p), dtype=np.float64) * sign
        f[~np.isfinite(f)] = np.nan
        mats.append(f)
    dates: list[datetime] = [datetime.strptime(d, "%Y-%m-%d") for d in p.dates]
    return dates, qlib_to_vt(p.symbols), comp, p.amount, mats


def main() -> None:
    args: argparse.Namespace = parse_args()
    specs: list[tuple[str, float]] = parse_factors(args.factors)
    if args.source == "lab":
        unknown: list[str] = [n for n, _ in specs if n not in LAB_FACTORS]
        if unknown:
            raise SystemExit(f"--source lab 只有这些因子：{list(LAB_FACTORS)}，没有 {unknown}")
        dates, vts, comp, amount, mats = lab_inputs(args, specs)
    else:
        dates, vts, comp, amount, mats = panel_inputs(args, specs)
    log("因子：" + "、".join(f"{n} 方向 {s:+.0f}" for n, s in specs))

    pool: np.ndarray = pool_mask(comp, amount >= args.min_amount, args.keep)
    sig: pl.DataFrame = to_signal(two_stage(comp, pool, mats), dates, vts)
    out: Path = Path(args.lab) / "signal" / f"{args.name}.parquet"
    tmp: Path = out.with_suffix(".parquet.tmp")       # 先写临时文件再改名，读的人不会读到半截
    sig.write_parquet(tmp)
    os.replace(tmp, out)
    log(f"信号 {args.name}（{args.source}）：{sig.height:,} 行，"
        f"{sig['datetime'].min():%Y-%m-%d} ~ {sig['datetime'].max():%Y-%m-%d}；{out}")


if __name__ == "__main__":
    main()
