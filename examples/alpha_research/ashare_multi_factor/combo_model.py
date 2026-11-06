"""
因子库 + LightGBM 组合：把通过验证的因子一起喂给模型，按年滚动训练

特征
----
因子库里通过验证的因子（量价、财务、挖掘），按**验证期** |ICIR| 取前 N 个——
挑选只用挖掘期和验证期的信息，测试期不参与。每个因子逐日截面排名归一到 0~1，
缺失留给 LightGBM 自己处理。

标签：t+1 开盘买、t+6 开盘卖的收益，逐日截面排名归一（只学"同一天谁更好"）。

滚动：预测 Y 年时，用 2016 ~ Y-2 年训练、Y-1 年早停，与现有 walkforward 同口径。
2021-2022 年的预测用于在验证期挑持仓数与调仓周期，2023 年起的预测只在测试期跑一次
（交给 mined_backtest.py）。

股票池：ashare_nost（按时点剔除 ST，并剔除科创板、北交所）。

内存：训练集隔几天取一天（--train-step），预测集取 2021 年以来每一天，
特征逐个算完立即抽取所需的行，不在内存里堆整张三维表。

用法：
    python combo_model.py
    python combo_model.py --top 40 --signal-name combo_lgb40
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

import factor_library as fl                                           # noqa: E402
from factor_mining import QLIB_DATA, cache_dir, cs_rank, daily_rank_ic, ic_stats, lead   # noqa: E402

PRED_FROM: str = "2021-01-01"


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="因子库 + LightGBM 组合")
    parser.add_argument("--qlib-data", default=QLIB_DATA)
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    parser.add_argument("--top", type=int, default=60, help="按验证期 |ICIR| 取前几个因子")
    parser.add_argument("--train-step", type=int, default=3, help="训练集每隔几天取一天")
    parser.add_argument("--signal-name", default="combo_lgb")
    return parser.parse_args()


def choose_features(out_dir: Path, top: int) -> list[str]:
    """通过验证的因子按验证期 |ICIR| 排序取前 top 个（只看挖掘期与验证期）"""
    frames: list[pl.DataFrame] = []
    for name in ("ic_report_all.csv", "ic_report_fin.csv"):
        p: Path = out_dir / name
        if p.exists():
            frames.append(pl.read_csv(p, infer_schema_length=0).select(
                "name", "category", pl.col("pass_valid") == "true", pl.col("valid_icir").cast(pl.Float64)))
    rep: pl.DataFrame = pl.concat(frames).unique("name", keep="last")
    chosen: pl.DataFrame = rep.filter(pl.col("pass_valid")).sort(pl.col("valid_icir").abs(), descending=True).head(top)
    return chosen["name"].to_list()


def main() -> None:
    args: argparse.Namespace = parse_args()
    import lightgbm as lgb

    out_dir: Path = cache_dir(args.lab, "factor_lib", args.qlib_data)
    names: list[str] = choose_features(out_dir, args.top)
    log(f"特征 {len(names)} 个（通过验证、按验证期 |ICIR| 取前 {args.top}）")

    data, dates, symbols = fl.load_panel(args.qlib_data, out_dir / "panel.npz")
    basic = fl.load_basic(Path(args.tushare), dates, symbols, out_dir / "basic.npz")
    index = fl.load_index(dates, out_dir / "index_daily.parquet")
    p = fl.Panel(data, dates, symbols, basic, index)

    registry = dict(fl.FACTORS)
    if any(n not in registry for n in names):
        import fin_factors
        registry.update({k: v for k, v in fin_factors.FACTORS.items() if k not in registry})
        p.fin = fin_factors.load_fin(Path(args.tushare), dates, symbols, out_dir / "fin_quarterly.parquet")
        p.dividend = fin_factors.load_dividend(Path(args.tushare), dates, symbols)
    mined_path: Path = Path(args.lab) / "mining" / "mined_factors.json"
    if mined_path.exists():
        from factor_mining import evaluate, neutralize, parse_formula
        with np.errstate(invalid="ignore", divide="ignore"):
            z = cs_rank(np.log(fl.ts_mean(p.amount, 20)))
        tree = {"open": p.o, "high": p.h, "low": p.l, "close": p.c, "vwap": p.vw, "volume": p.v, "ret": p.ret}
        for r in json.loads(mined_path.read_text(encoding="utf-8"))["selected"]:
            registry.setdefault(r["name"], ("mined", lambda _p, fm=r["formula"]: neutralize(
                evaluate(parse_formula(fm), tree), z)))

    with np.errstate(invalid="ignore", divide="ignore"):
        ret5: np.ndarray = lead(p.o, 6) / lead(p.o, 1) - 1
    ret5[~np.isfinite(ret5)] = np.nan
    label: np.ndarray = cs_rank(ret5)

    d: np.ndarray = np.array(dates)
    years: np.ndarray = np.array([int(x[:4]) for x in dates])
    has_px: np.ndarray = ~np.isnan(p.c)

    # 训练行：有标签，隔 train_step 天取一天；预测行：2021 年起每天、有价格
    train_days: np.ndarray = np.arange(0, len(dates), args.train_step)
    tr_mask: np.ndarray = np.zeros_like(has_px)
    tr_mask[train_days] = True
    tr_mask &= ~np.isnan(label)
    pr_mask: np.ndarray = has_px & (d >= PRED_FROM)[:, None]
    tr_t, tr_s = np.nonzero(tr_mask)
    pr_t, pr_s = np.nonzero(pr_mask)
    log(f"训练样本 {len(tr_t):,} 行（每 {args.train_step} 天取一天），预测 {len(pr_t):,} 行（{PRED_FROM} 起）")

    X_tr: np.ndarray = np.empty((len(tr_t), len(names)), dtype=np.float32)
    X_pr: np.ndarray = np.empty((len(pr_t), len(names)), dtype=np.float32)
    for k, name in enumerate(names):
        t0: float = time.time()
        f: np.ndarray = registry[name][1](p).astype(np.float64)
        f[~np.isfinite(f)] = np.nan
        r: np.ndarray = cs_rank(f)
        X_tr[:, k], X_pr[:, k] = r[tr_t, tr_s], r[pr_t, pr_s]
        if hasattr(p, "fin"):
            p.fin.clear()
        log(f"  [{k + 1}/{len(names)}] {name} {time.time() - t0:.1f}s")
    y_tr: np.ndarray = label[tr_t, tr_s].astype(np.float32)
    yr_tr, yr_pr = years[tr_t], years[pr_t]

    pred: np.ndarray = np.full(len(pr_t), np.nan, dtype=np.float32)
    importance: np.ndarray = np.zeros(len(names))
    params: dict = dict(objective="regression", learning_rate=0.03, num_leaves=63, max_depth=7,
                        min_data_in_leaf=500, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                        lambda_l1=1.0, lambda_l2=10.0, num_threads=8, verbosity=-1)
    for year in range(int(PRED_FROM[:4]), years.max() + 1):
        # 标签要往后看 6 天：训练集、验证集末尾 6 个交易日的标签会伸进下一段，剔掉（purge）
        first_y1: int = int(np.argmax(years == year - 1))
        first_y: int = int(np.argmax(years == year)) if (years == year).any() else len(dates)
        tr: np.ndarray = (yr_tr <= year - 2) & (tr_t < first_y1 - 6)
        va: np.ndarray = (yr_tr == year - 1) & (tr_t < first_y - 6)
        booster = lgb.train(params, lgb.Dataset(X_tr[tr], y_tr[tr]), num_boost_round=1000,
                            valid_sets=[lgb.Dataset(X_tr[va], y_tr[va])],
                            callbacks=[lgb.early_stopping(50, verbose=False)])
        sel: np.ndarray = yr_pr == year
        pred[sel] = booster.predict(X_pr[sel], num_iteration=booster.best_iteration)
        importance += booster.feature_importance("gain")
        log(f"{year}：训练 2016~{year - 2}（{tr.sum():,} 行），{year - 1} 早停，最优 {booster.best_iteration} 轮，"
            f"预测 {sel.sum():,} 行")

    score: np.ndarray = np.full(p.c.shape, np.nan)
    score[pr_t, pr_s] = pred
    for name_, (a, b) in fl.SPLITS.items():
        if name_ == "train":
            continue
        rows: np.ndarray = np.flatnonzero((d >= a) & (d <= b))
        s = ic_stats(daily_rank_ic(score, ret5, rows))
        with np.errstate(invalid="ignore", divide="ignore"):
            buyable = (fl.ts_mean(p.amount, 20) >= 5e6) & ~(lead(p.o, 1) / p.c - 1 >= 0.095)
        log(f"{name_}：RankIC {s['ic']:.4f}，ICIR {s['icir']:.3f}，前10超额 "
            f"{fl.top_excess(score, ret5, rows, buyable, 10):+.2f}%/5天，前50 {fl.top_excess(score, ret5, rows, buyable, 50):+.2f}%")

    from factor_mining import save_signal
    rows_sig: np.ndarray = np.flatnonzero(d >= PRED_FROM)
    save_signal(args.lab, args.signal_name, score, 1.0, rows_sig, dates, symbols)
    log(f"信号 {args.signal_name} 已存入实验室（{dates[rows_sig[0]]} ~ {dates[rows_sig[-1]]}）")

    order: np.ndarray = np.argsort(-importance)
    log("特征重要性（各年合计 gain，前 15）：")
    for i in order[:15]:
        print(f"    {names[i]:32s} {importance[i] / importance.sum():6.1%}")


if __name__ == "__main__":
    main()
