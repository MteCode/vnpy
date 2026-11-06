"""
核对 QMT 内置版与本地版算出的结果是否一致

    python qmt_builtin/verify_qmt_port.py factors --n 300     # 抽样股票，逐个因子比对（本地 vnpy 表达式 vs QMT 版 numpy）
    python qmt_builtin/verify_qmt_port.py signal              # 全市场得分与排名 vs 本地信号文件（需要已生成权重）
    python qmt_builtin/verify_qmt_port.py twostage --signal twostage_qmt   # 两段式选股 vs two_stage_signal.py --source lab

不要在每晚信号任务运行期间（约 17:00~18:30）执行：会读实验室日线。
"""

import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import polars as pl

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import ashare20w_qmt as q                                                    # noqa: E402
from ashare_dataset import FACTOR_DIRECTIONS, AShareMultiFactor               # noqa: E402
from download_common import filter_boards, lab_stock_symbols, parse_boards   # noqa: E402
from st_filter import filter_st, require_st_periods                          # noqa: E402

from vnpy.alpha import AlphaLab                                               # noqa: E402
from vnpy.alpha.dataset import process_replace_inf                            # noqa: E402
from vnpy.trader.constant import Interval                                     # noqa: E402

LAB = r"D:\WorkSpace\alpha_lab\ashare10y_v2"


def lab_bars(lab: AlphaLab, symbols: list[str], start: str) -> dict[str, dict]:
    """实验室日线转成 QMT 版的输入格式（代码用实验室写法，不影响计算）"""
    bars: dict[str, dict] = {}
    for s in symbols:
        df = pl.read_parquet(lab.daily_path / f"{s}.parquet").filter(pl.col("datetime") >= datetime.strptime(start, "%Y-%m-%d"))
        if df.is_empty():
            continue
        bar = {"dates": [d.strftime("%Y%m%d") for d in df["datetime"].to_list()]}
        for k, col in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"),
                       ("volume", "volume"), ("amount", "turnover")):
            bar[k] = df[col].to_list()
        bars[s] = q.clean_bars(bar)
    return bars


def check_factors(n: int, seed: int) -> int:
    lab = AlphaLab(LAB)
    symbols = filter_boards(lab_stock_symbols(lab), parse_boards("star,bse"))
    random.seed(seed)
    sample = random.sample(symbols, n)
    end = pl.read_parquet(lab.daily_path / "600000.SSE.parquet")["datetime"].max()
    start = (end - timedelta(days=400)).strftime("%Y-%m-%d")

    # 本地：vnpy 表达式引擎（与 run_walkforward 相同的数据加载与处理）
    df = lab.load_bar_df(sample, Interval.DAILY, start, end.strftime("%Y-%m-%d"), 0)
    ds = AShareMultiFactor(df, train_period=(start, start), valid_period=(start, start),
                           test_period=(start, end.strftime("%Y-%m-%d")))
    ds.add_processor("infer", process_replace_inf)
    ds.prepare_data(None, max_workers=1)
    ds.process_data()
    local = ds.infer_df.filter(pl.col("datetime") == end).to_pandas().set_index("vt_symbol")

    # QMT 版
    bars = lab_bars(lab, sample, start)
    mine = pd.DataFrame.from_dict(q.compute_factor_table(bars, end.strftime("%Y%m%d")), orient="index")

    common = local.index.intersection(mine.index)
    print(f"抽样 {n} 只，{end:%Y-%m-%d} 两边都有 {len(common)} 只")
    worst = []
    for name in FACTOR_DIRECTIONS:
        a = local.loc[common, name].astype(float)
        b = mine.loc[common, name].astype(float)
        both = a.notna() & b.notna()
        diff = (a[both] - b[both]).abs() / (a[both].abs() + 1e-9)
        mismatch_nan = int((a.isna() != b.isna()).sum())
        worst.append((name, float(diff.max()) if len(diff) else 0.0, int((diff > 1e-6).sum()), mismatch_nan))
    bad = [w for w in worst if w[1] > 1e-6 or w[3]]
    for name, mx, cnt, nan in sorted(worst, key=lambda w: -w[1]):
        print(f"  {name:15s} 最大相对误差 {mx:.2e}  超过1e-6的 {cnt:3d} 只  缺失不一致 {nan} 只")
    print("结论：", "全部一致" if not bad else f"{len(bad)} 个因子有差异")
    return 0 if not bad else 1


def check_signal(top: int, name: str = "walkforward", two_stage: bool = False) -> int:
    """
    全市场：QMT 版得分排名 vs 本地信号文件（同一天、同一套权重）

    two_stage：QMT 版再做两段式选股（two_stage_scores），对比 two_stage_signal.py --source lab 生成的信号
    """
    lab = AlphaLab(LAB)
    if not q.WEIGHTS:
        print("ashare20w_qmt.py 里还没有权重，先运行 export_qmt_weights.py")
        return 1
    sig = lab.load_signal(name)
    end = sig["datetime"].max()
    local = sig.filter(pl.col("datetime") == end).sort("signal", descending=True)

    symbols = filter_boards(lab_stock_symbols(lab), parse_boards("star,bse"))
    start = (end - timedelta(days=400)).strftime("%Y-%m-%d")
    bars = {s: b for s, b in lab_bars(lab, symbols, start).items()}
    factors = q.compute_factor_table(bars, end.strftime("%Y%m%d"))
    # 剔除 ST：与本地一致，按 ST 区间表（QMT 里用证券简称）
    keep = set(filter_st(pl.DataFrame({"datetime": [end] * len(factors), "vt_symbol": list(factors)}),
                         require_st_periods(LAB))["vt_symbol"].to_list())
    factors = dict((c, f) for c, f in factors.items() if c in keep)
    ranked = q.score_table(factors, q.WEIGHTS)
    if two_stage:
        ranked = q.two_stage_scores(ranked, factors)
        pool_local = set(local.filter(pl.col("signal") >= 0.5)["vt_symbol"])
        pool_qmt = set(c for c, s in ranked if s >= 0.5)
        print(f"池子：本地 {len(pool_local)} 只，QMT 版 {len(pool_qmt)} 只，不一致 {len(pool_local ^ pool_qmt)} 只")
    scores = pd.Series(dict(ranked)).reindex([c for c, _ in ranked])

    joined = local.to_pandas().set_index("vt_symbol")["signal"].to_frame("local").join(scores.rename("qmt"), how="inner")
    rho = joined["local"].rank().corr(joined["qmt"].rank())
    diff = (joined["local"] - joined["qmt"]).abs().max()
    top_local = list(local["vt_symbol"][:top])
    top_qmt = list(scores.index[:top])
    print(f"{end:%Y-%m-%d}：本地 {local.height} 只，QMT 版 {len(scores)} 只，共同 {len(joined)} 只")
    print(f"得分最大差 {diff:.2e}，排名相关 {rho:.6f}；前 {top} 名重合 {len(set(top_local) & set(top_qmt))} 只")
    print("本地前 10：", top_local[:10])
    print("QMT 前 10：", top_qmt[:10])
    return 0 if len(set(top_local) & set(top_qmt)) >= top - 1 else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["factors", "signal", "twostage"])
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--signal", default="walkforward")
    a = p.parse_args()
    if a.what == "factors":
        return check_factors(a.n, a.seed)
    return check_signal(a.top, a.signal, two_stage=a.what == "twostage")


if __name__ == "__main__":
    sys.exit(main())
