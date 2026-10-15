"""
情绪龙头：Qlib + LightGBM 按年滚动训练

输入 emotion_data.py 产出的候选表（每天封涨停的非ST、非次新股票及其特征），
预测"次日开盘买、再下一日开盘卖"的收益在当天候选里的排序。

只用次日能买到的样本训练：次日开盘就封死涨停的票现实中买不到，它们的
"收益"学了也用不上，反而会让模型去偏好最强、最买不到的那批。

滚动：每年用截至前两年末的数据训练、前一年做早停验证、预测当年，
与现有多因子策略的口径一致。标签在当天候选内做截面排序归一化，
弱化市场整体冷热对标签的影响，让模型专注于"同一天里谁更好"。

用法：
    python emotion_model.py
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))


FEATURES: list[str] = [
    # 个股：连板与涨停强度
    "lb", "lb_rel", "is_top_lb", "zt_5", "zt_10", "zt_20", "one_word",
    "open_gap", "low_gap", "body",
    # 个股：量价
    "ret_5", "ret_10", "ret_20", "vol_10", "dist_high_60",
    "amount_ratio", "log_amount", "amount_rank", "price", "chinext",
    # 全市场情绪
    "mkt_n_zt", "mkt_n_dt", "mkt_n_zhaban", "mkt_zhaban_rate",
    "mkt_max_lb", "mkt_n_lb2", "mkt_prev_zt_ret", "mkt_prev_lb2_ret",
    # 数据驱动的题材
    "theme_peers", "theme_corr",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="情绪龙头 Qlib + LightGBM 滚动训练")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--first-year", type=int, default=2019)
    parser.add_argument("--last-year", type=int, default=2026)
    parser.add_argument("--signal-name", default="emotion_lgb")
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def to_qlib_frame(cand: pl.DataFrame) -> pd.DataFrame:
    """候选表转成 Qlib StaticDataLoader 要的格式：索引 (datetime, instrument)，两层列"""
    pdf: pd.DataFrame = cand.select(["datetime", "vt_symbol", *FEATURES, "label"]).to_pandas()
    pdf = pdf.rename(columns={"vt_symbol": "instrument"}).set_index(["datetime", "instrument"]).sort_index()

    pdf.columns = pd.MultiIndex.from_tuples(
        [("feature", c) for c in FEATURES] + [("label", "LABEL0")]
    )
    return pdf.astype("float32")


def rank_ic(pred: pd.Series, label: pd.Series) -> pd.Series:
    """逐日 RankIC"""
    df = pd.DataFrame({"p": pred, "y": label}).dropna()
    return df.groupby(level="datetime").apply(lambda g: g["p"].rank().corr(g["y"].rank()) if len(g) > 2 else np.nan)


def main() -> None:
    args: argparse.Namespace = parse_args()

    import qlib
    from qlib.constant import REG_CN
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.data.dataset.loader import StaticDataLoader
    from qlib.data.dataset.processor import CSRankNorm, DropnaLabel

    from vnpy.alpha import AlphaLab

    qlib.init(
        provider_uri="D:/WorkSpace/alpha_lab/qlib_cn_v2", region=REG_CN, kernels=1,
        exp_manager={
            "class": "MLflowExpManager", "module_path": "qlib.workflow.expm",
            "kwargs": {"uri": "sqlite:///D:/WorkSpace/alpha_lab/qlib_mlruns/mlflow.db",
                       "default_exp_name": "emotion"},
        },
    )

    cand: pl.DataFrame = pl.read_parquet(Path(args.lab) / "emotion" / "candidates.parquet")
    log(f"候选 {cand.height:,} 行，其中次日可买入 {cand['fillable'].sum():,} 行")

    # 训练只用次日买得到的样本；预测时全部候选都给分，回测再按可成交过滤
    train_frame: pd.DataFrame = to_qlib_frame(cand.filter(pl.col("fillable")))
    all_frame: pd.DataFrame = to_qlib_frame(cand)

    preds: list[pd.Series] = []
    for year in range(args.first_year, args.last_year + 1):
        segments: dict = {
            "train": ("2016-01-01", f"{year - 2}-12-31"),
            "valid": (f"{year - 1}-01-01", f"{year - 1}-12-31"),
        }

        handler = DataHandlerLP(
            data_loader=StaticDataLoader(config=train_frame),
            learn_processors=[DropnaLabel(), CSRankNorm(fields_group="label")],
            infer_processors=[],
        )
        model = LGBModel(
            loss="mse", learning_rate=0.03, num_leaves=31, max_depth=6,
            min_data_in_leaf=300, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
            lambda_l1=1.0, lambda_l2=10.0, num_boost_round=1000, early_stopping_rounds=50,
            num_threads=8, verbosity=-1,
        )
        model.fit(DatasetH(handler=handler, segments=segments))

        # 预测当年全部候选
        test: pd.DataFrame = all_frame.loc[pd.IndexSlice[f"{year}-01-01":f"{year}-12-31", :], :]
        if test.empty:
            continue

        pred = pd.Series(model.model.predict(test["feature"].values), index=test.index, name="score")
        preds.append(pred)

        fill_idx = train_frame.index.intersection(test.index)
        ic = rank_ic(pred.loc[fill_idx], train_frame.loc[fill_idx, ("label", "LABEL0")])
        log(f"{year}：训练至 {year - 2} 年末，最优 {model.model.best_iteration} 轮；"
            f"当年 {test.index.get_level_values(0).nunique()} 天，RankIC 均值 {ic.mean():.4f}，"
            f"IC>0 天数 {(ic > 0).mean():.0%}")

    pred_all: pd.Series = pd.concat(preds)
    frame = pred_all.rename("signal").reset_index()

    signal: pl.DataFrame = pl.from_pandas(frame).rename({"instrument": "vt_symbol"}).with_columns(
        pl.col("datetime").cast(pl.Datetime("us")), pl.col("signal").cast(pl.Float64),
    ).sort(["datetime", "vt_symbol"])

    AlphaLab(args.lab).save_signal(args.signal_name, signal)
    log(f"信号 {args.signal_name}：{signal.height:,} 行，{signal['datetime'].n_unique()} 天")

    # 特征重要性（最后一折）
    imp = pd.Series(model.model.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    log("特征重要性（最后一折，按 gain）：")
    for name, v in imp.head(12).items():
        print(f"    {name:20s} {v / imp.sum():6.1%}")


if __name__ == "__main__":
    main()
