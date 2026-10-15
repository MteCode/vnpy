"""
Qlib 训练、信号接回 vnpy 的示例

流程：
    1. Qlib 读 export_qlib_data.py 转换好的数据（股票池 ashare_nost：
       剔除科创板、北交所，按时点剔除 ST 期间）
    2. Alpha158 因子 + LightGBM，按 Qlib 官方基准的参数训练
    3. 测试段的预测值转换成 vnpy 的信号格式 (datetime, vt_symbol, signal)，
       存进研究实验室的 signal 目录
    4. 之后在 vnpy 里就和其他信号一样用：回测界面、compare_signals.py、
       实盘策略改 signal_name 即可

分工：Qlib 只负责训练和出预测。回测和实盘仍走 vnpy——Qlib 自带的回测不懂
A 股的 T+1 细节、最低5元佣金、按手取整、真实价与复权价分开，这些我们这边
都已经处理过。

Qlib 的标签是 Ref($close,-2)/Ref($close,-1)-1（次日买入、持有1天的收益），
现有的 walkforward 信号是5日收益。对比时注意这个差别。

用法：
    python qlib_example.py
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qlib 训练并把信号接回 vnpy")
    parser.add_argument("--qlib-data", default=r"D:\WorkSpace\alpha_lab\qlib_cn")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y")
    parser.add_argument("--instruments", default="ashare_nost")
    parser.add_argument("--train", nargs=2, default=["2019-01-01", "2022-12-31"])
    parser.add_argument("--valid", nargs=2, default=["2023-01-01", "2023-12-31"])
    parser.add_argument("--test", nargs=2, default=["2024-01-01", "2026-10-14"])
    parser.add_argument("--signal-name", default="qlib_lgb_alpha158")
    parser.add_argument(
        "--kernels", type=int, default=2,
        help="Qlib 读数据的并行进程数。全市场 Alpha158 内存占用很大，开多了会把内存打满"
    )
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def main() -> None:
    args: argparse.Namespace = parse_args()

    import qlib
    from qlib.constant import REG_CN
    from qlib.contrib.data.handler import Alpha158
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH

    from vnpy.alpha import AlphaLab
    from export_qlib_data import from_qlib_code
    from st_filter import count_st, require_st_periods

    qlib.init(provider_uri=args.qlib_data, region=REG_CN, kernels=args.kernels)
    log(f"Qlib 数据源 {args.qlib_data}，股票池 {args.instruments}")

    log("构造 Alpha158 数据集（因子计算，全市场需要一段时间）")
    handler = Alpha158(
        instruments=args.instruments,
        start_time=args.train[0],
        end_time=args.test[1],
        fit_start_time=args.train[0],
        fit_end_time=args.train[1],
    )
    dataset = DatasetH(
        handler=handler,
        segments={
            "train": tuple(args.train),
            "valid": tuple(args.valid),
            "test": tuple(args.test),
        },
    )

    # Qlib 官方基准里 Alpha158 + LightGBM 的参数
    model = LGBModel(
        loss="mse",
        colsample_bytree=0.8879,
        learning_rate=0.2,
        subsample=0.8789,
        lambda_l1=205.6999,
        lambda_l2=580.9768,
        max_depth=8,
        num_leaves=210,
        num_threads=8,
    )

    log("训练 LightGBM")
    model.fit(dataset)

    log("预测测试段")
    pred = model.predict(dataset)                     # pd.Series，索引 (datetime, instrument)

    # 测试段的 RankIC，衡量预测与次日收益的排序相关
    label = dataset.prepare("test", col_set="label")
    joined = pred.to_frame("score").join(label.iloc[:, 0].rename("label"), how="inner").dropna()
    daily_ic = joined.groupby(level="datetime").apply(
        lambda g: g["score"].rank().corr(g["label"].rank())
    )
    log(f"测试段 RankIC 均值 {daily_ic.mean():.4f}，ICIR {daily_ic.mean() / daily_ic.std():.3f}，"
        f"共 {len(daily_ic)} 天")

    # 转成 vnpy 的信号格式
    frame = pred.rename("signal").reset_index()
    signal: pl.DataFrame = pl.DataFrame({
        "datetime": frame["datetime"].dt.to_pydatetime(),
        "vt_symbol": [from_qlib_code(c) for c in frame["instrument"]],
        "signal": frame["signal"].astype(float),
    }).with_columns(
        pl.col("datetime").cast(pl.Datetime("us"))
    ).drop_nulls().sort(["datetime", "vt_symbol"])

    # 硬性条件：股票池已按时点剔除 ST，这里再核对一遍，有一行就报错
    st_rows: int = count_st(signal, require_st_periods(args.lab))
    if st_rows:
        raise RuntimeError(f"Qlib 信号里有 {st_rows} 行处于 ST 期间，股票池剔除没有生效")

    lab = AlphaLab(args.lab)
    lab.save_signal(args.signal_name, signal)

    log(f"信号已写入 {args.lab}\\signal\\{args.signal_name}.parquet："
        f"{signal.height:,} 行，{signal['datetime'].n_unique()} 个交易日，"
        f"{str(signal['datetime'].min())[:10]} ~ {str(signal['datetime'].max())[:10]}，ST 行 0")
    log("回测对比：python compare_signals.py --signals walkforward_nost "
        f"{args.signal_name} --require-no-st walkforward_nost {args.signal_name}")


if __name__ == "__main__":
    main()
