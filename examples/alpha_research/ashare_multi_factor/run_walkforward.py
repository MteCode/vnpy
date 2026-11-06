"""
滚动训练（walk-forward）生成连续样本外信号

为什么需要
----------
一次性划分训练/测试同样是样本外，但它把结论押在**一个**训练窗口上。
如果那段时期恰好特殊（比如2017-2019正好是小盘股最差的三年），
整个测试期的结果就建立在这一次抽样上。

滚动训练每年用"当时能看到的全部数据"重新定一次因子权重，再预测下一年，
把各年拼成连续的样本外信号。这既避免押单一窗口，也更贴近实盘流程——
没人会把2019年定的权重用到2026年。

成本几乎为零
------------
因子只跟行情有关，算一次就够（这是唯一昂贵的步骤）。每年重定权重
只是在已算好的因子上求个IC均值，几秒钟。所以滚动7次和跑1次总时间相近。
换成LightGBM就完全不同，每折都要重训。

用法：
    python run_walkforward.py --lab D:/WorkSpace/alpha_lab/ashare10y_v2
"""

import argparse
import gc
import sys
from datetime import datetime
from functools import partial
from pathlib import Path

import polars as pl

from vnpy.trader.constant import Interval

from vnpy.alpha import AlphaLab, logger
from vnpy.alpha.dataset import process_cs_norm, process_drop_na, process_replace_inf

sys.path.insert(0, str(Path(__file__).parent))

from ashare_dataset import EXTRA_FACTORS, FACTOR_DIRECTIONS, AShareMultiFactor   # noqa: E402
from download_common import Board, filter_boards, parse_boards         # noqa: E402
from factor_signal import (                                           # noqa: E402
    calculate_ic_on_df,
    compose_signal_on_df,
    slice_by_date,
)
from st_filter import apply_st_filter                                 # noqa: E402


# 因子最长回看窗口120个交易日，额外多加载一段用于预热
EXTENDED_DAYS: int = 250

MARKET_UNIVERSE_KEY: str = "ASHARE"


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="滚动训练生成连续样本外信号")

    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--universe", default=MARKET_UNIVERSE_KEY)
    parser.add_argument("--start", default="2016-01-01", help="数据起始日期")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--first-oos-year", type=int, default=2019, help="第一个样本外年份")
    parser.add_argument(
        "--window", type=int, default=0,
        help="训练窗口年数。0表示扩展窗口（用上第一年起的全部历史），"
             "设为3则只用最近3年，适合因子有效性漂移较快的情况"
    )
    parser.add_argument("--min-abs-ic", type=float, default=0.005, help="因子入选的IC绝对值门槛")
    parser.add_argument("--exclude-boards", default="star,bse")
    parser.add_argument("--signal-name", default="walkforward")
    parser.add_argument("--extra-factors", nargs="*", default=[], choices=list(EXTRA_FACTORS),
                        help="在现行 43 个因子之外加入的候选因子（研究用；实盘信号不要加）")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--vwap", choices=["raw", "adjusted"], default="raw",
        help="成交均价口径：raw = 不复权（原口径，除权日有假跳空）；adjusted = 按当天复权系数换成与收盘价同口径",
    )

    return parser.parse_args()


def build_dataset(lab: AlphaLab, args: argparse.Namespace, universe: list[str]) -> AShareMultiFactor:
    """加载行情并计算因子（整个流程里唯一昂贵的一步）"""
    df: pl.DataFrame | None = lab.load_bar_df(
        universe, Interval.DAILY, args.start, args.end, EXTENDED_DAYS
    )
    if df is None or df.is_empty():
        raise RuntimeError("行情数据为空")

    logger.info(f"行情数据共{df.height:,}行")

    if args.vwap == "adjusted":
        df = adjust_vwap(df)
        logger.info("成交均价已按复权系数换成与收盘价同口径")

    dataset = AShareMultiFactor(
        df,
        train_period=(args.start, args.start),
        valid_period=(args.start, args.start),
        test_period=(args.start, args.end),
        extra_factors=args.extra_factors,
    )

    dataset.add_processor("infer", process_replace_inf)
    dataset.add_processor("learn", partial(process_drop_na, names=["label"]))
    dataset.add_processor("learn", partial(process_cs_norm, names=["label"], method="zscore"))

    # 全市场的成分是按每只股票K线的实际起止日期生成的，再按月份边界截断
    # 反而会切掉数据，而且这个筛选是逐股票全表扫描，全市场规模下慢两个数量级
    dataset.prepare_data(None, max_workers=args.workers)
    dataset.process_data()

    # 硬性条件：剔除 ST。缺 ST 数据直接报错，不静默放行
    learn_cut, infer_cut = apply_st_filter(dataset, args.lab)
    logger.info(f"剔除 ST 股票：训练集 {learn_cut:,} 行，预测集 {infer_cut:,} 行")

    # 滚动只用 learn_df / infer_df。原始行情、合并结果、raw_df 各是一份全量大表，
    # 留着会让后面逐年切片时内存见顶：2026-10-19 机器已提交内存紧张时，训练到
    # 2024 年那一折（660 万行）分配失败。计算不变，只是提前释放
    for attr in ("df", "result_df", "raw_df"):
        if hasattr(dataset, attr):
            setattr(dataset, attr, None)
    dataset.feature_results.clear()
    gc.collect()

    return dataset


def adjust_vwap(df: pl.DataFrame) -> pl.DataFrame:
    """
    成交均价换成与 close 同口径

    load_bar_df 的 vwap = 成交额 / 成交量，是不复权价；close 是后复权价再除以首日收盘。
    open_interest 存的是当天不复权收盘价，所以当天的换算系数 = close / open_interest。
    不换算时，除权日 vwap 相对前一日有假跳空（分红送转越多跳得越大）。
    """
    return df.with_columns(
        pl.when(pl.col("open_interest") > 0)
        .then(pl.col("vwap") * pl.col("close") / pl.col("open_interest"))
        .otherwise(None)
        .alias("vwap")
    )


def run_folds(dataset: AShareMultiFactor, args: argparse.Namespace) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    逐年滚动：用截至上一年末的数据定权重，预测当年

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame]
        (拼接后的信号, 各年因子权重明细)
    """
    names: list[str] = list(FACTOR_DIRECTIONS) + list(getattr(args, "extra_factors", []))

    last_year: int = int(args.end[:4])

    # 训练集末尾剔除标签还没走完的日子。标签是 t+1 到 t+1+h 日的收益，
    # 当年第一个信号日收盘时，上一年最后 h 个交易日的标签要用到当年的价格，
    # 实盘那天还看不到。多剔一天留余量
    purge: int = dataset.label_horizon + 1
    days: list = dataset.infer_df["datetime"].unique().sort().to_list()

    signals: list[pl.DataFrame] = []
    weight_records: list[dict] = []

    for year in range(args.first_oos_year, last_year + 1):
        before: list = [d for d in days if d.year < year]
        if len(before) <= purge:
            logger.warning(f"{year}年之前的交易日不足，跳过")
            continue
        train_end: str = before[-1 - purge].strftime("%Y-%m-%d")
        train_start: str = args.start if not args.window else f"{year - args.window}-01-01"

        if train_start >= train_end:
            logger.warning(f"{year}年训练窗口为空，跳过")
            continue

        train_df: pl.DataFrame = slice_by_date(dataset.learn_df, train_start, train_end)
        if train_df.is_empty():
            logger.warning(f"{year}年训练数据为空，跳过")
            continue

        ic_df: pl.DataFrame = calculate_ic_on_df(train_df, names)
        ic_df = ic_df.filter(pl.col("ic").abs() >= args.min_abs_ic)

        if ic_df.is_empty():
            logger.warning(f"{year}年没有因子达到IC门槛，跳过")
            continue

        weights: dict[str, float] = dict(zip(ic_df["factor"], ic_df["ic"], strict=True))

        test_df: pl.DataFrame = slice_by_date(
            dataset.infer_df, f"{year}-01-01", f"{year}-12-31"
        )
        if test_df.is_empty():
            logger.warning(f"{year}年没有可预测的数据，跳过")
            continue

        signals.append(compose_signal_on_df(test_df, weights))

        for row in ic_df.iter_rows(named=True):
            weight_records.append({"year": year, "factor": row["factor"], "ic": row["ic"]})

        logger.info(
            f"{year}年：训练 {train_start}~{train_end}（{train_df.height:,}行），"
            f"入选因子{ic_df.height}个，预测{test_df.height:,}行"
        )

    if not signals:
        raise RuntimeError("没有生成任何信号")

    return pl.concat(signals), pl.DataFrame(weight_records)


def report_weight_drift(weight_df: pl.DataFrame) -> None:
    """
    报告因子权重的逐年漂移

    这张表回答一个关键问题：滚动训练到底有没有必要。
    权重基本不动，说明固定权重也够用，滚动只是增加复杂度；
    权重大幅摆动甚至变号，说明固定权重会过时，滚动确有价值。
    """
    pivot: pl.DataFrame = weight_df.pivot(values="ic", index="factor", on="year")

    year_cols: list[str] = [c for c in pivot.columns if c != "factor"]

    stats: pl.DataFrame = pivot.with_columns(
        pl.mean_horizontal([pl.col(c) for c in year_cols]).alias("均值"),
        pl.concat_list([pl.col(c) for c in year_cols]).list.std().alias("标准差"),
        pl.concat_list([pl.col(c) for c in year_cols])
        .list.eval(pl.element() > 0).list.sum().alias("为正年数"),
    ).with_columns(
        (pl.col("标准差") / pl.col("均值").abs()).alias("变异系数")
    ).sort(pl.col("均值").abs(), descending=True)

    logger.info("因子权重逐年漂移（IC值，按均值绝对值排序）：")
    with pl.Config(tbl_rows=25, tbl_cols=20, float_precision=4):
        print(stats.head(20))

    n_years: int = len(year_cols)
    flipped: int = stats.filter(
        (pl.col("为正年数") > 0) & (pl.col("为正年数") < n_years)
    ).height

    logger.info(
        f"共{stats.height}个因子、{n_years}个年份："
        f"{flipped}个因子的IC符号在不同年份间发生过翻转"
    )


def main() -> None:
    """主函数"""
    args: argparse.Namespace = parse_args()

    lab: AlphaLab = AlphaLab(args.lab)

    universe: list[str] = lab.load_component_symbols(args.universe, args.start, args.end)
    if not universe:
        raise RuntimeError(f"股票池{args.universe}为空")

    exclude: set[Board] = parse_boards(args.exclude_boards)
    if exclude:
        before: int = len(universe)
        universe = filter_boards(universe, exclude)
        names: str = "、".join(b.value for b in exclude)
        logger.info(f"排除{names}，股票池 {before} -> {len(universe)} 只")

    logger.info("开始计算因子，这一步耗时最长")
    dataset: AShareMultiFactor = build_dataset(lab, args, universe)

    logger.info("因子计算完成，开始逐年滚动")
    signal, weight_df = run_folds(dataset, args)

    logger.info(
        f"信号合计{signal.height:,}行，"
        f"覆盖 {str(signal['datetime'].min())[:10]} ~ {str(signal['datetime'].max())[:10]}"
        f"（{signal['datetime'].n_unique()}个交易日）"
    )

    lab.save_signal(args.signal_name, signal)
    logger.info(f"信号已保存为 {args.signal_name}")

    # 逐年因子权重（全精度）另存一份：QMT 内置版策略把当年权重写死在代码里，从这里导出
    weight_path: Path = Path(args.lab) / "mining" / f"{args.signal_name}_weights.parquet"
    weight_df.write_parquet(weight_path)
    logger.info(f"因子权重已保存：{weight_path}")

    report_weight_drift(weight_df)


if __name__ == "__main__":
    main()
