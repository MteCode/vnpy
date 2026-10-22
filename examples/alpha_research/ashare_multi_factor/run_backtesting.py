"""
A股多因子策略研究与回测主程序

完整流程：
    行情数据 -> 因子计算 -> 因子预处理 -> 信号合成 -> 策略回测 -> 绩效分析

用法示例：

    # 下载真实行情数据（推荐：tushare取历史成分股 + miniQMT取日线）
    python download_data_tushare.py --components-only --lab ./lab/csi300
    python download_data_qmt.py --universe index --lab ./lab/csi300

    # 或者全市场
    python download_data_qmt.py --universe all --lab ./lab/ashare
    python run_backtesting.py --lab ./lab/ashare --universe ASHARE

    # 用规则法（IC加权）合成信号并回测
    python run_backtesting.py --lab ./lab/csi300

    # 用LightGBM模型合成信号
    python run_backtesting.py --lab ./lab/csi300 --signal model

    # 自定义样本划分（训练集 / 验证集 / 测试集）
    python run_backtesting.py --train 2018-01-01 2022-12-31 --valid 2023-01-01 2023-12-31 --test 2024-01-01 2026-09-18

注意：Windows下因子计算使用spawn方式的多进程，必须放在
      if __name__ == "__main__" 保护块中运行，本脚本已做处理。
"""

import argparse
import sys
from datetime import datetime
from functools import partial
from pathlib import Path

import polars as pl

from vnpy.trader.constant import Interval

from vnpy.alpha import AlphaLab, AlphaDataset, Segment, logger
from vnpy.alpha.dataset import (
    process_replace_inf,
    process_drop_na,
    process_cs_norm,
    process_fill_na,
)
from vnpy.alpha.strategy import BacktestingEngine

# 允许直接以脚本方式运行
sys.path.insert(0, str(Path(__file__).parent))

from ashare_dataset import AShareMultiFactor, FACTOR_DIRECTIONS     # noqa: E402
from download_common import Board, filter_boards, parse_boards       # noqa: E402
from ashare_strategy import AShareMultiFactorStrategy               # noqa: E402
from factor_signal import calculate_composite_signal                # noqa: E402
from st_filter import apply_st_filter, load_st_periods              # noqa: E402
from ashare_backtesting import AShareBacktestingEngine              # noqa: E402


# 因子最长回看窗口为120个交易日，额外多加载一段历史数据用于预热
EXTENDED_DAYS: int = 250

# 全市场股票池的存储键名，需要与下载脚本保持一致
MARKET_UNIVERSE_KEY: str = "ASHARE"


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="A股多因子策略回测")

    # 数据相关
    parser.add_argument("--lab", default="./lab/csi300", help="研究实验室目录")
    parser.add_argument("--index", default="000300.SSE", help="基准指数代码，用于计算超额收益")
    parser.add_argument("--universe", default="", help="股票池在研究实验室中的键名，默认与--index相同；全市场用ASHARE")
    parser.add_argument("--generate-demo", action="store_true", help="生成模拟数据自测，不能用于评估策略表现")
    parser.add_argument(
        "--exclude-boards",
        default="star,bse",
        help="排除的板块，逗号分隔，可选 sse/szse/chinext/star/bse。"
             "默认排除科创板和北交所：两者开户都要求50万资产+2年交易经验，小资金开不了权限。"
             "传空字符串表示不排除"
    )

    # 数据区间
    parser.add_argument("--train", nargs=2, default=["2018-01-01", "2022-12-31"], metavar=("START", "END"))
    parser.add_argument("--valid", nargs=2, default=["2023-01-01", "2023-12-31"], metavar=("START", "END"))
    parser.add_argument("--test", nargs=2, default=["2024-01-01", "2026-09-18"], metavar=("START", "END"))

    # 信号相关
    parser.add_argument("--signal", choices=["score", "model"], default="score", help="信号合成方式")
    parser.add_argument("--weighting", choices=["ic", "equal"], default="ic", help="规则法的因子加权方式")
    parser.add_argument("--label-horizon", type=int, default=5, help="标签持有期（交易日）")

    # 策略参数
    parser.add_argument("--capital", type=float, default=100_000, help="初始资金")
    parser.add_argument("--top-k", type=int, default=10, help="目标持仓数量")
    parser.add_argument("--n-drop", type=int, default=2, help="每次调仓最多淘汰数量")
    parser.add_argument("--rebalance-days", type=int, default=5, help="调仓周期")
    parser.add_argument("--min-days", type=int, default=5, help="最短持有天数")
    parser.add_argument("--min-order-value", type=float, default=10_000, help="单笔委托最小金额，低于此值会被5元最低佣金显著抬高实际费率")

    # 风控参数
    parser.add_argument("--stop-loss", type=float, default=-0.15, help="个股止损线，0表示关闭")
    parser.add_argument("--max-drawdown", type=float, default=-0.15, help="组合最大回撤线，触发后清仓")
    parser.add_argument("--reduce-drawdown", type=float, default=-0.10, help="组合减仓线")
    parser.add_argument("--reduce-scale", type=float, default=0.5, help="触发减仓线后的仓位比例")
    parser.add_argument("--cooldown-days", type=int, default=10, help="清仓后暂停开仓的交易日数")

    # 运行控制
    parser.add_argument(
        "--workers", type=int, default=2,
        help="因子计算的并行进程数。全市场下设4会在把近千万行的表pickle给子进程时"
             "OSError（Windows实测），2是验证过能跑的"
    )
    parser.add_argument("--no-chart", action="store_true", help="不弹出图表窗口")
    parser.add_argument("--export-charts", default="", help="把回测图表导出为HTML文件的目录，后台运行时用这个代替弹窗")
    parser.add_argument("--save-dataset", action="store_true", help="保存因子数据集，全市场规模下会产生数GB文件")
    parser.add_argument("--use-saved-signal", action="store_true", help="跳过因子计算，直接读取上次保存的信号")

    return parser.parse_args()


def build_dataset(lab: AlphaLab, args: argparse.Namespace) -> tuple[AlphaDataset, list[str]]:
    """加载行情数据并计算因子"""
    start: str = args.train[0]
    end: str = args.test[1]

    # 加载股票池（股票池键名可以与基准指数不同，例如全市场用ASHARE、基准仍用沪深300）
    universe: str = args.universe or args.index

    component_symbols: list[str] = lab.load_component_symbols(universe, start, end)
    if not component_symbols:
        raise RuntimeError(f"股票池为空，请检查{args.lab}中是否有{universe}的成分股数据")

    # 剔除不可交易的板块。这一步要放在因子计算之前：
    # 横截面排序应当只在真正可交易的股票之间进行，
    # 否则排名会被买不了的股票稀释
    exclude: set[Board] = parse_boards(args.exclude_boards)

    if exclude:
        before: int = len(component_symbols)
        component_symbols = filter_boards(component_symbols, exclude)

        names: str = "、".join(b.value for b in exclude)
        logger.info(f"排除{names}，股票池 {before} -> {len(component_symbols)} 只")

    if not component_symbols:
        raise RuntimeError("排除板块后股票池为空")

    logger.info(f"股票池共{len(component_symbols)}只股票")

    # 加载行情数据
    df: pl.DataFrame | None = lab.load_bar_df(
        component_symbols,
        Interval.DAILY,
        start,
        end,
        EXTENDED_DAYS
    )
    if df is None or df.is_empty():
        raise RuntimeError("行情数据为空，请先准备数据或使用--generate-demo生成模拟数据")

    logger.info(f"行情数据共{df.height}行")

    # 创建因子数据集
    dataset: AlphaDataset = AShareMultiFactor(
        df,
        train_period=tuple(args.train),
        valid_period=tuple(args.valid),
        test_period=tuple(args.test),
        label_horizon=args.label_horizon
    )

    # 配置预处理流程
    # 推理数据：先处理无穷值；模型模式下再做横截面标准化并填充缺失值
    dataset.add_processor("infer", process_replace_inf)

    if args.signal == "model":
        dataset.add_processor("infer", partial(process_cs_norm, method="robust"))
        dataset.add_processor("infer", partial(process_fill_na, fill_value=0, fill_label=False))

    # 训练数据：剔除标签缺失的样本，并对标签做横截面标准化
    dataset.add_processor("learn", partial(process_drop_na, names=["label"]))
    dataset.add_processor("learn", partial(process_cs_norm, names=["label"], method="zscore"))

    # 计算因子（只保留股票在指数成分股中的时间段）
    #
    # 全市场股票池跳过这一步，有两个原因：
    # 1. 正确性：全市场的"成分"本来就是按每只股票K线的实际起止日期按月生成的，
    #    再按月份边界去截断反而会把上市当月和最后一个月的数据切掉；
    # 2. 性能：prepare_data的筛选是逐股票全表扫描，沪深300是564次扫描110万行，
    #    全市场变成5000多次扫描900万行，慢两个数量级。
    filters: dict | None = None

    if universe != MARKET_UNIVERSE_KEY:
        filters = lab.load_component_filters(universe, start, end)
    else:
        logger.info("全市场股票池，跳过成分股时间段筛选")

    dataset.prepare_data(filters, max_workers=args.workers)
    dataset.process_data()

    # 硬性条件：剔除 ST。缺 ST 数据直接报错，不静默放行
    learn_cut, infer_cut = apply_st_filter(dataset, args.lab)
    logger.info(f"剔除 ST 股票：训练集 {learn_cut:,} 行，预测集 {infer_cut:,} 行")

    return dataset, component_symbols


def build_signal(dataset: AlphaDataset, args: argparse.Namespace) -> pl.DataFrame:
    """合成选股信号"""
    if args.signal == "score":
        signal, weight_df = calculate_composite_signal(
            dataset,
            segment=Segment.TEST,
            directions=FACTOR_DIRECTIONS,
            method=args.weighting
        )

        logger.info("因子权重明细：")
        with pl.Config(tbl_rows=100):
            print(weight_df)

        return signal

    # 机器学习模式：使用LightGBM拟合因子与未来收益的非线性关系
    import numpy as np
    from vnpy.alpha.model.models.lgb_model import LgbModel

    model = LgbModel(
        learning_rate=0.05,
        num_leaves=31,
        num_boost_round=500,
        early_stopping_rounds=50,
        log_evaluation_period=50,
        seed=20240101
    )
    model.fit(dataset)

    predictions: np.ndarray = model.predict(dataset, Segment.TEST)

    test_df: pl.DataFrame = dataset.fetch_infer(Segment.TEST)
    test_df = test_df.with_columns(pl.Series(predictions).alias("signal"))

    return test_df.select(["datetime", "vt_symbol", "signal"])


def export_charts(engine: BacktestingEngine, output_dir: str, benchmark_symbol: str) -> list[Path]:
    """
    把回测图表导出为HTML文件

    vnpy.alpha没有图形界面，引擎的show_chart / show_performance直接调用
    plotly的fig.show()弹浏览器，后台运行或远程执行时用不了。
    这里临时替换Figure.show，把图表落盘成可交互的HTML。
    """
    import plotly.graph_objects as go       # type: ignore

    path: Path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)

    names: list[str] = ["backtesting_result", "performance_analysis"]
    saved: list[Path] = []

    original = go.Figure.show

    def capture(fig, *args, **kwargs) -> None:
        """把本应弹窗的图表写入文件"""
        index: int = len(saved)
        name: str = names[index] if index < len(names) else f"chart_{index + 1}"

        file_path: Path = path.joinpath(f"{name}.html")
        fig.write_html(str(file_path))
        saved.append(file_path)

    go.Figure.show = capture        # type: ignore[method-assign]

    try:
        engine.show_chart()
        engine.show_performance(benchmark_symbol=benchmark_symbol)
    finally:
        go.Figure.show = original   # type: ignore[method-assign]

    for file_path in saved:
        logger.info(f"图表已导出：{file_path}")

    return saved


def run_backtesting(
    lab: AlphaLab,
    signal: pl.DataFrame,
    component_symbols: list[str],
    args: argparse.Namespace
) -> BacktestingEngine:
    """执行策略回测"""
    # 撮合按 A 股实盘规则：停牌不成交、开盘涨停买不到、开盘跌停卖不掉、开盘价加滑点
    engine = AShareBacktestingEngine(lab, st_periods=load_st_periods(args.lab))

    engine.set_parameters(
        vt_symbols=component_symbols,
        interval=Interval.DAILY,
        start=datetime.strptime(args.test[0], "%Y-%m-%d"),
        end=datetime.strptime(args.test[1], "%Y-%m-%d"),
        capital=args.capital,
        annual_days=242
    )

    setting: dict = {
        "top_k": args.top_k,
        "n_drop": args.n_drop,
        "rebalance_days": args.rebalance_days,
        "min_days": args.min_days,
        "min_order_value": args.min_order_value,
        "stop_loss": args.stop_loss,
        "max_drawdown": args.max_drawdown,
        "reduce_drawdown": args.reduce_drawdown,
        "reduce_scale": args.reduce_scale,
        "cooldown_days": args.cooldown_days,
    }
    engine.add_strategy(AShareMultiFactorStrategy, setting, signal)

    engine.load_data()
    engine.run_backtesting()
    engine.calculate_result()
    engine.calculate_statistics()

    # 输出风控触发情况
    risk = engine.strategy.risk
    logger.info(
        f"风控统计：个股止损{risk.stop_loss_count}次，"
        f"组合回撤清仓{risk.halt_count}次，最终{risk.describe()}"
    )

    return engine


def main() -> None:
    """主函数"""
    args: argparse.Namespace = parse_args()

    # 生成模拟数据
    if args.generate_demo:
        # 防呆：模拟数据混进真实数据目录后很难分辨，直接拒绝
        daily_path: Path = Path(args.lab).joinpath("daily")
        if daily_path.exists() and any(daily_path.glob("*.parquet")):
            raise RuntimeError(
                f"{args.lab}中已有行情数据，拒绝写入模拟数据。"
                f"请改用一个空目录，例如 --lab ./lab/demo"
            )

        logger.warning("正在使用模拟数据，结果只能用于验证流程，不能用于评估策略表现")

        from generate_demo_data import generate
        generate(args.lab)

    lab: AlphaLab = AlphaLab(args.lab)

    name: str = f"ashare_multi_factor_{args.signal}"

    # 直接复用上次保存的信号，用于快速迭代策略参数
    # 全市场的因子计算要接近一小时，只为调一下top_k就重算一遍不划算
    if args.use_saved_signal:
        universe: str = args.universe or args.index

        loaded: pl.DataFrame | None = lab.load_signal(name)
        if loaded is None:
            raise RuntimeError(f"找不到已保存的信号{name}，请先不加--use-saved-signal运行一次")

        signal: pl.DataFrame = loaded
        component_symbols: list[str] = lab.load_component_symbols(universe, args.train[0], args.test[1])

        logger.info(f"复用已保存的信号，共{signal.height}行")
    else:
        # 因子计算
        dataset, component_symbols = build_dataset(lab, args)

        # 信号合成
        signal = build_signal(dataset, args)
        logger.info(f"信号数据共{signal.height}行")

        lab.save_signal(name, signal)

        # 因子数据集默认不保存：它包含4份完整的特征矩阵，
        # 全市场规模下pickle会超过7GB并直接把序列化撑爆，
        # 而且保存失败不应该让已经算完的回测前功尽弃
        if args.save_dataset:
            try:
                lab.save_dataset(name, dataset)
            except Exception as ex:                             # noqa: BLE001
                logger.warning(f"保存因子数据集失败（不影响回测）：{type(ex).__name__} {ex}")

    # 策略回测
    engine: BacktestingEngine = run_backtesting(lab, signal, component_symbols, args)

    # 绩效图表
    if args.export_charts:
        export_charts(engine, args.export_charts, args.index)
    elif not args.no_chart:
        engine.show_chart()
        engine.show_performance(benchmark_symbol=args.index)


if __name__ == "__main__":
    main()
