"""
多份信号同口径回测对比

同一套策略参数、同一回测区间、同一股票池、同一初始资金，只换信号，
逐项对比收益、回撤、夏普、换手和逐年表现。

另外逐笔核对每份信号在回测里**买入过多少次 ST**（按买入当天的时点状态）。
剔除 ST 是硬性条件：标了 --require-no-st 的信号只要买过一次 ST，脚本就以
非零退出码结束——说明过滤没有真正生效，结果不能用。

用法：
    python compare_signals.py --signals walkforward walkforward_nost --require-no-st walkforward_nost
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

from vnpy.trader.constant import Direction, Interval

from vnpy.alpha import AlphaLab, logger
from vnpy.alpha.strategy import BacktestingEngine

sys.path.insert(0, str(Path(__file__).parent))

from ashare_strategy import AShareMultiFactorStrategy             # noqa: E402
from download_common import filter_boards, parse_boards           # noqa: E402
from st_filter import filter_st_next_day, require_st_periods, st_symbols_on   # noqa: E402
from ashare_backtesting import AShareBacktestingEngine     # noqa: E402


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="多份信号同口径回测对比")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--signals", nargs="+", required=True, help="要对比的信号名")
    parser.add_argument("--require-no-st", nargs="*", default=[], help="这些信号买过 ST 就报错")
    parser.add_argument(
        "--universe", default="ASHARE",
        help="股票池键名；SIGNAL 表示只用信号里出现过的股票（小股票池策略加载快得多）"
    )
    parser.add_argument("--benchmark", default="000300.SSE")
    parser.add_argument("--exclude-boards", default="star,bse")
    parser.add_argument("--start", default="", help="默认取所有信号共同覆盖的起点")
    parser.add_argument("--end", default="", help="默认取所有信号共同覆盖的终点")
    parser.add_argument("--capital", type=float, default=200_000)
    parser.add_argument("--output", default="", help="把结果写成 JSON")
    parser.add_argument(
        "--report-dir", default="",
        help="生成详细回测报告（Excel 多工作表 + HTML 图表）到这个目录：每日/每月/每年收益、"
             "回撤区间、成交明细、逐笔盈亏、每日持仓、个股贡献等"
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="覆盖策略参数，可多次给出，例如 --set top_k=1 --set max_weight=1.0。"
             "在默认值或 --gui-params 的基础上再覆盖"
    )
    parser.add_argument(
        "--strategy", choices=["default", "daily_topk"], default="default",
        help="daily_topk：每天按排名换股，没有固定调仓日（daily_topk_strategy.py）"
    )
    parser.add_argument(
        "--gui-params", action="store_true",
        help="用回测界面上次保存的组合与风控参数，而不是策略类默认值。"
             "两边参数不同时结果可以差很多，对不上时先用它核对"
    )
    return parser.parse_args()


def common_range(lab: AlphaLab, names: list[str]) -> tuple[str, str]:
    """所有信号共同覆盖的区间。区间超出信号范围时，超出的日子会空转稀释结果"""
    starts, ends = [], []

    for name in names:
        signal: pl.DataFrame | None = lab.load_signal(name)
        if signal is None:
            raise RuntimeError(f"找不到信号 {name}")
        starts.append(str(signal["datetime"].min())[:10])
        ends.append(str(signal["datetime"].max())[:10])

    return max(starts), min(ends)


def require_signal_coverage(signal: pl.DataFrame, start: datetime, end: datetime, calendar: list[datetime]) -> None:
    """Do not silently extend a strategy past its actual daily signals."""
    if not calendar or end.date() > max(calendar).date():
        raise ValueError("回测终点超过可核对的行情日历覆盖范围")
    expected = {d.date() for d in calendar if start.date() <= d.date() <= end.date()}
    observed = {d.date() for d in signal["datetime"].unique().to_list()}
    missing = sorted(expected-observed)
    if not expected or missing:
        raise ValueError(f"信号未完整覆盖回测交易日，缺少 {len(missing)} 日，示例 {missing[:5]}")


def count_st_buys(engine: BacktestingEngine, periods: pl.DataFrame) -> tuple[int, int, list]:
    """
    回测里买入 ST 的笔数

    按买入当天的时点状态判断：当天是 ST 才算，后来才戴帽的不算。
    """
    buys: list = [t for t in engine.trades.values() if t.direction == Direction.LONG]

    cache: dict[str, set[str]] = {}
    hits: list = []

    for t in buys:
        day: str = t.datetime.strftime("%Y-%m-%d")
        if day not in cache:
            cache[day] = st_symbols_on(periods, day)
        if t.vt_symbol in cache[day]:
            hits.append((day, t.vt_symbol))

    return len(hits), len(buys), hits


def yearly_returns(df: pl.DataFrame, value_col: str) -> dict[int, float]:
    """按年的收益率"""
    out: dict[int, float] = {}

    by_year = df.group_by(pl.col("date").dt.year().alias("year")).agg(
        pl.col(value_col).first().alias("first"),
        pl.col(value_col).last().alias("last"),
    ).sort("year")

    prev_last: float | None = None
    for row in by_year.iter_rows(named=True):
        base: float = prev_last if prev_last else row["first"]
        out[row["year"]] = row["last"] / base - 1
        prev_last = row["last"]

    return out


def compound_annual(df: pl.DataFrame, value_col: str, capital: float, annual_days: int = 242) -> float:
    """复利年化（vnpy 的 annual_return 是日均收益 × 242，资金曲线涨得多时会严重高估）"""
    if df.is_empty():
        return 0.0
    last: float = float(df[value_col][-1])
    if last <= 0:
        return -1.0
    return (last / capital) ** (annual_days / df.height) - 1


def drawdown_period(df: pl.DataFrame, value_col: str) -> tuple[str, str, float]:
    """最大回撤的起点（前高）、终点（最低）和幅度"""
    if df.is_empty():
        return "", "", 0.0
    with_peak: pl.DataFrame = df.with_columns(pl.col(value_col).cum_max().alias("peak")).with_columns(
        (pl.col(value_col) / pl.col("peak") - 1).alias("dd")
    )
    trough: int = int(with_peak["dd"].arg_min())
    peak: int = int(with_peak[: trough + 1][value_col].arg_max())
    return (str(with_peak["date"][peak])[:10], str(with_peak["date"][trough])[:10],
            float(with_peak["dd"][trough]))


# 回测界面的参数键，与 vnpy_alphabacktester/ui/widget.py 里 strategy_setting 一致
GUI_PARAM_KEYS: list[str] = [
    "top_k", "n_drop", "rebalance_days", "min_days", "min_order_value",
    "stop_loss", "max_drawdown", "reduce_drawdown", "take_profit", "reentry_days",
]


def parse_overrides(items: list[str], strategy_class: type = AShareMultiFactorStrategy) -> dict:
    """--set key=value 解析成参数字典，数值按策略类默认值的类型转换"""
    out: dict = {}

    for item in items:
        key, _, raw = item.partition("=")
        if not hasattr(strategy_class, key):
            raise SystemExit(f"策略没有参数 {key}")

        default = getattr(strategy_class, key)
        out[key] = type(default)(float(raw)) if isinstance(default, (int, float)) else raw

    return out


def load_gui_params() -> dict:
    """读回测界面上次保存的参数"""
    path: Path = Path.home() / ".vntrader" / "alpha_backtester_setting.json"
    saved: dict = json.loads(path.read_text(encoding="utf-8"))
    return {k: saved[k] for k in GUI_PARAM_KEYS if k in saved}


def run_one(
    lab: AlphaLab,
    name: str,
    vt_symbols: list[str],
    start: datetime,
    end: datetime,
    capital: float,
    periods: pl.DataFrame,
    setting: dict | None = None,
    report_dir: str = "",
    report_params: dict | None = None,
    strategy_class: type = AShareMultiFactorStrategy,
) -> dict:
    """回测一份信号。setting 为空时用策略类默认参数"""
    # 成交在下一个交易日：那天戴帽的也要剔除，否则会买进 ST
    raw_signal: pl.DataFrame = lab.load_signal(name)
    calendar = pl.read_parquet(lab.daily_path / "000300.SSE.parquet", columns=["datetime"])["datetime"].to_list()
    require_signal_coverage(raw_signal, start, end, calendar)
    signal: pl.DataFrame = filter_st_next_day(raw_signal, periods)

    engine = AShareBacktestingEngine(lab, st_periods=periods)
    engine.set_parameters(
        vt_symbols=vt_symbols,
        interval=Interval.DAILY,
        start=start,
        end=end,
        capital=capital,
        annual_days=242,
    )
    engine.add_strategy(strategy_class, setting or {}, signal)

    engine.load_data()
    engine.run_backtesting()
    engine.calculate_result()
    stats: dict = engine.calculate_statistics()
    logger.info(f"{name} 未成交（按实盘规则撤单）：{engine.rejects}")

    st_hits, buy_count, hits = count_st_buys(engine, periods)

    if report_dir:
        from backtest_report import build_report
        paths = build_report(engine, lab, report_dir, title=name, params=report_params or {})
        logger.info(f"详细报告：{paths['excel']}  {paths['html']}")

    daily: pl.DataFrame = engine.daily_df.select(["date", "balance"])
    dd_start, dd_end, _ = drawdown_period(daily, "balance")

    return {
        "name": name,
        "stats": stats,
        "cagr": compound_annual(daily, "balance", capital),
        "dd_period": [dd_start, dd_end],
        "daily": [[str(d)[:10], float(b)] for d, b in daily.iter_rows()],
        "st_buys": st_hits,
        "buys": buy_count,
        "st_examples": hits[:10],
        "yearly": yearly_returns(daily, "balance"),
        "min_balance": float(daily["balance"].min()),
        "stop_loss_count": engine.strategy.risk.stop_loss_count,
        "halt_count": engine.strategy.risk.halt_count,
        "rejects": dict(engine.rejects),
    }


def load_benchmark(lab: AlphaLab, symbol: str, start: str, end: str) -> dict:
    """基准的区间与逐年收益"""
    path: Path = lab.daily_path / f"{symbol}.parquet"
    df: pl.DataFrame = (
        pl.read_parquet(path)
        .with_columns(pl.col("datetime").dt.date().alias("date"))
        .filter((pl.col("date") >= datetime.strptime(start, "%Y-%m-%d").date())
                & (pl.col("date") <= datetime.strptime(end, "%Y-%m-%d").date()))
        .sort("date")
    )

    close: pl.Series = df["close"]
    peak: pl.Series = close.cum_max()

    return {
        "name": symbol,
        "total_return": (close[-1] / close[0] - 1) * 100,
        "max_ddpercent": float(((close / peak - 1) * 100).min()),
        "yearly": yearly_returns(df.rename({"close": "value"}), "value"),
    }


def report(results: list[dict], bench: dict) -> None:
    """打印对比表"""
    rows: list[tuple[str, str]] = [
        ("total_return", "总收益 %"),
        ("annual_return", "年化 %"),
        ("max_ddpercent", "最大回撤 %"),
        ("sharpe_ratio", "夏普"),
        ("return_drawdown_ratio", "收益回撤比"),
        ("total_trade_count", "成交笔数"),
        ("daily_turnover", "日均成交额"),
        ("total_commission", "总手续费"),
        ("end_balance", "期末资金"),
    ]

    width: int = 16
    header: str = f"{'指标':14s}" + "".join(f"{r['name']:>{width}s}" for r in results) + f"{bench['name']:>{width}s}"
    print("\n" + header)
    print("-" * len(header.encode("gbk", errors="replace")))

    for key, label in rows:
        line: str = f"{label:14s}"
        for r in results:
            v = r["stats"].get(key, 0)
            line += f"{v:>{width},.2f}"
        if key in ("total_return", "max_ddpercent"):
            line += f"{bench[key]:>{width},.2f}"
        print(line)

    line = f"{'复利年化 %':14s}" + "".join(f"{r['cagr'] * 100:>{width},.2f}" for r in results)
    print(line)
    line = f"{'最大回撤区间':12s}" + "".join(
        f"{r['dd_period'][0][2:] + '~' + r['dd_period'][1][2:]:>{width + 2}s}" for r in results
    )
    print(line)
    line = f"{'最低资金':14s}" + "".join(f"{r['min_balance']:>{width},.0f}" for r in results)
    print(line)
    line = f"{'止损/清仓次数':12s}" + "".join(
        f"{r['stop_loss_count']:>{width - 6}d} / {r['halt_count']:<3d}" for r in results
    )
    print(line)
    line = f"{'买入ST笔数':12s}" + "".join(
        f"{r['st_buys']:>{width - 8}d} / {r['buys']:<5d}" for r in results
    )
    print(line)

    years: list[int] = sorted(set().union(*[r["yearly"].keys() for r in results]))
    print(f"\n{'年份':6s}" + "".join(f"{r['name']:>{width}s}" for r in results)
          + f"{bench['name']:>{width}s}" + "".join(f"{'超额:' + r['name']:>{width + 4}s}" for r in results))
    for y in years:
        b: float = bench["yearly"].get(y, 0)
        line = f"{y:<6d}" + "".join(f"{r['yearly'].get(y, 0) * 100:>{width}.2f}" for r in results)
        line += f"{b * 100:>{width}.2f}"
        line += "".join(f"{(r['yearly'].get(y, 0) - b) * 100:>{width + 4}.2f}" for r in results)
        print(line)


def main() -> int:
    """主函数"""
    args: argparse.Namespace = parse_args()

    lab: AlphaLab = AlphaLab(args.lab)
    periods: pl.DataFrame = require_st_periods(args.lab)

    start, end = common_range(lab, args.signals)
    start = args.start or start
    end = args.end or end
    logger.info(f"回测区间 {start} ~ {end}，资金 {args.capital:,.0f}")

    if args.universe == "SIGNAL":
        vt_symbols: list[str] = sorted({
            s for name in args.signals for s in lab.load_signal(name)["vt_symbol"].unique()
        })
    else:
        vt_symbols = lab.load_component_symbols(args.universe, start, end)
    exclude = parse_boards(args.exclude_boards)
    if exclude:
        vt_symbols = filter_boards(vt_symbols, exclude)
    logger.info(f"股票池 {len(vt_symbols)} 只")

    strategy_class: type = AShareMultiFactorStrategy
    if args.strategy == "daily_topk":
        from daily_topk_strategy import DailyTopKStrategy
        strategy_class = DailyTopKStrategy

    setting: dict = load_gui_params() if args.gui_params else {}
    setting.update(parse_overrides(args.set, strategy_class))
    used: dict = {k: setting.get(k, getattr(strategy_class, k))
                  for k in dict.fromkeys(GUI_PARAM_KEYS + list(setting))}
    logger.info(f"策略参数（{'回测界面' if args.gui_params else '策略类默认值'}）：{used}")

    results: list[dict] = []
    for name in args.signals:
        logger.info(f"回测信号 {name}")
        results.append(run_one(
            lab, name, vt_symbols,
            datetime.strptime(start, "%Y-%m-%d"), datetime.strptime(end, "%Y-%m-%d"),
            args.capital, periods, setting,
            report_dir=args.report_dir,
            report_params={"信号": name, "区间": f"{start} ~ {end}", "初始资金": args.capital,
                           "股票池": args.universe, "排除板块": args.exclude_boards, **used},
            strategy_class=strategy_class,
        ))

    bench: dict = load_benchmark(lab, args.benchmark, start, end)
    report(results, bench)

    if args.output:
        out = {
            "range": [start, end],
            "capital": args.capital,
            "benchmark": bench,
            "results": [{**r, "stats": {k: (str(v) if not isinstance(v, (int, float)) else v)
                                        for k, v in r["stats"].items()}} for r in results],
        }
        Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    failed: list[str] = [r["name"] for r in results if r["name"] in args.require_no_st and r["st_buys"]]
    if failed:
        for r in results:
            if r["name"] in failed:
                print(f"\n*** {r['name']} 买入过 {r['st_buys']} 次 ST，过滤没有生效：{r['st_examples']}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
