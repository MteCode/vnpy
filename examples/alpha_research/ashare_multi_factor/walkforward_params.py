"""
止损止盈参数逐年滚动选择：去掉"在整段历史上挑参数"的未来函数

在 2019~2026 整段回测上挑出收益最高的止损止盈，再报告这段回测的收益，
等于用未来的结果选参数，收益偏高。这里与因子权重一样逐年滚动：

    预测年份 Y 的参数 = 在 [起始年, Y-1] 上表现最好的那一组
    样本外收益       = 把每年选中那组在当年的收益首尾相接

做法：网格里每组参数完整回测一遍（A 股撮合引擎），记下逐日净值；
每年按截至上一年末的复利年化挑参数。年中不换参数，换参数时的持仓
状态差异忽略不计（各组持仓大部分重合，只是止损止盈的时点不同）。

输出：逐年选中的参数、拼接后的样本外收益与回撤，对照固定参数（实盘的
止损 8% + 止盈 25%）和"事后看最好的那组"（含未来函数的上限）。

用法：
    python walkforward_params.py --end 2026-10-21
    python walkforward_params.py --end 2026-10-21 --cache    # 复用已跑好的各组净值，只重做选择
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

from vnpy.trader.constant import Interval
from vnpy.alpha import AlphaLab, logger
from vnpy.alpha.strategy import BacktestingEngine

sys.path.insert(0, str(Path(__file__).parent))

from ashare_backtesting import AShareBacktestingEngine                          # noqa: E402
from ashare_strategy import AShareMultiFactorStrategy                           # noqa: E402
from download_common import filter_boards, parse_boards                         # noqa: E402
from risk_robustness import NO_PORTFOLIO, SL_GRID, TP_GRID, sltp_name, stats    # noqa: E402
from st_filter import filter_st_next_day, require_st_periods                    # noqa: E402

LIVE_NAME: str = "S8T25"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="止损止盈参数逐年滚动选择")
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    p.add_argument("--signal", default="walkforward")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", required=True)
    p.add_argument("--first-oos-year", type=int, default=2020, help="第一个用滚动参数的年份（之前的年份只用来选）")
    p.add_argument("--capital", type=float, default=200_000)
    p.add_argument("--reentry-days", type=int, default=10)
    p.add_argument("--cache", action="store_true", help="复用已保存的各组逐日净值")
    return p.parse_args()


def grid(reentry_days: int) -> dict[str, dict]:
    return {
        sltp_name(sl, tp): {**NO_PORTFOLIO, "stop_loss": -sl if sl else 0.0, "take_profit": tp,
                            "reentry_days": reentry_days}
        for sl in SL_GRID for tp in TP_GRID
    }


def run_grid(args: argparse.Namespace, out: Path) -> pl.DataFrame:
    """每组参数完整回测一遍，返回长表 (variant, date, balance)"""
    lab = AlphaLab(args.lab)
    periods: pl.DataFrame = require_st_periods(args.lab)
    signal: pl.DataFrame = filter_st_next_day(lab.load_signal(args.signal), periods)
    start: datetime = datetime.strptime(args.start, "%Y-%m-%d")
    end: datetime = datetime.strptime(args.end, "%Y-%m-%d")
    syms: list[str] = filter_boards(lab.load_component_symbols("ASHARE", start, end), parse_boards("star,bse"))

    loader = BacktestingEngine(lab)
    loader.set_parameters(vt_symbols=syms, interval=Interval.DAILY, start=start, end=end,
                          capital=args.capital, annual_days=242)
    loader.load_data()

    frames: list[pl.DataFrame] = []
    variants: dict[str, dict] = grid(args.reentry_days)
    for i, (name, setting) in enumerate(variants.items(), 1):
        engine = AShareBacktestingEngine(lab, st_periods=periods)
        engine.set_parameters(vt_symbols=syms, interval=Interval.DAILY, start=start, end=end,
                              capital=args.capital, annual_days=242)
        engine.add_strategy(AShareMultiFactorStrategy, dict(setting), signal)
        engine.history_data, engine.dts = loader.history_data, loader.dts
        engine.run_backtesting()
        engine.calculate_result()
        engine.calculate_statistics()
        daily: pl.DataFrame = engine.daily_df.select(["date", "balance"]).with_columns(pl.lit(name).alias("variant"))
        frames.append(daily)
        s: dict = stats(daily, args.capital)
        print(f"[{i}/{len(variants)}] {name:8s} 复利年化 {s['annual']:+7.1%}  最大回撤 {s['max_dd']:+7.1%}", flush=True)

    df: pl.DataFrame = pl.concat(frames)
    df.write_parquet(out)
    return df


def yearly_returns(df: pl.DataFrame, capital: float) -> pl.DataFrame:
    """各组逐年收益：年末净值 / 上年末净值 - 1（第一年对初始资金）"""
    year_end = (df.sort("date").group_by(["variant", pl.col("date").dt.year().alias("year")])
                .agg(pl.col("balance").last()).sort(["variant", "year"]))
    return year_end.with_columns(
        (pl.col("balance") / pl.col("balance").shift(1).over("variant").fill_null(capital) - 1).alias("ret")
    )


def select_by_year(yearly: pl.DataFrame, first_oos_year: int) -> pl.DataFrame:
    """
    每个样本外年份 Y 选截至 Y-1 复利年化最高的一组

    只用 Y 之前各年的收益，Y 当年及以后的结果完全不参与选择。
    """
    rows: list[dict] = []
    for year in sorted(y for y in yearly["year"].unique() if y >= first_oos_year):
        past = yearly.filter(pl.col("year") < year)
        if past.is_empty():
            continue
        score = (past.group_by("variant")
                 .agg(((1 + pl.col("ret")).product() ** (1 / pl.len()) - 1).alias("score"))
                 .sort(["score", "variant"], descending=[True, False]))
        best: str = score["variant"][0]
        ret: float = yearly.filter((pl.col("year") == year) & (pl.col("variant") == best))["ret"].item()
        rows.append({"year": year, "chosen": best, "past_score": score["score"][0], "ret": ret})
    return pl.DataFrame(rows)


def chained_daily(df: pl.DataFrame, picks: pl.DataFrame, capital: float) -> pl.DataFrame:
    """把每年选中那组当年的逐日收益接起来，得到样本外净值曲线"""
    parts: list[pl.DataFrame] = []
    for year, name in picks.select(["year", "chosen"]).iter_rows():
        v = df.filter(pl.col("variant") == name).sort("date").with_columns(
            (pl.col("balance") / pl.col("balance").shift(1) - 1).alias("r"))
        parts.append(v.filter(pl.col("date").dt.year() == year).select(["date", "r"]))
    chained = pl.concat(parts).sort("date").with_columns(pl.col("r").fill_null(0.0))
    return chained.with_columns((capital * (1 + pl.col("r")).cum_prod()).alias("balance"))


def summarize(name: str, daily: pl.DataFrame, capital: float) -> dict:
    s: dict = stats(daily.select(["date", "balance"]), capital)
    return {"方案": name, "复利年化": s["annual"], "最大回撤": s["max_dd"], "夏普": s["sharpe"],
            "期末净值": float(daily["balance"][-1])}


def rebase(df: pl.DataFrame, name: str, first_year: int, capital: float) -> pl.DataFrame:
    """某组参数从样本外第一年起的净值，按初始资金重新起算"""
    v = df.filter(pl.col("variant") == name).sort("date")
    prev = v.filter(pl.col("date").dt.year() < first_year)
    base: float = float(prev["balance"][-1]) if not prev.is_empty() else capital
    return v.filter(pl.col("date").dt.year() >= first_year).with_columns(pl.col("balance") / base * capital)


def main() -> int:
    args: argparse.Namespace = parse_args()
    out: Path = Path(args.lab) / "mining" / f"walkforward_params_{args.signal}_{args.start}_{args.end}.parquet"

    if args.cache and out.exists():
        df: pl.DataFrame = pl.read_parquet(out)
        logger.info(f"复用 {out}")
    else:
        df = run_grid(args, out)

    yearly: pl.DataFrame = yearly_returns(df, args.capital)
    picks: pl.DataFrame = select_by_year(yearly, args.first_oos_year)
    chained: pl.DataFrame = chained_daily(df, picks, args.capital)

    # 事后看最好的一组：用样本外区间本身的结果来挑，含未来函数，只作上限参照
    oos = yearly.filter(pl.col("year") >= args.first_oos_year).group_by("variant").agg(
        (1 + pl.col("ret")).product().alias("growth")).sort("growth", descending=True)
    hindsight: str = oos["variant"][0]

    rows: list[dict] = [
        summarize("逐年滚动选参（样本外）", chained, args.capital),
        summarize(f"固定 {LIVE_NAME}（实盘参数）", rebase(df, LIVE_NAME, args.first_oos_year, args.capital), args.capital),
        summarize(f"事后最好 {hindsight}（含未来函数）", rebase(df, hindsight, args.first_oos_year, args.capital), args.capital),
    ]

    with pl.Config(tbl_rows=20, tbl_width_chars=200, float_precision=4, tbl_hide_dataframe_shape=True):
        print("\n逐年选中的参数（只看之前各年的复利年化）：")
        print(picks.join(yearly.filter(pl.col("variant") == LIVE_NAME).select(
            ["year", pl.col("ret").alias(f"{LIVE_NAME}当年")]), on="year", how="left"))
        print(f"\n样本外 {args.first_oos_year} ~ {args.end}：")
        print(pl.DataFrame(rows))

    chained.write_parquet(out.with_name(out.stem + "_chained.parquet"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
