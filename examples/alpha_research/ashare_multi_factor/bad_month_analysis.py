"""
大亏月份归因：单月亏损 ≥ 阈值的月份，当时市场、持仓、风控各发生了什么

用法：
    python bad_month_analysis.py --set stop_loss=-0.08 --set take_profit=0.25 --set reentry_days=10 \
        --set max_drawdown=-1 --set reduce_drawdown=-1
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from vnpy.trader.constant import Interval

from vnpy.alpha import AlphaLab

sys.path.insert(0, str(Path(__file__).parent))

import backtest_report as br                                          # noqa: E402
from ashare_strategy import AShareMultiFactorStrategy                 # noqa: E402
from compare_signals import parse_overrides                           # noqa: E402
from download_common import filter_boards, parse_boards               # noqa: E402
from st_filter import filter_st_next_day, require_st_periods          # noqa: E402
from ashare_backtesting import AShareBacktestingEngine              # noqa: E402

INDEXES: dict[str, str] = {"000300.SH": "沪深300", "000905.SH": "中证500", "000852.SH": "中证1000",
                           "932000.CSI": "中证2000"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="大亏月份归因")
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    p.add_argument("--clean", default=r"D:\WorkSpace\alpha_lab\clean")
    p.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    p.add_argument("--signal", default="walkforward")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2026-10-19")
    p.add_argument("--threshold", type=float, default=-0.10)
    p.add_argument("--set", action="append", default=[])
    return p.parse_args()


def run_backtest(args: argparse.Namespace, lab: AlphaLab) -> AShareBacktestingEngine:
    periods = require_st_periods(args.lab)
    signal = filter_st_next_day(lab.load_signal(args.signal), periods)
    syms = filter_boards(lab.load_component_symbols("ASHARE", args.start, args.end), parse_boards("star,bse"))
    e = AShareBacktestingEngine(lab, st_periods=periods)
    e.set_parameters(vt_symbols=syms, interval=Interval.DAILY, start=datetime.strptime(args.start, "%Y-%m-%d"),
                     end=datetime.strptime(args.end, "%Y-%m-%d"), capital=200_000, annual_days=242)
    e.add_strategy(AShareMultiFactorStrategy, parse_overrides(args.set), signal)
    e.load_data()
    e.run_backtesting()
    e.calculate_result()
    e.calculate_statistics()
    return e


def market_panel(clean: Path, start: str, end: str) -> pl.DataFrame:
    """研究股票池（非 ST、剔除科创/北交）的逐日行情与市值、换手分位"""
    frames = [pl.read_parquet(clean / "daily" / f"{y}.parquet",
                              columns=["date", "vt_symbol", "close_hfq", "circ_mv", "turnover_rate", "is_st", "board"])
              for y in range(int(start[:4]) - 1, int(end[:4]) + 1)]
    df = pl.concat(frames).filter(~pl.col("is_st") & ~pl.col("board").is_in(["star", "bse"]))
    return df.with_columns(
        (pl.col("circ_mv").rank() / pl.col("circ_mv").count()).over("date").alias("size_pct"),
        (pl.col("turnover_rate").rank() / pl.col("turnover_rate").count()).over("date").alias("turn_pct"),
    )


def index_monthly(tushare: Path) -> pl.DataFrame:
    d = pl.read_parquet(tushare / "index_daily" / "index_daily.parquet").filter(pl.col("ts_code").is_in(list(INDEXES)))
    d = d.with_columns(pl.col("trade_date").str.slice(0, 6).alias("ym")).sort("trade_date")
    m = d.group_by(["ts_code", "ym"], maintain_order=True).agg(pl.col("close").last())
    m = m.with_columns((pl.col("close") / pl.col("close").shift(1).over("ts_code") - 1).alias("ret"))
    m = m.with_columns(pl.col("ts_code").replace_strict(INDEXES).alias("idx"),
                       (pl.col("ym").str.slice(0, 4) + "-" + pl.col("ym").str.slice(4, 2)).alias("period"))
    return m.pivot(on="idx", index="period", values="ret")


def main() -> None:
    args = parse_args()
    lab = AlphaLab(args.lab)
    e = run_backtest(args, lab)

    daily = br.attach_benchmark(br.daily_frame(e, 200_000), lab, "000300.SSE")
    monthly = br.period_returns(daily, 200_000, "%Y-%m").select(["period", "return"])
    names = br.load_names(Path(args.tushare))
    trades = br.trades_frame(e, names)
    trips = br.round_trips(trades, daily["date"].to_list()).with_columns(
        pl.col("sell_date").dt.strftime("%Y-%m").alias("period"))

    # 市场：个股月收益中位数、下跌占比
    mkt = market_panel(Path(args.clean), args.start, args.end)
    mret = (mkt.sort("date").with_columns(pl.col("date").dt.strftime("%Y-%m").alias("period"))
            .group_by(["vt_symbol", "period"], maintain_order=True).agg(pl.col("close_hfq").last())
            .with_columns((pl.col("close_hfq") / pl.col("close_hfq").shift(1).over("vt_symbol") - 1).alias("r"))
            .group_by("period").agg(pl.col("r").median().alias("个股中位数"), (pl.col("r") < 0).mean().alias("下跌占比")))

    # 持仓特征：每日持仓的市值分位、换手分位（按月平均）
    rows = [{"date": d, "vt_symbol": s} for d, dr in e.daily_results.items() for s, p in dr.end_poses.items() if p]
    hold = pl.DataFrame(rows).join(mkt.select(["date", "vt_symbol", "size_pct", "turn_pct"]), on=["date", "vt_symbol"],
                                   how="left")
    hstat = hold.group_by(pl.col("date").dt.strftime("%Y-%m").alias("period")).agg(
        pl.col("size_pct").mean().alias("持仓市值分位"), pl.col("turn_pct").mean().alias("持仓换手分位"))

    # 风控与交易
    tstat = trips.group_by("period").agg(
        (pl.col("reason") == "止损").sum().alias("止损次数"), (pl.col("reason") == "止盈").sum().alias("止盈次数"),
        pl.col("net_pnl").filter(pl.col("reason") == "止损").sum().alias("止损亏损"),
        pl.col("net_pnl").filter(pl.col("reason") != "止损").sum().alias("其他卖出盈亏"),
        pl.len().alias("卖出笔数"))
    worst_day = daily.group_by(pl.col("date").dt.strftime("%Y-%m").alias("period")).agg(
        pl.col("ret").min().alias("最差单日"), pl.col("exposure").mean().alias("平均仓位"))

    full = (monthly.join(index_monthly(Path(args.tushare)), on="period", how="left").join(mret, on="period", how="left")
            .join(hstat, on="period", how="left").join(tstat, on="period", how="left").join(worst_day, on="period", how="left"))

    bad = full.filter(pl.col("return") <= args.threshold).sort("return")
    cfg = pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=260, float_precision=3, tbl_hide_dataframe_shape=True)
    with cfg:
        print(f"\n单月亏损 ≤ {args.threshold:.0%} 的月份（共 {bad.height} 个，全部 {full.height} 个月）：")
        print(bad)
        print("\n对比：大亏月 / 其余月份的平均值")
        cols = ["return", "沪深300", "中证500", "中证1000", "中证2000", "个股中位数", "下跌占比", "持仓市值分位",
                "持仓换手分位", "止损次数", "止盈次数", "最差单日", "平均仓位"]
        good = full.filter(pl.col("return") > args.threshold)
        print(pl.DataFrame({"指标": cols, "大亏月": [bad[c].mean() for c in cols],
                            "其余月": [good[c].mean() for c in cols]}))

        # 策略月收益对各指数的回归 beta 与相关
        print("\n策略月收益与各指数：相关系数 / beta")
        for idx in INDEXES.values():
            x = full.select(["return", idx]).drop_nulls()
            r, b = x["return"].to_numpy(), x[idx].to_numpy()
            print(f"  {idx}: 相关 {np.corrcoef(r, b)[0, 1]:.2f}  beta {np.cov(r, b)[0, 1] / np.var(b, ddof=1):.2f}")

        # 大亏月里亏得最多的个股
        print("\n大亏月中亏损最大的 15 笔：")
        print(trips.filter(pl.col("period").is_in(bad["period"].to_list())).sort("net_pnl").head(15).select(
            ["period", "vt_symbol", "name", "buy_date", "sell_date", "hold_days", "return", "net_pnl", "reason"]))

    full.write_parquet(Path(args.lab) / "reports" / "monthly_attribution.parquet")


if __name__ == "__main__":
    main()
