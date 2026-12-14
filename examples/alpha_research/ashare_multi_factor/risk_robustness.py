"""
组合风控的稳健性检验：多个起点 × 有/无组合风控

一次回测的收益里混着"起点运气"：组合层"回撤 15% 清仓、冷静 10 天"会让结果
强烈依赖净值峰值的位置。2024 年初同一策略因起点不同，清仓早晚相差 9 个交易日，
全年收益一个 +41%、一个 +8%。只看一个起点的数字会被运气误导。

这里从每个季度初各起步一次，统一跑到终点，比较：
    A 现状：个股止损 -15% + 组合回撤 10% 减半仓、15% 清仓冷静 10 天
    B 只留个股止损：组合风控阈值设为 -100%，永不触发

参数与实盘一致：20 万、持仓 10 只、5 天调仓；剔除 ST（含成交日戴帽）、科创板、北交所。

用法：
    python risk_robustness.py
    python risk_robustness.py --signal walkforward --first 2019-01-01 --last 2024-10-01
"""

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from vnpy.trader.constant import Interval

from vnpy.alpha import AlphaLab
from vnpy.alpha.strategy import BacktestingEngine

sys.path.insert(0, str(Path(__file__).parent))

from ashare_strategy import AShareMultiFactorStrategy             # noqa: E402
from compare_signals import count_st_buys                         # noqa: E402
from download_common import filter_boards, parse_boards           # noqa: E402
from st_filter import filter_st_next_day, require_st_periods      # noqa: E402
from ashare_backtesting import AShareBacktestingEngine            # noqa: E402

NO_PORTFOLIO: dict = {"max_drawdown": -1.0, "reduce_drawdown": -1.0}

VARIANT_SETS: dict[str, dict[str, dict]] = {
    # 组合层风控：有 / 无 / 实盘阈值
    "portfolio": {
        "A 组合风控+个股止损": {},
        "B 只留个股止损": NO_PORTFOLIO,
        "C 实盘阈值": {"max_drawdown": -0.12, "reduce_drawdown": -0.08},   # 实盘 ashare20w 当前的设置
    },
    # 只看个股：止损幅度、固定止盈、移动止盈（组合层风控全部关闭）
    "exits": {
        "E0 止损15": {**NO_PORTFOLIO, "stop_loss": -0.15},
        "E1 止损10": {**NO_PORTFOLIO, "stop_loss": -0.10},
        "E2 止损20": {**NO_PORTFOLIO, "stop_loss": -0.20},
        "E3 止盈20": {**NO_PORTFOLIO, "take_profit": 0.20},
        "E4 止盈30": {**NO_PORTFOLIO, "take_profit": 0.30},
        "E5 止盈50": {**NO_PORTFOLIO, "take_profit": 0.50},
        "E6 移动15/8": {**NO_PORTFOLIO, "trail_start": 0.15, "trail_drop": 0.08},
        "E7 移动20/10": {**NO_PORTFOLIO, "trail_start": 0.20, "trail_drop": 0.10},
        "E8 移动30/15": {**NO_PORTFOLIO, "trail_start": 0.30, "trail_drop": 0.15},
    },
    # 确认：2019-2022 选出的止盈 30%，在 2023 起的样本外，分别加在"只留个股风控"与"默认组合风控"上
    # 事先约定只看"加止盈是否比不加好"，不在四个里挑最好的
    "confirm": {
        "B0 只留个股止损": {**NO_PORTFOLIO},
        "B1 只留个股止损+止盈30": {**NO_PORTFOLIO, "take_profit": 0.30},
        "A0 组合风控+个股止损": {},
        "A1 组合风控+个股止损+止盈30": {"take_profit": 0.30},
    },
}
# 止损 × 止盈网格（组合风控关闭）：名称 S<止损%>T<止盈%>，"--" 表示不启用
SL_GRID: list[float] = [0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.0]
TP_GRID: list[float] = [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.0]


def sltp_name(sl: float, tp: float) -> str:
    return f"S{round(sl * 100) if sl else '--'}T{round(tp * 100) if tp else '--'}"


VARIANT_SETS["sltp"] = {
    sltp_name(sl, tp): {**NO_PORTFOLIO, "stop_loss": -sl if sl else 0.0, "take_profit": tp}
    for sl in SL_GRID for tp in TP_GRID
}
# 普跌月的应对（在实盘参数 止损8%+止盈25%、无组合风控 之上）：只限制开新仓，止损止盈照常
LIVE: dict = {**NO_PORTFOLIO, "stop_loss": -0.08, "take_profit": 0.25, "reentry_days": 10}
VARIANT_SETS["crash"] = {
    "O0 实盘参数": LIVE,
    "C1 5日止损≥3次停买5日": {**LIVE, "cluster_stops": 3, "cluster_window": 5, "cluster_pause": 5},
    "C2 5日止损≥3次停买10日": {**LIVE, "cluster_stops": 3, "cluster_window": 5, "cluster_pause": 10},
    "C3 5日止损≥4次停买10日": {**LIVE, "cluster_stops": 4, "cluster_window": 5, "cluster_pause": 10},
    "M1 5日宽度<-5%停买": {**LIVE, "breadth_days": 5, "breadth_floor": -0.05},
    "M2 10日宽度<-8%停买": {**LIVE, "breadth_days": 10, "breadth_floor": -0.08},
    "M3 20日宽度<-10%停买": {**LIVE, "breadth_days": 20, "breadth_floor": -0.10},
    "H1 5日宽度<-5%停止损": {**LIVE, "hold_days": 5, "hold_floor": -0.05},
    "H2 5日宽度<-8%停止损": {**LIVE, "hold_days": 5, "hold_floor": -0.08},
    "H3 10日宽度<-8%停止损": {**LIVE, "hold_days": 10, "hold_floor": -0.08},
    "H4 3日宽度<-4%停止损": {**LIVE, "hold_days": 3, "hold_floor": -0.04},
    "R1 止损止盈后次日补仓": {**LIVE, "refill_after_exit": 1},
}
# 止损止盈的判断时点：开盘价判断、当天开盘卖（实盘 09:31，回测默认）vs 收盘价判断、次日开盘卖
VARIANT_SETS["timing"] = {
    "O0 开盘口径": LIVE,
    "K0 收盘口径": {**LIVE, "exit_at_open": 0},
}
# 控回撤（2026-11-09 实盘规则：止损止盈后次日补仓、被止损止盈的那只第二天跳过）
NOW: dict = {**NO_PORTFOLIO, "stop_loss": -0.08, "take_profit": 0.25, "reentry_days": 0, "refill_after_exit": 2, "skip_exited": 1}
VARIANT_SETS["drawdown"] = {
    "O0 实盘规则": NOW,
    "P1 回撤10减半15清仓": {**NOW, "reduce_drawdown": -0.10, "max_drawdown": -0.15},
    "G1 回撤8减半12清仓": {**NOW, "reduce_drawdown": -0.08, "max_drawdown": -0.12},
    "G2 回撤12减半18清仓": {**NOW, "reduce_drawdown": -0.12, "max_drawdown": -0.18},
    "G3 回撤15减半20清仓": {**NOW, "reduce_drawdown": -0.15, "max_drawdown": -0.20},
    "H1 回撤15清仓不减半": {**NOW, "max_drawdown": -0.15},
    "K15 持15只": {**NOW, "top_k": 15},
    "K15P1 持15只+P1": {**NOW, "top_k": 15, "reduce_drawdown": -0.10, "max_drawdown": -0.15},
}
VARIANTS: dict[str, dict] = VARIANT_SETS["portfolio"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="组合风控稳健性：多起点 × 有/无组合风控")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--signal", default="walkforward")
    parser.add_argument("--first", default="2019-01-01", help="第一个起点")
    parser.add_argument("--last", default="2024-10-01", help="最后一个起点")
    parser.add_argument("--end", default="2026-10-14")
    parser.add_argument("--capital", type=float, default=200_000)
    parser.add_argument("--set", default="portfolio", choices=list(VARIANT_SETS), help="方案组")
    parser.add_argument("--variants", nargs="*", default=[], help="只跑这些方案（按编号，如 A B 或 E0 E3）")
    return parser.parse_args()


def quarter_starts(first: str, last: str) -> list[date]:
    d: date = datetime.strptime(first, "%Y-%m-%d").date()
    stop: date = datetime.strptime(last, "%Y-%m-%d").date()
    out: list[date] = []
    while d <= stop:
        out.append(d)
        m: int = d.month + 3
        d = date(d.year + (m - 1) // 12, (m - 1) % 12 + 1, 1)
    return out


def stats(daily: pl.DataFrame, capital: float) -> dict:
    """
    annual 为复利年化；vnpy 报告里的"年化收益"是 总收益率 ÷ 年数（单利，不计复利），
    区间越长、赚得越多越高估，另列为 annual_vnpy 便于与以往数字对照
    """
    bal: np.ndarray = daily["balance"].to_numpy()
    ret: np.ndarray = np.diff(np.concatenate([[capital], bal])) / np.concatenate([[capital], bal[:-1]])
    years: float = len(bal) / 242
    peak: np.ndarray = np.maximum.accumulate(np.concatenate([[capital], bal]))
    return {
        "annual": (bal[-1] / capital) ** (1 / years) - 1,
        "annual_vnpy": float((bal[-1] / capital - 1) / years),
        "max_dd": float((np.concatenate([[capital], bal]) / peak - 1).min()),
        "sharpe": float(ret.mean() / ret.std() * np.sqrt(242)) if ret.std() > 0 else 0.0,
    }


def rebuy_violations(engine: BacktestingEngine) -> int:
    """止盈卖出的决定之后 reentry_days 根K线内又决定买回的次数（应为 0），核对禁止回补生效"""
    strat = engine.strategy
    n: int = 0
    for bar_exit, sym in strat.exit_log:
        if any(s == sym and bar_exit < b < bar_exit + strat.reentry_days for b, s in strat.buy_log):
            n += 1
    return n


def main() -> int:
    args: argparse.Namespace = parse_args()
    lab = AlphaLab(args.lab)
    periods: pl.DataFrame = require_st_periods(args.lab)
    signal: pl.DataFrame = filter_st_next_day(lab.load_signal(args.signal), periods)

    starts: list[date] = quarter_starts(args.first, args.last)
    end: datetime = datetime.strptime(args.end, "%Y-%m-%d")
    syms: list[str] = filter_boards(lab.load_component_symbols("ASHARE", args.first, args.end), parse_boards("star,bse"))

    # 行情只读一次，各次回测只回放起点之后的日子
    loader = BacktestingEngine(lab)
    loader.set_parameters(vt_symbols=syms, interval=Interval.DAILY,
                          start=datetime.combine(starts[0], datetime.min.time()), end=end,
                          capital=args.capital, annual_days=242)
    loader.load_data()

    variants: dict[str, dict] = {k: v for k, v in VARIANT_SETS[args.set].items()
                                 if not args.variants or k.split()[0] in args.variants}
    rows: list[dict] = []
    for s in starts:
        start_dt: datetime = datetime.combine(s, datetime.min.time())
        for name, setting in variants.items():
            engine = AShareBacktestingEngine(lab, st_periods=periods)
            engine.set_parameters(vt_symbols=syms, interval=Interval.DAILY, start=start_dt, end=end,
                                  capital=args.capital, annual_days=242)
            engine.add_strategy(AShareMultiFactorStrategy, dict(setting), signal)
            engine.history_data = loader.history_data
            engine.dts = {dt for dt in loader.dts if dt >= start_dt}
            engine.run_backtesting()
            engine.calculate_result()
            engine.calculate_statistics()
            st_hits, _, _ = count_st_buys(engine, periods)
            risk = engine.strategy.risk
            r: dict = {"start": str(s), "variant": name, **stats(engine.daily_df.select(["date", "balance"]), args.capital),
                       "halts": risk.halt_count, "stops": risk.stop_loss_count,
                       "take_profits": risk.take_profit_count + risk.trail_count,
                       "rebuy_violations": rebuy_violations(engine), "st_buys": st_hits}
            rows.append(r)
            print(f"{s}  {name:12s}  复利年化 {r['annual']:+7.1%}（vnpy口径 {r['annual_vnpy']:+6.1%}）  最大回撤 {r['max_dd']:+7.1%}  夏普 {r['sharpe']:5.2f}"
                  f"  清仓 {r['halts']}  个股止损 {r['stops']}  止盈 {r['take_profits']}", flush=True)

    df: pl.DataFrame = pl.DataFrame(rows)
    tag: str = f"{args.set}_{args.end}_" + "".join(k.split()[0] for k in variants)
    out: Path = Path(args.lab) / "mining" / f"risk_robustness_{args.signal}_{tag}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    print(f"\n{args.signal}：{len(starts)} 个起点（{starts[0]} ~ {starts[-1]}，每季度一个），都跑到 {args.end}")
    summary = df.group_by("variant").agg(
        pl.col("annual").median().alias("复利年化中位数"), pl.col("annual_vnpy").median().alias("vnpy口径中位数"), pl.col("annual").quantile(0.1).alias("年化10%分位"),
        pl.col("annual").quantile(0.9).alias("年化90%分位"), pl.col("annual").min().alias("年化最差"),
        pl.col("max_dd").median().alias("回撤中位数"), pl.col("max_dd").min().alias("回撤最差"),
        pl.col("sharpe").median().alias("夏普中位数"), pl.col("halts").sum().alias("清仓次数合计"),
    ).sort("variant")
    with pl.Config(tbl_width_chars=200, tbl_cols=12, float_precision=3, tbl_hide_dataframe_shape=True):
        print(summary)

    # 逐起点与本组第一个方案（基准）比较
    wide = df.pivot(on="variant", index="start", values="annual")
    names: list[str] = list(variants)
    base: str = names[0]
    for other in names[1:]:
        diff = wide[other] - wide[base]
        print(f"逐起点：{other} 比 {base} 复利年化更高的有 {int((diff > 0).sum())}/{wide.height} 个起点，"
              f"差值中位数 {float(diff.median()):+.1%}，最差 {float(diff.min()):+.1%}")
    print(f"止盈卖出后禁止期内又买回的次数合计 {int(df['rebuy_violations'].sum())}（应为 0）")
    bad: int = int(df["st_buys"].sum())
    print(f"全部回测买入 ST {bad} 笔。明细：{out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
