"""
挖掘出的单因子逐个做选股回测：验证期选参数，测试期只跑一次

约束：20 万资金；股票池剔除 ST（按时点）、科创板、北交所。持仓数与调仓周期
不预先定死，在网格里选——但只能在验证期（2021-2022）里选。在测试期上挑最好
的参数，等于把测试期也拿来调参，测出来的收益是虚高的。

每个因子：
    1. 验证期跑完整网格（持仓数 × 调仓周期），按夏普选出一组参数
    2. 用这组参数在测试期（2023 起）跑一次，这才是能拿来判断的数
    3. 另附测试期上"持仓10只、5天调仓"的固定参数结果，作参照

持仓不设 20 只：20 万分 20 只每笔不到 1 万，低于策略的最小下单额，买不进去。

用法：
    python mined_backtest.py
    python mined_backtest.py --signals mined_01 mined_03 --topk 5 10 --rebalance 5
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from vnpy.trader.constant import Interval

from vnpy.alpha import AlphaLab, logger
from vnpy.alpha.strategy import BacktestingEngine

sys.path.insert(0, str(Path(__file__).parent))

from ashare_strategy import AShareMultiFactorStrategy             # noqa: E402
from compare_signals import count_st_buys, yearly_returns         # noqa: E402
from download_common import filter_boards, parse_boards           # noqa: E402
from st_filter import filter_st_next_day, require_st_periods      # noqa: E402
from ashare_backtesting import AShareBacktestingEngine            # noqa: E402

PERIODS: dict[str, tuple[str, str]] = {
    "valid": ("2021-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2026-11-05"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="挖掘因子的单因子选股回测")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--signals", nargs="*", default=[], help="默认取 mined_factors.json 里入选的全部")
    parser.add_argument("--capital", type=float, default=200_000)
    parser.add_argument("--topk", type=int, nargs="+", default=[5, 10, 15])
    parser.add_argument("--rebalance", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--exclude-boards", default="star,bse")
    return parser.parse_args()


def make_setting(top_k: int, rebalance: int) -> dict:
    """
    一组网格参数对应的策略设置

    单票权重上限放到能满仓（5只时默认的15%只能用到75%的钱）；每次最多换掉
    五分之一；最短持有期与调仓周期一致。
    """
    return {
        "top_k": top_k,
        "rebalance_days": rebalance,
        "min_days": rebalance,
        "n_drop": max(1, top_k // 5),
        "max_weight": max(0.15, round(1.2 / top_k, 3)),
    }


class Market:
    """一个区间的行情只读一次，各组参数共用"""

    def __init__(self, lab: AlphaLab, vt_symbols: list[str], start: str, end: str, capital: float) -> None:
        self.lab, self.vt_symbols, self.capital = lab, vt_symbols, capital
        self.start, self.end = datetime.strptime(start, "%Y-%m-%d"), datetime.strptime(end, "%Y-%m-%d")

        engine: BacktestingEngine = self.new_engine()
        engine.load_data()
        self.history_data, self.dts = engine.history_data, engine.dts

    def new_engine(self) -> BacktestingEngine:
        engine = BacktestingEngine(self.lab)
        engine.set_parameters(vt_symbols=self.vt_symbols, interval=Interval.DAILY, start=self.start,
                              end=self.end, capital=self.capital, annual_days=242)
        return engine

    def run(self, signal: pl.DataFrame, setting: dict, periods: pl.DataFrame) -> dict:
        engine = AShareBacktestingEngine(self.lab, st_periods=periods)
        engine.set_parameters(vt_symbols=self.vt_symbols, interval=Interval.DAILY, start=self.start,
                              end=self.end, capital=self.capital, annual_days=242)
        engine.add_strategy(AShareMultiFactorStrategy, setting, signal)
        engine.history_data, engine.dts = self.history_data, self.dts      # 只读，共用

        engine.run_backtesting()
        engine.calculate_result()
        stats: dict = engine.calculate_statistics()
        st_hits, buys, examples = count_st_buys(engine, periods)

        return {
            "setting": setting,
            "total": stats.get("total_return", 0.0),
            "annual": stats.get("annual_return", 0.0),
            "max_dd": stats.get("max_ddpercent", 0.0),
            "sharpe": stats.get("sharpe_ratio", 0.0),
            "trades": stats.get("total_trade_count", 0),
            "fee": stats.get("total_commission", 0.0),
            "st_buys": st_hits,
            "st_examples": examples[:5],
            "buys": buys,
            "yearly": yearly_returns(engine.daily_df.select(["date", "balance"]), "balance")
            if stats.get("total_trade_count") else {},
        }


def benchmark(lab: AlphaLab, start: str, end: str) -> float:
    df: pl.DataFrame = pl.read_parquet(lab.daily_path / "000300.SSE.parquet").filter(
        (pl.col("datetime") >= datetime.strptime(start, "%Y-%m-%d"))
        & (pl.col("datetime") <= datetime.strptime(end, "%Y-%m-%d"))).sort("datetime")
    return float(df["close"][-1] / df["close"][0] - 1) * 100


def main() -> int:
    args: argparse.Namespace = parse_args()
    lab: AlphaLab = AlphaLab(args.lab)
    periods: pl.DataFrame = require_st_periods(args.lab)
    mining_file: Path = Path(args.lab) / "mining" / "mined_factors.json"
    mining: dict = json.loads(mining_file.read_text(encoding="utf-8")) if mining_file.exists() else {"selected": []}
    formulas: dict[str, dict] = {r["name"]: r for r in mining["selected"]}

    names: list[str] = args.signals or list(formulas)
    if not names:
        logger.info("mined_factors.json 里没有入选的因子")
        return 1

    signals: dict[str, pl.DataFrame] = {}
    for name in names:
        sig: pl.DataFrame | None = lab.load_signal(name)
        # 验证期首日是元旦，第一个交易日在其后几天
        first_ok: str = (datetime.strptime(PERIODS["valid"][0], "%Y-%m-%d") + timedelta(days=10)).strftime("%Y-%m-%d")
        if sig is None or str(sig["datetime"].min())[:10] > first_ok:
            raise SystemExit(f"信号 {name} 不存在或不覆盖验证期，先运行 python factor_mining.py --resave")
        # 成交在下一个交易日：那天戴帽的也要剔除，否则会买进 ST
        signals[name] = filter_st_next_day(sig, periods)

    vt_symbols: list[str] = sorted({s for sig in signals.values() for s in sig["vt_symbol"].unique()})
    vt_symbols = filter_boards(vt_symbols, parse_boards(args.exclude_boards))
    logger.info(f"股票池 {len(vt_symbols)} 只（已剔除科创板、北交所；ST 期间信号本身为空）")

    grid: list[dict] = [make_setting(k, r) for k in args.topk for r in args.rebalance]
    default: dict = make_setting(10, 5)

    valid = Market(lab, vt_symbols, *PERIODS["valid"], args.capital)
    results: dict[str, dict] = {}
    for name in names:
        runs: list[dict] = []
        for setting in grid:
            logger.info(f"验证期 {name} {setting}")
            runs.append(valid.run(signals[name], setting, periods))
        results[name] = {"valid_grid": runs}
    del valid

    test = Market(lab, vt_symbols, *PERIODS["test"], args.capital)
    for name in names:
        traded: list[dict] = [r for r in results[name]["valid_grid"] if r["trades"]]
        best: dict = max(traded, key=lambda r: r["sharpe"]) if traded else results[name]["valid_grid"][0]
        results[name]["valid_best"] = best
        logger.info(f"测试期 {name} 用验证期选出的 {best['setting']}")
        results[name]["test"] = test.run(signals[name], best["setting"], periods)
        results[name]["test_default"] = (results[name]["test"] if best["setting"] == default
                                         else test.run(signals[name], default, periods))

    bench_valid: float = benchmark(lab, *PERIODS["valid"])
    bench_test: float = benchmark(lab, *PERIODS["test"])

    out: Path = Path(args.lab) / "mining" / "mined_backtest.json"
    out.write_text(json.dumps({"capital": args.capital, "periods": PERIODS, "bench_valid": bench_valid,
                               "bench_test": bench_test, "results": results},
                              indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"\n资金 {args.capital:,.0f}；验证期 {PERIODS['valid']} 沪深300 {bench_valid:.1f}%；"
          f"测试期 {PERIODS['test']} 沪深300 {bench_test:.1f}%")
    print(f"{'因子':10s}{'验证期选出':>12s}{'验证夏普':>9s}{'验证年化%':>10s}"
          f"{'测试年化%':>10s}{'测试回撤%':>10s}{'测试夏普':>9s}{'测试总收益%':>12s}"
          f"{'固定10/5年化%':>14s}{'固定夏普':>9s}  公式")
    for name in names:
        r: dict = results[name]
        b, t, d = r["valid_best"], r["test"], r["test_default"]
        pick: str = f"{b['setting']['top_k']}只/{b['setting']['rebalance_days']}天"
        print(f"{name:10s}{pick:>12s}{b['sharpe']:>9.2f}{b['annual']:>10.1f}"
              f"{t['annual']:>10.1f}{t['max_dd']:>10.1f}{t['sharpe']:>9.2f}{t['total']:>12.1f}"
              f"{d['annual']:>14.1f}{d['sharpe']:>9.2f}  {formulas.get(name, {}).get('formula', '')}")

    print("\n测试期逐年收益%（验证期选出的参数）：")
    years: list[int] = sorted({y for n in names for y in results[n]["test"]["yearly"]})
    print(f"{'因子':10s}" + "".join(f"{y:>8d}" for y in years))
    for name in names:
        yr: dict = results[name]["test"]["yearly"]
        print(f"{name:10s}" + "".join(f"{yr.get(y, 0) * 100:>8.1f}" for y in years))

    bad: list[tuple] = [(n, k, r[k]["st_buys"]) for n, r in results.items()
                        for k in ("test", "test_default") if r[k]["st_buys"]]
    bad += [(n, "valid", g["st_buys"]) for n, r in results.items() for g in r["valid_grid"] if g["st_buys"]]
    if bad:
        print(f"\n*** 买入过 ST，过滤没有生效，结果不能用：{bad}")
        return 1
    print(f"\n全部回测买入 ST 0 笔。明细：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
