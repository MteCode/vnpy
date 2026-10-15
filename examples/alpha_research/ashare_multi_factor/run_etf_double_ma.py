"""
沪深300 ETF 双均线择时回测

1. 从 miniQMT 取 510300 日线（等比后复权，分红计入收益）写入 vnpy 数据库，
   CTA 回测引擎和界面上的「CTA 回测」都从这里读
2. 用 vnpy 的 CTA 回测引擎跑 EtfDoubleMaStrategy
3. 与买入持有对比，并做快慢线参数网格：只有一组参数好看、
   邻近参数都不行，说明是凑出来的

用法：
    python run_etf_double_ma.py                       # 20/60，含参数网格
    python run_etf_double_ma.py --fast 10 --slow 30   # 换参数
    python run_etf_double_ma.py --no-grid
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.database import get_database
from vnpy.trader.object import BarData

sys.path.insert(0, str(Path(__file__).parent))

from etf_double_ma import EtfDoubleMaStrategy                         # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ETF 双均线择时回测")
    parser.add_argument("--code", default="510300.SH", help="QMT 代码")
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default="2026-10-14")
    parser.add_argument("--fast", type=int, default=20)
    parser.add_argument("--slow", type=int, default=60)
    parser.add_argument("--capital", type=float, default=200_000)
    parser.add_argument("--no-grid", action="store_true", help="不跑参数网格")
    parser.add_argument("--skip-load", action="store_true", help="不重新写入数据库")
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def load_to_database(code: str, start: str, end: str) -> tuple[str, Exchange]:
    """
    QMT 日线写入 vnpy 数据库

    用等比后复权：ETF 每年分红，不复权会把除息当成下跌，均线和收益都失真；
    等差复权会把收益率压扁（见 download_data_qmt.py）。等比复权下按资金
    比例算仓位，收益率与真实持有一致；股数是复权口径的，不是真实成交股数。
    """
    from xtquant import xtdata                                     # type: ignore
    xtdata.enable_hello = False

    s, e = start.replace("-", ""), end.replace("-", "")
    xtdata.download_history_data(code, period="1d", start_time=s, end_time=e)

    fields: list[str] = ["time", "open", "high", "low", "close", "volume", "amount"]
    data = xtdata.get_market_data_ex(fields, [code], period="1d", start_time=s, end_time=e,
                                     dividend_type="back_ratio")[code]

    symbol, ex = code.split(".")
    exchange: Exchange = Exchange.SSE if ex == "SH" else Exchange.SZSE

    bars: list[BarData] = []
    for idx, r in data.iterrows():
        bars.append(BarData(
            symbol=symbol, exchange=exchange,
            datetime=datetime.strptime(str(idx)[:8], "%Y%m%d"), interval=Interval.DAILY,
            open_price=float(r.open), high_price=float(r.high), low_price=float(r.low),
            close_price=float(r.close), volume=float(r.volume), turnover=float(r.amount),
            gateway_name="QMT",
        ))

    db = get_database()
    db.delete_bar_data(symbol, exchange, Interval.DAILY)     # 复权价随分红整体变化，整段重写
    db.save_bar_data(bars)
    log(f"{code} 日线 {len(bars)} 根写入 vnpy 数据库：{bars[0].datetime:%Y-%m-%d} ~ {bars[-1].datetime:%Y-%m-%d}")

    return symbol, exchange


def run(vt_symbol: str, args: argparse.Namespace, fast: int, slow: int, quiet: bool = False) -> tuple[dict, object]:
    """跑一次回测，返回统计指标与逐日结果"""
    from vnpy_ctastrategy.backtesting import BacktestingEngine

    engine = BacktestingEngine()
    engine.output = (lambda msg: None) if quiet else engine.output
    engine.set_parameters(
        vt_symbol=vt_symbol,
        interval=Interval.DAILY,
        start=datetime.strptime(args.start, "%Y-%m-%d"),
        end=datetime.strptime(args.end, "%Y-%m-%d"),
        rate=0.00025,           # 佣金万2.5，ETF 免印花税
        slippage=0.001,         # 1 跳
        size=1,
        pricetick=0.001,
        capital=int(args.capital),
        annual_days=242,
    )
    engine.add_strategy(EtfDoubleMaStrategy, {
        "fast_window": fast, "slow_window": slow, "capital": args.capital,
    })
    engine.load_data()
    engine.run_backtesting()
    engine.calculate_result()
    stats: dict = engine.calculate_statistics(output=not quiet)

    # balance 列是 calculate_statistics 里才加到 daily_df 上的
    return stats, engine.daily_df


def buy_and_hold(vt_symbol: str, args: argparse.Namespace) -> dict:
    """买入持有：首日开盘买入，持有到最后一天"""
    symbol, ex = vt_symbol.split(".")
    bars = get_database().load_bar_data(
        symbol, Exchange(ex), Interval.DAILY,
        datetime.strptime(args.start, "%Y-%m-%d"), datetime.strptime(args.end, "%Y-%m-%d"),
    )
    close: np.ndarray = np.array([b.close_price for b in bars])
    peak: np.ndarray = np.maximum.accumulate(close)
    years: float = len(close) / 242
    total: float = close[-1] / bars[0].open_price - 1
    daily: np.ndarray = np.diff(close) / close[:-1]

    return {
        "total_return": total * 100,
        "annual_return": ((1 + total) ** (1 / years) - 1) * 100,
        "max_ddpercent": float(((close / peak - 1) * 100).min()),
        "sharpe_ratio": float(daily.mean() / daily.std() * np.sqrt(242)),
    }


def main() -> None:
    args: argparse.Namespace = parse_args()

    if args.skip_load:
        symbol, ex = args.code.split(".")
        exchange = Exchange.SSE if ex == "SH" else Exchange.SZSE
    else:
        symbol, exchange = load_to_database(args.code, args.start, args.end)

    vt_symbol: str = f"{symbol}.{exchange.value}"

    log(f"回测 {vt_symbol} 双均线 {args.fast}/{args.slow}，{args.start} ~ {args.end}，资金 {args.capital:,.0f}")
    stats, df = run(vt_symbol, args, args.fast, args.slow)
    bh: dict = buy_and_hold(vt_symbol, args)

    print()
    print(f"{'':10s}{'双均线 ' + str(args.fast) + '/' + str(args.slow):>16s}{'买入持有':>14s}")
    for key, label in [("total_return", "总收益%"), ("annual_return", "年化%"),
                       ("max_ddpercent", "最大回撤%"), ("sharpe_ratio", "夏普")]:
        print(f"{label:10s}{stats[key]:>16.2f}{bh[key]:>14.2f}")
    print(f"{'成交笔数':10s}{stats['total_trade_count']:>16.0f}")
    days_in = int((df['end_pos'] > 0).sum()) if 'end_pos' in df else 0
    print(f"{'持仓天数占比':8s}{days_in / len(df) * 100:>15.1f}%")

    # 逐年
    df = df.copy()
    df["year"] = [d.year for d in df.index]
    yearly = df.groupby("year")["net_pnl"].sum()
    bal = df.groupby("year")["balance"].last()
    start_bal = bal.shift(1).fillna(args.capital)
    print("\n逐年收益%：")
    for y in yearly.index:
        print(f"  {y}  {yearly[y] / start_bal[y] * 100:>8.2f}")

    if args.no_grid:
        return

    fasts: list[int] = [5, 10, 20, 30]
    slows: list[int] = [30, 60, 90, 120]
    log("参数网格（年化% / 最大回撤%），对照买入持有年化 "
        f"{bh['annual_return']:.2f}%、回撤 {bh['max_ddpercent']:.2f}%")
    corner: str = "快/慢"
    print(f"{corner:>6s}" + "".join(f"{s:>16d}" for s in slows))
    for f in fasts:
        row: str = f"{f:>6d}"
        for s in slows:
            if f >= s:
                row += f"{'-':>16s}"
                continue
            st, _ = run(vt_symbol, args, f, s, quiet=True)
            row += f"{st['annual_return']:>8.2f}/{st['max_ddpercent']:<7.1f}"
        print(row)


if __name__ == "__main__":
    main()
