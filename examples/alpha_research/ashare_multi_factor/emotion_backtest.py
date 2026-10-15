"""
情绪龙头回测：只按现实里能成交的方式记账

交易规则
--------
t 日收盘后按模型分数在当天候选（封涨停的非ST非次新）里挑前 K 只，
t+1 日开盘买入；最早 t+2 日开盘卖出（T+1）。

- 买：只按开盘价成交。t+1 开盘就封死涨停（含一字板）的买不到，跳过，
  不顺延到更差的票上去凑数
- 卖：开盘跌停或停牌卖不出去的，顺延到下一个交易日开盘再卖
- 卖出所得同一开盘即可用于买入（集合竞价成交后资金当即可用，实盘就是
  先卖后买），但买入价按开盘价加冲击成本，比竞价价更差
- 持仓市值按等比后复权价盯市，分红计入

成本：佣金万2.5（最低5元）、过户费十万分之一、印花税卖出千1（2023-08-28起
万5），开盘冲击成本每边 0.15%。

对照组：同一候选池里随机选 K 只、全部等权买入。模型要比它们好才算有本事——
前面统计过，这个池子不加挑选、扣成本前平均每笔就亏 0.5%~1.6%。

用法：
    python emotion_backtest.py
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))


STAMP_CUT: date = date(2023, 8, 28)


@dataclass
class Costs:
    commission: float = 0.00025
    min_commission: float = 5.0
    transfer: float = 0.00001
    stamp_old: float = 0.001
    stamp_new: float = 0.0005
    slippage: float = 0.0015

    def buy_fee(self, amount: float) -> float:
        return max(amount * self.commission, self.min_commission) + amount * self.transfer

    def sell_fee(self, amount: float, day: date) -> float:
        stamp: float = self.stamp_new if day >= STAMP_CUT else self.stamp_old
        return max(amount * self.commission, self.min_commission) + amount * (self.transfer + stamp)


@dataclass
class Position:
    vt_symbol: str
    basis: float            # 买入时付出的金额（含冲击成本，不含手续费）
    entry_adj: float        # 买入当日开盘的复权价
    buy_day: date
    paid: float             # 实际付出的现金（含冲击成本与手续费），单笔收益的分母


def simulate(
    picks: dict[date, list[str]],
    market: dict[tuple[str, date], tuple[float, float, bool, bool]],
    days: list[date],
    capital: float,
    top_k: int,
    costs: Costs,
    min_order: float = 1000.0,
) -> tuple[list[tuple[date, float]], list[dict]]:
    """
    逐日模拟

    picks   t 日收盘后选出的、按分数排好序的候选（已过滤为 t+1 开盘可买入）
    market  (代码, 日期) -> (复权开盘, 复权收盘, 可交易, 开盘跌停)

    Returns
    -------
    (逐日权益, 成交记录)
    """
    cash: float = capital
    positions: list[Position] = []
    equity: list[tuple[date, float]] = []
    trades: list[dict] = []

    for i, day in enumerate(days):
        # 开盘先卖：持有过夜（T+1）且能卖的全部卖出
        keep: list[Position] = []
        for p in positions:
            bar = market.get((p.vt_symbol, day))
            if p.buy_day >= day or bar is None or not bar[2] or bar[3]:
                keep.append(p)
                continue

            value: float = p.basis * bar[0] / p.entry_adj * (1 - costs.slippage)
            fee: float = costs.sell_fee(value, day)
            cash += value - fee
            # 分母是实际付出的钱，不是 basis：basis 已扣掉买入冲击、不含买入手续费，
            # 用它会把买入那一侧的成本漏掉，平均每笔收益和胜率都偏高
            trades.append({"symbol": p.vt_symbol, "buy": p.buy_day, "sell": day,
                           "ret": (value - fee) / p.paid - 1})
        positions = keep

        # 再买：前一交易日收盘选出的票
        if i > 0:
            slots: int = top_k - len(positions)
            held: set[str] = {p.vt_symbol for p in positions}
            todo: list[str] = [s for s in picks.get(days[i - 1], []) if s not in held][:max(slots, 0)]

            for n, sym in enumerate(todo):
                bar = market.get((sym, day))
                if bar is None or not bar[2]:
                    continue

                budget: float = cash / (len(todo) - n)
                amount: float = budget / (1 + costs.commission + costs.transfer)
                if amount < min_order:
                    continue

                fee: float = costs.buy_fee(amount)
                cash -= amount + fee
                positions.append(Position(sym, amount * (1 - costs.slippage), bar[0], day, amount + fee))

        # 收盘盯市
        value: float = 0.0
        for p in positions:
            bar = market.get((p.vt_symbol, day))
            mark: float = bar[1] if bar else p.entry_adj
            value += p.basis * mark / p.entry_adj

        equity.append((day, cash + value))

    return equity, trades


def stats(equity: list[tuple[date, float]], trades: list[dict], capital: float) -> dict:
    """收益、回撤、夏普与逐年"""
    eq: np.ndarray = np.array([v for _, v in equity])
    ret: np.ndarray = np.diff(eq) / eq[:-1]
    peak: np.ndarray = np.maximum.accumulate(eq)
    years: float = len(eq) / 242

    yearly: dict[int, float] = {}
    prev: float = capital
    for (d, v), nxt in zip(equity, [*equity[1:], (None, None)], strict=True):
        if nxt[0] is None or nxt[0].year != d.year:
            yearly[d.year] = v / prev - 1
            prev = v

    tr: np.ndarray = np.array([t["ret"] for t in trades]) if trades else np.array([0.0])

    return {
        "total": eq[-1] / capital - 1,
        "annual": (eq[-1] / capital) ** (1 / years) - 1 if eq[-1] > 0 else -1.0,
        "max_dd": float((eq / peak - 1).min()),
        "sharpe": float(ret.mean() / ret.std() * np.sqrt(242)) if ret.std() > 0 else 0.0,
        "trades": len(trades),
        "win": float((tr > 0).mean()),
        "avg_trade": float(tr.mean()),
        "yearly": yearly,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="情绪龙头回测")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--signal-name", default="emotion_lgb")
    parser.add_argument("--capital", type=float, default=200_000)
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2026-10-14")
    return parser.parse_args()


def main() -> None:
    args: argparse.Namespace = parse_args()
    lab: Path = Path(args.lab)

    cand: pl.DataFrame = pl.read_parquet(lab / "emotion" / "candidates.parquet")
    sig: pl.DataFrame = pl.read_parquet(lab / "signal" / f"{args.signal_name}.parquet")
    start, end = datetime.strptime(args.start, "%Y-%m-%d"), datetime.strptime(args.end, "%Y-%m-%d")

    cand = cand.filter((pl.col("datetime") >= start) & (pl.col("datetime") <= end))
    cand = cand.join(sig, on=["datetime", "vt_symbol"], how="inner")

    # 只保留次日开盘买得到的候选
    fillable: pl.DataFrame = cand.filter(pl.col("fillable"))

    # 持仓期间要用到的行情：候选股票在回测区间里的每一天
    symbols: list[str] = cand["vt_symbol"].unique().to_list()
    panel: pl.DataFrame = pl.read_parquet(lab / "emotion" / "real_panel.parquet",
                                          columns=["datetime", "vt_symbol", "tradable", "open_dt"])
    panel = panel.filter(pl.col("vt_symbol").is_in(symbols) & (pl.col("datetime") >= start))
    adj: pl.DataFrame = pl.concat([
        pl.read_parquet(lab / "daily" / f"{s}.parquet", columns=["datetime", "open", "close"])
        .with_columns(pl.lit(s).alias("vt_symbol")) for s in symbols
    ]).with_columns(pl.col("datetime").cast(pl.Datetime("us")))
    panel = panel.join(adj, on=["datetime", "vt_symbol"], how="inner")

    market: dict = {
        (s, d.date()): (o, c, t, dt)
        for s, d, o, c, t, dt in panel.select(
            ["vt_symbol", "datetime", "open", "close", "tradable", "open_dt"]).iter_rows()
    }

    bench: pl.DataFrame = pl.read_parquet(lab / "daily" / "000300.SSE.parquet").filter(
        (pl.col("datetime") >= start) & (pl.col("datetime") <= end)).sort("datetime")
    days: list[date] = [d.date() for d in bench["datetime"]]

    costs: Costs = Costs()

    def picks_by(order: pl.Expr | None, seed: int | None = None) -> dict[date, list[str]]:
        df = fillable
        if seed is not None:
            rng = np.random.default_rng(seed)
            df = df.with_columns(pl.Series("rnd", rng.random(df.height)))
            order = pl.col("rnd")
        out: dict[date, list[str]] = {}
        for (d,), g in df.sort(order, descending=True).group_by("datetime", maintain_order=True):
            out[d.date()] = g["vt_symbol"].to_list()
        return out

    rows: list[tuple[str, dict]] = []
    model_picks = picks_by(pl.col("signal"))
    for k in (2, 3, 5):
        eq, tr = simulate(model_picks, market, days, args.capital, k, costs)
        rows.append((f"模型前{k}只", stats(eq, tr, args.capital)))

    for k in (3,):
        rnd = [stats(*simulate(picks_by(None, seed), market, days, args.capital, k, costs), args.capital)
               for seed in range(5)]
        avg = {key: float(np.mean([r[key] for r in rnd])) for key in ("total", "annual", "max_dd", "sharpe", "win", "avg_trade", "trades")}
        avg["yearly"] = {y: float(np.mean([r["yearly"].get(y, 0) for r in rnd])) for y in rnd[0]["yearly"]}
        rows.append((f"随机{k}只(5次平均)", avg))

    eq, tr = simulate(model_picks, market, days, args.capital, 40, costs)
    rows.append(("全部等权", stats(eq, tr, args.capital)))

    close: np.ndarray = bench["close"].to_numpy()
    b_years: dict[int, float] = {}
    prev = close[0]
    for d, c, nxt in zip(days, close, [*days[1:], None], strict=True):
        if nxt is None or nxt.year != d.year:
            b_years[d.year] = c / prev - 1
            prev = c

    width: int = 15
    print(f"\n回测 {args.start} ~ {args.end}，资金 {args.capital:,.0f}，信号 {args.signal_name}")
    print(f"{'':12s}" + "".join(f"{n:>{width}s}" for n, _ in rows) + f"{'沪深300':>{width}s}")
    for key, label, fmt in [("total", "总收益%", "{:.1%}"), ("annual", "年化%", "{:.1%}"),
                            ("max_dd", "最大回撤%", "{:.1%}"), ("sharpe", "夏普", "{:.2f}"),
                            ("trades", "成交笔数", "{:.0f}"), ("win", "胜率", "{:.1%}"),
                            ("avg_trade", "平均每笔%", "{:.2%}")]:
        line: str = f"{label:12s}" + "".join(f"{fmt.format(r[key]):>{width}s}" for _, r in rows)
        if key == "total":
            line += f"{close[-1] / close[0] - 1:>{width}.1%}"
        print(line)
    print("\n逐年收益：")
    for y in sorted(rows[0][1]["yearly"]):
        print(f"  {y}" + "".join(f"{r['yearly'].get(y, 0):>{width}.1%}" for _, r in rows) + f"{b_years.get(y, 0):>{width}.1%}")


if __name__ == "__main__":
    main()
