"""
尾盘买、次日卖的回测

AShareBacktestingEngine 只有日线撮合，下不了 14:51 的单，这里按同一套 A 股规则单独实现：
- 费率、滑点与 AShareBacktestingEngine 默认值相同：佣金万 2.5（最低 5 元）、过户费十万分之一、卖出印花税万 5、单边滑点 0.1%
- T+1：当天买的最早下一个交易日卖
- 14:51 已涨停的买不到，顺延下一名；卖出时跌停、停牌的卖不掉，下一个交易日同一时刻再卖
- 100 股一手，单笔不足 1 万元不买；只用已到账的现金（早上卖出的钱当天可用）
- 除权：持仓按复权因子折算，相当于分红送转再投入

每天的顺序：先按 exit_col 的价格卖出，再在 14:51 买入，收盘按 15:00 收盘价记净值。
"""

from dataclasses import dataclass, field
from datetime import date

import polars as pl

COST_ROUND_TRIP: float = 0.001 * 2 + 0.00025 * 2 + 0.00001 * 2 + 0.0005     # 单笔 2 万元时的来回成本（选股扫描用）


@dataclass
class Settings:
    capital: float = 200_000.0
    top_n: int = 10
    cash_ratio: float = 0.95
    min_order: float = 10_000.0
    slippage: float = 0.001
    commission: float = 0.00025
    min_commission: float = 5.0
    transfer: float = 0.00001
    stamp: float = 0.0005


@dataclass
class Position:
    symbol: str
    shares: int
    buy_day: date
    adj: float
    cost: float


@dataclass
class Result:
    equity: pl.DataFrame
    trades: list[tuple] = field(default_factory=list)
    rejects: dict[str, int] = field(default_factory=lambda: {"涨停买不到": 0, "跌停卖不掉": 0, "停牌卖不掉": 0})


def eligible(panel: pl.DataFrame, min_days: int = 60, min_amt: float = 3e7, min_last10: float = 4e6, min_price: float = 2.0) -> pl.DataFrame:
    """14:50 能看到的条件：非 ST、上市够久、成交够、没有涨跌停、数据没问题。全部是决策时点已知的量"""
    return panel.filter(
        ~pl.col("is_st")
        & (pl.col("list_days") >= min_days)
        & ~pl.col("bad_seen")
        & pl.col("c_1450").is_not_null()
        & (pl.col("c_1450") >= min_price)
        & (pl.col("c_1450") < pl.col("up_limit") - 1e-6)
        & (pl.col("c_1450") > pl.col("down_limit") + 1e-6)
        & (pl.col("amt") >= min_amt)
        & (pl.col("amt_last10") >= min_last10)
    )


def fee(amount: float, sell: bool, s: Settings) -> float:
    commission: float = max(amount * s.commission, s.min_commission)
    return commission + amount * s.transfer + (amount * s.stamp if sell else 0.0)


def simulate(panel: pl.DataFrame, ranked: pl.DataFrame, exit_col: str, s: Settings | None = None) -> Result:
    """
    panel：全部股票每天一行；ranked：date、vt_symbol、rank（每天按名次买，买不到的顺延）
    """
    s = s or Settings()
    columns: list[str] = ["vt_symbol", "date", "entry_px", "up_limit", "down_limit", "adj_factor", "c_1450", "close_1500", exit_col]
    symbols = ranked["vt_symbol"].unique().to_list()
    days: list[date] = sorted(panel["date"].unique().to_list())
    by_day: dict[date, dict[str, tuple]] = {d: {} for d in days}
    for row in panel.filter(pl.col("vt_symbol").is_in(symbols)).select(columns).iter_rows():
        by_day[row[1]][row[0]] = row
    order: dict[date, list[str]] = {}
    for d, group in ranked.sort(["date", "rank"]).group_by("date", maintain_order=True):
        order[d[0]] = group["vt_symbol"].to_list()

    result = Result(equity=pl.DataFrame())
    cash: float = s.capital
    holdings: list[Position] = []
    last_close: dict[str, float] = {}
    curve: list[tuple[date, float, int]] = []

    def mark(pos: Position, today: dict[str, tuple], price_idx: int) -> float:
        """持仓市值（当天没有价格的按最后一个收盘价），复权因子折算"""
        row = today.get(pos.symbol)
        if row is None or row[price_idx] is None:
            return pos.shares * last_close.get(pos.symbol, pos.cost)
        return pos.shares * row[price_idx] * (row[5] / pos.adj)

    for day in days:
        today = by_day[day]

        # 卖出
        for pos in list(holdings):
            if pos.buy_day >= day:
                continue
            row = today.get(pos.symbol)
            if row is None or row[8] is None:
                result.rejects["停牌卖不掉"] += 1
                continue
            if row[8] <= row[4] + 1e-6:
                result.rejects["跌停卖不掉"] += 1
                continue
            amount: float = pos.shares * (row[5] / pos.adj) * row[8] * (1 - s.slippage)
            cost: float = fee(amount, True, s)
            cash += amount - cost
            holdings.remove(pos)
            result.trades.append((day, pos.symbol, "卖", amount, cost))

        # 14:51 买入：资金按 14:50 的市值分配
        equity_now: float = cash + sum(mark(p, today, 6) for p in holdings)
        target: float = equity_now * s.cash_ratio / s.top_n
        held: set[str] = {p.symbol for p in holdings}
        for symbol in order.get(day, []):
            if len(holdings) >= s.top_n:
                break
            if symbol in held:
                continue
            row = today.get(symbol)
            if row is None or row[2] is None:
                continue
            if row[2] >= row[3] - 1e-6:
                result.rejects["涨停买不到"] += 1
                continue
            price: float = row[2] * (1 + s.slippage)
            budget: float = min(target, cash)
            shares: int = int(budget / price / (1 + s.commission) / 100) * 100
            amount = shares * price
            if shares <= 0 or amount < s.min_order:
                continue
            cost = fee(amount, False, s)
            cash -= amount + cost
            holdings.append(Position(symbol, shares, day, row[5], price))
            held.add(symbol)
            result.trades.append((day, symbol, "买", amount, cost))

        # 收盘记净值
        for pos in holdings:
            row = today.get(pos.symbol)
            if row is not None and row[7] is not None:
                last_close[pos.symbol] = row[7] * (row[5] / pos.adj)
        curve.append((day, cash + sum(mark(p, today, 7) for p in holdings), len(holdings)))

    result.equity = pl.DataFrame(curve, schema=["date", "equity", "holdings"], orient="row")
    return result


def stats(equity: pl.DataFrame, start_value: float, annual_days: int = 242) -> dict[str, float]:
    """一段净值的统计：start_value 是这段开始前一天的净值"""
    values: list[float] = [start_value] + equity["equity"].to_list()
    series = pl.Series(values)
    rets = series.pct_change().drop_nulls()
    peak = series.cum_max()
    days: int = len(values) - 1
    total: float = values[-1] / values[0] - 1
    std: float = float(rets.std() or 0.0)
    return {
        "days": days,
        "total": total,
        "annual": (1 + total) ** (annual_days / days) - 1 if days else 0.0,
        "max_dd": float((series / peak - 1).min()),
        "sharpe": float(rets.mean()) / std * annual_days ** 0.5 if std else 0.0,
        "win_days": float((rets > 0).mean()),
    }
