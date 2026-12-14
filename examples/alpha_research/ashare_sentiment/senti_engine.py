"""
情绪龙头第二轮的撮合：给定买入日和买入价，按 A 股规则算卖出和扣完成本的收益

卖出方式（SENTIMENT.md）：
  x  买入的下一个交易日开盘卖
  y  收盘还封着涨停就继续拿，第一次没封住的下一天开盘卖
  z  买入的下一个交易日收盘卖
开盘在跌停价卖不掉：当天收盘前打开了按收盘价卖，全天跌停顺延到下一天。
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from senti_data import TOL

STAMP_CUT: date = date(2023, 8, 28)


@dataclass(frozen=True)
class Costs:
    slippage: float = 0.001
    commission: float = 0.00025
    transfer: float = 0.00001
    stamp_old: float = 0.001
    stamp_new: float = 0.0005

    def stamp(self, day: date) -> float:
        return self.stamp_new if day >= STAMP_CUT else self.stamp_old


@dataclass
class Stock:
    date: np.ndarray        # datetime64[D]
    open: np.ndarray
    close: np.ndarray
    up: np.ndarray
    down: np.ndarray
    adj: np.ndarray


class Book:
    """每只股票按日期排好的日线数组"""

    def __init__(self, panel: pl.DataFrame) -> None:
        self.last_day: np.datetime64 = np.datetime64(panel["date"].max(), "D")
        self.stocks: dict[str, Stock] = {}
        cols = ["date", "open", "close", "up_limit", "down_limit", "adj_factor"]
        for (vt,), g in panel.sort(["vt_symbol", "date"]).select("vt_symbol", *cols).partition_by(
                "vt_symbol", as_dict=True, maintain_order=True).items():
            self.stocks[vt] = Stock(g["date"].to_numpy().astype("datetime64[D]"), *[g[c].to_numpy() for c in cols[1:]])

    def row(self, vt: str, day: date) -> int:
        """这只股票在 day 的行号，没有成交返回 -1"""
        s = self.stocks.get(vt)
        if s is None:
            return -1
        d = np.datetime64(day, "D")
        i = int(np.searchsorted(s.date, d))
        return i if i < len(s.date) and s.date[i] == d else -1


def settle(s: Stock, i: int, mode: str) -> tuple[int, float, bool] | None:
    """i 是买入那天的行号。返回 (卖出行号, 卖出价（未扣滑点）, 是否因跌停顺延)，数据不够返回 None"""
    n = len(s.date)
    j = i
    if mode == "y":
        while j < n and s.close[j] >= s.up[j] - TOL:
            j += 1
    j += 1
    delayed = False
    while j < n:
        if mode == "z" and not delayed:
            if s.close[j] > s.down[j] + TOL:
                return j, float(s.close[j]), False
        else:
            if s.open[j] > s.down[j] + TOL:
                return j, float(s.open[j]), delayed
            if s.close[j] > s.down[j] + TOL:
                return j, float(s.close[j]), True
        delayed = True
        j += 1
    return None


def trade(book: Book, vt: str, day: date, px: float, mode: str, costs: Costs) -> tuple | None:
    """
    day 当天以 px（未加滑点的市价）买入。买入价 = px × (1 + 滑点)，不超过涨停价。
    返回 (卖出日, 不扣成本收益, 扣完成本收益, 是否顺延)；买入日没有成交或还没到卖出日返回 None。
    退市前没卖掉的按最后一天收盘价算。
    """
    i = book.row(vt, day)
    if i < 0:
        return None
    s = book.stocks[vt]
    out = settle(s, i, mode)
    if out is None:
        if s.date[-1] >= book.last_day - np.timedelta64(15, "D") or i == len(s.date) - 1:
            return None
        j, raw, delayed = len(s.date) - 1, float(s.close[-1]), True
    else:
        j, raw, delayed = out
    ratio = s.adj[j] / s.adj[i]
    buy = min(px * (1 + costs.slippage), float(s.up[i]))
    exit_day = s.date[j].astype(object)
    paid = buy * (1 + costs.commission + costs.transfer)
    got = raw * (1 - costs.slippage) * ratio * (1 - costs.commission - costs.transfer - costs.stamp(exit_day))
    return exit_day, raw * ratio / px - 1, got / paid - 1, delayed


def run(book: Book, entries: pl.DataFrame, mode: str, costs: Costs | None = None) -> pl.DataFrame:
    """entries：vt_symbol、date（买入日）、px（买入的市价）。返回每笔的 exit_date、gross、net、delayed"""
    costs = costs or Costs()
    rows = []
    for vt, day, px in entries.select("vt_symbol", "date", "px").iter_rows():
        r = trade(book, vt, day, px, mode, costs)
        if r is not None:
            rows.append((vt, day, *r))
    return pl.DataFrame(rows, schema={"vt_symbol": pl.String, "date": pl.Date, "exit_date": pl.Date, "gross": pl.Float64,
                                      "net": pl.Float64, "delayed": pl.Boolean}, orient="row")


def day_stats(trades: pl.DataFrame, unit: str) -> dict:
    """按买入日平均后的统计。unit = 'month' 或 'year'：正收益的月份 / 年份占比"""
    if trades.is_empty():
        return {"trades": 0, "days": 0, "net_bp": None, "gross_bp": None, "t": None, "pos": None, "win": None}
    d = trades.group_by("date").agg(pl.col("net").mean(), pl.col("gross").mean()).sort("date")
    net = d["net"].to_numpy()
    sd = net.std(ddof=1) if len(net) > 1 else 0.0
    period = pl.col("date").dt.strftime("%Y-%m" if unit == "month" else "%Y")
    per = d.group_by(period.alias("p")).agg(pl.col("net").mean())
    return {
        "trades": trades.height, "days": len(net), "net_bp": float(net.mean() * 1e4), "gross_bp": float(d["gross"].mean() * 1e4),
        "t": float(net.mean() / sd * np.sqrt(len(net))) if sd > 0 else None,
        "pos": float((per["net"] > 0).mean()), "win": float((trades["net"] > 0).mean()),
    }
