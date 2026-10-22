"""
创新高突破策略：回测与参数逐年滚动选择

规则（来自用户给的方案，回测口径见下）：

买入（6 项同时满足）
    1. 收盘价创历史新高（后复权，上市满 365 天）
    2. MA5 > MA20，且收盘价站上两条均线
    3. 成交量 > 前 20 日均量 × vol_mult（默认 1.5）
    4. 创业板指收盘 > 其 20 日均线
    5. 14 日 RSI < 85
    6. 未持有、不在冷却期（卖出后 cooldown 个交易日内不买回）
    同一天候选多于空位时按量比从高到低取。

卖出
    移动止盈     持仓以来最高收盘价 ≥ 成本 × (1 + trail_start) 后，收盘价从最高回落 trail_drop
    不创新高     连续 nh_days 个交易日收盘价没有超过持仓以来最高收盘价
    ATR 止损     盘中最低价 ≤ 成本 − atr_mult × ATR14（ATR 取买入信号日的值），盘中触价即卖
    时间止损     持有满 max_hold 个交易日
    ST           持仓戴帽，次日开盘卖出（硬性规则）

仓位：总资金 10 万；单只 = 总资产 × 20%（约 2 万），最多 5 只；总资产从高点回撤 > 15% 全部清仓，暂停买入 5 个交易日

回测口径（与实盘一致、不用未来数据）
------------------------------------
原方案"14:50~15:00 用收盘价判断并买入"：14:50 时收盘价还不知道，按收盘价判断再按收盘价
成交就是未来函数；分钟线只有最近一年，不够做长回测。这里改为：

    T 日收盘后用 T 日数据判断  →  T+1 日开盘成交（买入、收盘类卖出都一样）
    ATR 止损：止损价在 T 日收盘时已确定；T+1 日（买入次日起，满足 T+1）最低价 ≤ 止损价即成交，
             成交价 = min(开盘价, 止损价)，即跳空低开按开盘价成交

撮合规则与 ashare_backtesting.AShareBacktestingEngine 相同：
    停牌不成交；开盘价 ≥ 涨停价买不到；开盘价 ≤ 跌停价卖不掉（次日再卖）；
    滑点 0.1%；佣金万 2.5 最低 5 元 + 过户费十万分之一 + 卖出印花税（2023-08-28 前千 1、后万 5）；
    100 股一手；涨跌停价用交易所公布值（tushare stk_limit）。
股票池：沪深主板 + 创业板，剔除科创板、北交所、ST（按时点；成交日戴帽的也不买）；含已退市股票。
持仓按后复权价估值（分红送转不会造成假亏损）。

用法：
    python breakout_strategy.py --single                 # 用方案原始参数跑一遍
    python breakout_strategy.py                          # 参数网格 + 逐年滚动选参
"""

import argparse
import itertools
import sys
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from ashare_backtesting import STAMP_CUT                                                 # noqa: E402
from risk_robustness import stats                                                       # noqa: E402
from walkforward_params import chained_daily, rebase, select_by_year, summarize, yearly_returns   # noqa: E402

COLUMNS: list[str] = [
    "date", "vt_symbol", "board", "is_st", "suspended", "list_days", "volume",
    "open", "close", "up_limit", "down_limit",
    "open_hfq", "high_hfq", "low_hfq", "close_hfq", "circ_mv",
]
CHINEXT_INDEX: str = "399006.SZ"
# 股票池：沪深主板 + 创业板，剔除科创板、北交所（ST 另按时点剔除）
BOARDS: list[str] = ["sse_main", "szse_main", "chinext"]
SLIPPAGE: float = 0.001

# 方案原始参数
SPEC: dict = {
    "vol_mult": 1.5, "rsi_cap": 85.0, "atr_mult": 2.0, "trail_start": 0.30, "trail_drop": 0.08,
    "nh_days": 10, "max_hold": 60, "max_pos": 5, "size": 0.20, "dd_limit": 0.15, "pause_days": 5,
    "cooldown": 10, "rank": "vol_desc", "mkt_exit": 0,
}

# 选参网格：只动方案里含糊或明显影响收益的几项，其余保持原方案
GRID: dict[str, list] = {
    "vol_mult": [1.5, 2.0],
    "atr_mult": [1.5, 2.0, 3.0],
    "trail_start": [0.20, 0.30],
    "trail_drop": [0.08, 0.12],
    "nh_days": [10, 20],
}


# 结构性选择也放进来：原方案没写候选排序；ATR 止损、组合回撤清仓是否该用
WIDE_GRID: dict[str, list] = {
    "vol_mult": [1.5, 2.0],
    "rank": ["vol_desc", "vol_asc", "rsi_asc"],
    "atr_mult": [2.0, 3.0, 0.0],          # 0 = 不用 ATR 止损
    "dd_limit": [0.15, 1.0],              # 1.0 = 不用组合回撤清仓
    "trail_start": [0.20, 0.30],
    "nh_days": [10, 20, 40],
    # 大盘退出：创业板指连续 N 天收在 20 日线下方，次日开盘清仓（0 = 不用；1 = 一跌破就清）
    "mkt_exit": [0, 1, 3],
}

def rank_combo(c: list[tuple]) -> list[tuple]:
    """低波动、大市值、离 20 日线近，三项排名相加"""
    if len(c) < 2:
        return c
    score: dict[int, int] = dict.fromkeys(range(len(c)), 0)
    for key in (lambda x: x[4], lambda x: -x[5], lambda x: x[6]):
        for r, i in enumerate(sorted(range(len(c)), key=lambda i: key(c[i]))):
            score[i] += r
    return [c[i] for i in sorted(range(len(c)), key=lambda i: score[i])]


# 同一天候选多于空位时的挑选顺序
RANKERS = {
    "vol_desc": lambda c: sorted(c, key=lambda x: -x[1]),
    "vol_asc": lambda c: sorted(c, key=lambda x: x[1]),
    "rsi_asc": lambda c: sorted(c, key=lambda x: x[2]),
    "lowvol": lambda c: sorted(c, key=lambda x: x[4]),         # ATR/价格 低的优先
    "bigcap": lambda c: sorted(c, key=lambda x: -x[5]),        # 流通市值大的优先
    "combo": rank_combo,
}

# 第二轮：大盘退出不用（收益最高）；加入低波动、大市值、综合排序，不创新高天数与持有上限放宽
WIDE2_GRID: dict[str, list] = {
    "vol_mult": [1.5, 2.0],
    "rank": ["vol_desc", "rsi_asc", "lowvol", "bigcap", "combo"],
    "atr_mult": [2.0, 3.0, 0.0],
    "dd_limit": [0.15, 1.0],
    "trail_start": [0.20, 0.30],
    "nh_days": [10, 20, 40, 60],
    "max_hold": [60, 120],
}


def param_name(p: dict) -> str:
    name: str = (f"V{p['vol_mult']:g}A{p['atr_mult']:g}T{round(p['trail_start'] * 100)}"
                 f"D{round(p['trail_drop'] * 100)}N{p['nh_days']}")
    if p["rank"] != "vol_desc":
        name += f"R{p['rank']}"
    if p["dd_limit"] < 1:
        name += f"DD{round(p['dd_limit'] * 100)}"
    if p["mkt_exit"]:
        name += f"M{p['mkt_exit']}"
    if p["max_hold"] != 60:
        name += f"H{p['max_hold']}"
    return name


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
def load_daily(clean: Path, end: date) -> pl.DataFrame:
    """全部历史（算历史新高要从上市起），沪深主板 + 创业板（剔除科创板、北交所）；停牌和无成交的日子不算交易日"""
    frames: list[pl.DataFrame] = [
        pl.read_parquet(f, columns=COLUMNS)
        for f in sorted((clean / "daily").glob("*.parquet")) if int(f.stem) <= end.year
    ]
    return (
        pl.concat(frames)
        .filter(pl.col("board").is_in(BOARDS) & (pl.col("date") <= end))
        .filter(~pl.col("suspended") & (pl.col("volume") > 0) & pl.col("close_hfq").is_not_null()
                & pl.col("open_hfq").is_not_null())
        .sort(["vt_symbol", "date"])
    )


def add_indicators(df: pl.DataFrame) -> pl.DataFrame:
    """所有指标只用当天及以前的数据"""
    g = "vt_symbol"
    c = pl.col("close_hfq")
    df = df.with_columns(
        (c > c.cum_max().shift(1).over(g)).fill_null(False).alias("new_high"),
        c.rolling_mean(5).over(g).alias("ma5"),
        c.rolling_mean(20).over(g).alias("ma20"),
        (pl.col("volume") / pl.col("volume").rolling_mean(20).shift(1).over(g)).alias("vol_ratio"),
        c.shift(1).over(g).alias("prev_close"),
    )
    df = df.with_columns((c / pl.col("ma20") - 1).alias("bias20"))
    diff = (c - pl.col("prev_close")).fill_null(0.0)
    tr = pl.max_horizontal(
        pl.col("high_hfq") - pl.col("low_hfq"),
        (pl.col("high_hfq") - pl.col("prev_close")).abs(),
        (pl.col("low_hfq") - pl.col("prev_close")).abs(),
    )
    df = df.with_columns(
        diff.clip(lower_bound=0).ewm_mean(alpha=1 / 14, adjust=False, min_samples=14).over(g).alias("avg_gain"),
        (-diff).clip(lower_bound=0).ewm_mean(alpha=1 / 14, adjust=False, min_samples=14).over(g).alias("avg_loss"),
        tr.ewm_mean(alpha=1 / 14, adjust=False, min_samples=14).over(g).alias("atr"),
    )
    return df.with_columns(
        pl.when(pl.col("avg_loss") == 0).then(100.0)
        .otherwise(100 - 100 / (1 + pl.col("avg_gain") / pl.col("avg_loss"))).alias("rsi")
    )


def market_state(tushare: Path) -> tuple[dict[date, bool], dict[date, int]]:
    """
    创业板指（当天收盘可知）：是否收在 20 日均线之上；连续收在 20 日线下方的天数
    """
    idx = (pl.read_parquet(tushare / "index_daily" / "index_daily.parquet")
           .filter(pl.col("ts_code") == CHINEXT_INDEX)
           .select(pl.col("trade_date").str.to_date("%Y%m%d").alias("date"), pl.col("close"))
           .sort("date")
           .with_columns((pl.col("close") > pl.col("close").rolling_mean(20)).fill_null(False).alias("ok")))
    ok: dict[date, bool] = dict(zip(idx["date"].to_list(), idx["ok"].to_list(), strict=True))
    below: dict[date, int] = {}
    n: int = 0
    for d, flag in ok.items():
        n = 0 if flag else n + 1
        below[d] = n
    return ok, below


def market_ok(tushare: Path) -> dict[date, bool]:
    return market_state(tushare)[0]


@dataclass
class SymbolBars:
    """一只股票的逐日数据（只含交易日），按日期二分查找"""
    days: np.ndarray
    cols: dict[str, np.ndarray]

    def row(self, day: int) -> int | None:
        i: int = int(np.searchsorted(self.days, day))
        return i if i < len(self.days) and self.days[i] == day else None


@dataclass
class Market:
    days: list[date]
    ok: dict[date, bool]
    candidates: dict[date, list[tuple]]       # (vt_symbol, vol_ratio, rsi, atr, natr, circ_mv, bias20)，按量比降序
    bars: dict[str, SymbolBars]
    last_day: dict[str, int]
    below: dict[date, int] = field(default_factory=dict)     # 创业板指连续收在 20 日线下方的天数


def build_market(start: date, end: date, clean: Path, tushare: Path) -> Market:
    df: pl.DataFrame = add_indicators(load_daily(clean, end))

    cand = df.filter(
        (pl.col("date") >= start) & pl.col("new_high")
        & (pl.col("ma5") > pl.col("ma20")) & (pl.col("close_hfq") > pl.col("ma5"))
        & (pl.col("close_hfq") > pl.col("ma20"))
        & (pl.col("vol_ratio") > min(GRID["vol_mult"])) & pl.col("rsi").is_not_null() & pl.col("atr").is_not_null()
        & (pl.col("list_days") >= 365) & ~pl.col("is_st")
    ).select(["date", "vt_symbol", "vol_ratio", "rsi", "atr", (pl.col("atr") / pl.col("close_hfq")).alias("natr"),
              pl.col("circ_mv").fill_null(0.0), "bias20"]).sort(["date", "vol_ratio"], descending=[False, True])

    candidates: dict[date, list[tuple]] = {}
    for d, *row in cand.iter_rows():
        candidates.setdefault(d, []).append(tuple(row))

    syms: list[str] = cand["vt_symbol"].unique().to_list()
    sub = df.filter(pl.col("vt_symbol").is_in(syms) & (pl.col("date") >= start)).with_columns(
        (pl.col("date").cast(pl.Int32)).alias("day"))
    bars: dict[str, SymbolBars] = {}
    last_day: dict[str, int] = {}
    keep = ["open", "close", "up_limit", "down_limit", "open_hfq", "low_hfq", "close_hfq"]
    for (sym,), part in sub.partition_by("vt_symbol", as_dict=True).items():
        bars[sym] = SymbolBars(part["day"].to_numpy(),
                               {k: part[k].to_numpy() for k in keep} | {"is_st": part["is_st"].to_numpy()})
        last_day[sym] = int(part["day"][-1])

    days: list[date] = sorted(df.filter((pl.col("date") >= start) & (pl.col("date") <= end))["date"].unique().to_list())
    ok, below = market_state(tushare)
    return Market(days, ok, candidates, bars, last_day, below)


# ----------------------------------------------------------------------
# 回测
# ----------------------------------------------------------------------
def fee(amount: float, sell: bool, day: date) -> float:
    f: float = max(amount * 0.00025, 5.0) + amount * 0.00001
    if sell:
        f += amount * (0.001 if day < STAMP_CUT else 0.0005)
    return f


@dataclass
class Position:
    shares: int
    entry_raw: float           # 实际买入价（不复权，含滑点）
    entry_hfq: float           # 同一价格的后复权值
    entry_k: int
    stop_hfq: float
    peak_hfq: float
    since_high: int = 0
    held: int = 0
    last_hfq: float = 0.0

    def value(self, price_hfq: float) -> float:
        return self.shares * self.entry_raw * price_hfq / self.entry_hfq


@dataclass
class Result:
    daily: pl.DataFrame
    trades: list[dict] = field(default_factory=list)


def run(m: Market, p: dict, capital: float) -> Result:
    cash: float = float(capital)
    pos: dict[str, Position] = {}
    pending_sell: dict[str, str] = {}
    pending_buy: list[tuple] = []
    cooldown: dict[str, int] = {}
    pause_until: int = -1
    peak_equity: float = float(capital)
    balances: list[float] = []
    trades: list[dict] = []

    def sell(sym: str, price_hfq: float, d: date, k: int, reason: str) -> None:
        nonlocal cash
        ps: Position = pos.pop(sym)
        amount: float = ps.value(price_hfq)
        cash += amount - fee(amount, True, d)
        cooldown[sym] = k + p["cooldown"]
        trades.append({"date": d, "vt_symbol": sym, "side": "卖", "reason": reason, "amount": amount,
                       "ret": price_hfq / ps.entry_hfq - 1, "held": ps.held})

    for k, d in enumerate(m.days):
        day: int = (d - date(1970, 1, 1)).days

        # 1. 开盘：先卖后买。持仓已退市（之后再无K线）的，按最后收盘价了结
        for sym in pos:
            if sym not in pending_sell and m.bars[sym].row(day) is None and day > m.last_day[sym]:
                pending_sell[sym] = "退市"
        for sym, reason in list(pending_sell.items()):
            if sym not in pos:
                pending_sell.pop(sym)
                continue
            b = m.bars[sym]
            i = b.row(day)
            if i is None:
                if day > m.last_day[sym]:             # 数据已结束（退市），按最后收盘价了结
                    sell(sym, pos[sym].last_hfq, d, k, "退市")
                    pending_sell.pop(sym)
                continue
            if b.cols["open"][i] <= b.cols["down_limit"][i] + 0.001:
                continue                                # 开盘跌停卖不掉，次日再卖
            sell(sym, b.cols["open_hfq"][i] * (1 - SLIPPAGE), d, k, reason)
            pending_sell.pop(sym)

        for sym, budget, atr in pending_buy:
            b = m.bars[sym]
            i = b.row(day)
            if i is None or b.cols["is_st"][i] or b.cols["open"][i] >= b.cols["up_limit"][i] - 0.001:
                continue
            price: float = b.cols["open"][i] * (1 + SLIPPAGE)
            shares: int = int(min(budget, cash) / price / 100) * 100
            while shares >= 100 and shares * price + fee(shares * price, False, d) > cash:
                shares -= 100
            if shares < 100:
                continue
            amount = shares * price
            cash -= amount + fee(amount, False, d)
            entry_hfq: float = b.cols["open_hfq"][i] * (1 + SLIPPAGE)
            stop: float = entry_hfq - p["atr_mult"] * atr if p["atr_mult"] > 0 else 0.0
            pos[sym] = Position(shares, price, entry_hfq, k, stop, entry_hfq,
                                last_hfq=entry_hfq)
            trades.append({"date": d, "vt_symbol": sym, "side": "买", "reason": "", "amount": amount,
                           "ret": 0.0, "held": 0})
        pending_buy = []

        # 2. 盘中：ATR 止损（买入次日起）
        for sym in list(pos):
            ps = pos[sym]
            if ps.entry_k >= k or sym in pending_sell:
                continue
            b = m.bars[sym]
            i = b.row(day)
            if i is None or b.cols["low_hfq"][i] > ps.stop_hfq:
                continue
            if b.cols["open"][i] <= b.cols["down_limit"][i] + 0.001:
                continue                                # 开盘就跌停，盘中能否卖出不确定，从严按卖不掉
            sell(sym, min(b.cols["open_hfq"][i], ps.stop_hfq) * (1 - SLIPPAGE), d, k, "ATR止损")

        # 3. 收盘：估值、更新状态
        equity: float = cash
        for sym, ps in pos.items():
            b = m.bars[sym]
            i = b.row(day)
            ps.held += 1
            if i is not None:
                ch: float = float(b.cols["close_hfq"][i])
                ps.last_hfq = ch
                if ch > ps.peak_hfq:
                    ps.peak_hfq, ps.since_high = ch, 0
                else:
                    ps.since_high += 1
            equity += ps.value(ps.last_hfq)
        balances.append(equity)
        peak_equity = max(peak_equity, equity)

        # 4. 收盘后决定次日的卖出
        if p["mkt_exit"] and m.below.get(d, 0) >= p["mkt_exit"]:
            for sym in pos:
                pending_sell.setdefault(sym, "大盘跌破20日线")
        elif equity < peak_equity * (1 - p["dd_limit"]):
            for sym in pos:
                pending_sell.setdefault(sym, "组合回撤清仓")
            pause_until = k + 1 + p["pause_days"]
            peak_equity = equity
        else:
            for sym, ps in pos.items():
                if sym in pending_sell:
                    continue
                b = m.bars[sym]
                i = b.row(day)
                if i is not None and b.cols["is_st"][i]:
                    pending_sell[sym] = "ST"
                elif ps.peak_hfq >= ps.entry_hfq * (1 + p["trail_start"]) \
                        and ps.last_hfq <= ps.peak_hfq * (1 - p["trail_drop"]):
                    pending_sell[sym] = "移动止盈"
                elif ps.since_high >= p["nh_days"]:
                    pending_sell[sym] = "不创新高"
                elif ps.held >= p["max_hold"]:
                    pending_sell[sym] = "时间止损"

        # 5. 收盘后选次日买入
        if k >= pause_until and m.ok.get(d, False):
            slots: int = p["max_pos"] - (len(pos) - sum(1 for s in pending_sell if s in pos))
            for sym, vr, rsi, atr, *_ in RANKERS[p["rank"]](m.candidates.get(d, [])):
                if slots <= 0:
                    break
                if vr <= p["vol_mult"] or rsi >= p["rsi_cap"] or sym in pos or cooldown.get(sym, -1) > k:
                    continue
                pending_buy.append((sym, equity * p["size"], atr))
                slots -= 1

    daily = pl.DataFrame({"date": m.days, "balance": balances}, schema={"date": pl.Date, "balance": pl.Float64})
    return Result(daily, trades)


def trade_stats(trades: list[dict]) -> dict:
    sells = [t for t in trades if t["side"] == "卖"]
    if not sells:
        return {"交易次数": 0}
    rets = np.array([t["ret"] for t in sells])
    reasons: dict[str, int] = {}
    for t in sells:
        reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
    return {"交易次数": len(sells), "胜率": float((rets > 0).mean()), "平均每笔": float(rets.mean()),
            "平均持有": float(np.mean([t["held"] for t in sells])), "卖出原因": reasons}


# ----------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="创新高突破策略回测与逐年滚动选参")
    p.add_argument("--clean", default=r"D:\WorkSpace\alpha_lab\clean")
    p.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    p.add_argument("--out", default=r"D:\WorkSpace\alpha_lab\breakout")
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default="2026-10-15")
    p.add_argument("--first-oos-year", type=int, default=2017)
    p.add_argument("--capital", type=float, default=100_000, help="策略总资金（用户定为 10 万）")
    p.add_argument("--single", action="store_true", help="只用方案原始参数跑一遍")
    p.add_argument("--wide", action="store_true", help="用 WIDE_GRID（含排序方式、是否用 ATR 止损和组合清仓）")
    p.add_argument("--wide2", action="store_true", help="用 WIDE2_GRID（低波动/大市值排序、更长持有）")
    p.add_argument("--check-lookahead", default="", metavar="CUT",
                   help="截断测试：数据截到 CUT 与截到 --end 各跑一遍，CUT 之前每天的候选与净值必须完全一致")
    return p.parse_args()


def check_lookahead(args: argparse.Namespace, start: date, end: date) -> int:
    """
    截断测试

    只给数据到 cut 与给数据到 end，各算一遍候选信号并回测。任何一处用到未来数据
    （指标往后看、股票池或停牌按未来信息筛选），cut 之前的结果就会不同。
    """
    cut: date = datetime.strptime(args.check_lookahead, "%Y-%m-%d").date()
    short: Market = build_market(start, cut, Path(args.clean), Path(args.tushare))
    full: Market = build_market(start, end, Path(args.clean), Path(args.tushare))

    bad_days: list[date] = [d for d in short.days
                            if [c[:2] for c in short.candidates.get(d, [])] != [c[:2] for c in full.candidates.get(d, [])]]
    a: pl.DataFrame = run(short, SPEC, args.capital).daily
    b: pl.DataFrame = run(full, SPEC, args.capital).daily.filter(pl.col("date") <= cut)
    diff: float = float((a["balance"] - b["balance"]).abs().max()) if a.height == b.height else float("inf")

    print(f"截断测试 {start} ~ {cut}：候选不一致的交易日 {len(bad_days)} 个"
          f"{'，例如 ' + str(bad_days[:5]) if bad_days else ''}；净值最大差 {diff:.6f} 元")
    ok: bool = not bad_days and diff < 1e-6
    print("结论：", "一致，没有用到未来数据" if ok else "不一致，存在未来数据，需要排查")
    return 0 if ok else 1


def main() -> int:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()

    if args.check_lookahead:
        return check_lookahead(args, start, end)

    t0 = datetime.now()
    print(f"[{t0:%H:%M:%S}] 读取日线、计算指标 ...", flush=True)
    m: Market = build_market(start, end, Path(args.clean), Path(args.tushare))
    print(f"[{datetime.now():%H:%M:%S}] {len(m.days)} 个交易日，候选信号 {sum(map(len, m.candidates.values())):,} 个，"
          f"涉及 {len(m.bars)} 只股票", flush=True)

    grid: dict[str, list] = WIDE2_GRID if args.wide2 else WIDE_GRID if args.wide else GRID
    combos: list[dict] = [SPEC] if args.single else [
        {**SPEC, **dict(zip(grid, values, strict=True))} for values in itertools.product(*grid.values())
    ]
    frames: list[pl.DataFrame] = []
    for n, p in enumerate(combos, 1):
        r: Result = run(m, p, args.capital)
        s: dict = stats(r.daily, args.capital)
        ts: dict = trade_stats(r.trades)
        name: str = param_name(p)
        frames.append(r.daily.with_columns(pl.lit(name).alias("variant")))
        print(f"[{n}/{len(combos)}] {name:18s} 复利年化 {s['annual']:+7.1%}  最大回撤 {s['max_dd']:+7.1%}  "
              f"夏普 {s['sharpe']:5.2f}  交易 {ts.get('交易次数', 0)}  胜率 {ts.get('胜率', 0):.1%}", flush=True)
        if p == SPEC:
            pl.DataFrame(r.trades).write_csv(out / "trades_spec.csv")
            print(f"    方案原始参数：{ts}", flush=True)

    df = pl.concat(frames)
    df.write_parquet(out / ("spec_daily.parquet" if args.single else "wide2_daily.parquet" if args.wide2 else
                            "wide_daily.parquet" if args.wide else "grid_daily.parquet"))
    yearly = yearly_returns(df, args.capital)
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=200, float_precision=4, tbl_hide_dataframe_shape=True):
        spec_name = param_name(SPEC)
        print("\n方案原始参数逐年收益：")
        print(yearly.filter(pl.col("variant") == spec_name).select(["year", "ret"]))
        if args.single:
            return 0

        picks = select_by_year(yearly, args.first_oos_year)
        chained = chained_daily(df, picks, args.capital)
        oos = yearly.filter(pl.col("year") >= args.first_oos_year).group_by("variant").agg(
            (1 + pl.col("ret")).product().alias("growth")).sort("growth", descending=True)
        hindsight: str = oos["variant"][0]
        print("\n逐年滚动选中的参数（只看之前各年）：")
        print(picks)
        print(f"\n样本外 {args.first_oos_year} ~ {args.end}：")
        print(pl.DataFrame([
            summarize("逐年滚动选参（样本外）", chained, args.capital),
            summarize(f"方案原始参数 {spec_name}", rebase(df, spec_name, args.first_oos_year, args.capital), args.capital),
            summarize(f"事后最好 {hindsight}（含未来函数）", rebase(df, hindsight, args.first_oos_year, args.capital),
                      args.capital),
        ]))
        chained.write_parquet(out / "walkforward_chained.parquet")
    print(f"[{datetime.now():%H:%M:%S}] 完成，用时 {(datetime.now() - t0).seconds // 60} 分钟", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
