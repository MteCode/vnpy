"""
ETF 日内撮合（T+0，当天买当天卖，不留过夜仓）

- 第 i 根收盘出信号，第 i+1 根开盘成交；下一根不在同一天的信号作废
- 买价 = 开盘价 + slip_ticks 跳，卖价 = 开盘价 - slip_ticks 跳（一跳 0.001 元）
- 开盘价已到涨停价的买不到，到跌停价的卖不掉（下一根再卖）
- 只在当天能做（eligible）的日子开仓；信号 K 线结束时刻 09:35 ~ LAST_SIGNAL
- 收盘前强制卖出：FORCE_EXIT 那根 K 线开盘卖（14:55 结束的那根，开盘价约是 14:50 的价格）；
  当天最后一根 K 线还没卖掉（停牌、跌停）的按最后一根收盘价记，单独计数
- 每笔固定金额 notional，100 份一手；佣金双边 commission，最低 min_commission；ETF 没有印花税
- 收益率按买入金额算，含费用
- max_hold > 0 时，买入成交那根算第 1 根，持满 max_hold 根就在下一根开盘卖
"""

from dataclasses import dataclass, field

import numpy as np

from etf_rules import Bars, Signals, hm

TICK: float = 0.001
LAST_SIGNAL: int = hm(14, 40)
FORCE_EXIT: int = hm(14, 55)


@dataclass
class Costs:
    slip_ticks: float = 1.0
    commission: float = 0.0001
    min_commission: float = 5.0
    notional: float = 100_000.0


@dataclass
class Trade:
    day: int
    entry_minute: int
    exit_minute: int
    entry_px: float
    exit_px: float
    shares: int
    gross: float          # 不扣滑点和佣金：开盘价对开盘价
    net: float
    forced: bool
    stuck: bool           # 收盘时还卖不掉，按收盘价记


@dataclass
class SimResult:
    trades: list[Trade] = field(default_factory=list)
    rejected_up_limit: int = 0


def simulate(b: Bars, signals: Signals, eligible: np.ndarray, up: np.ndarray, down: np.ndarray, costs: Costs,
             max_hold: int = 0) -> SimResult:
    """
    eligible、up、down：逐根 K 线（同一天相同）的可交易标记、涨停价、跌停价
    """
    enter, exit_, stop = signals
    n = len(b)
    res = SimResult()
    pos = False
    pending_buy = pending_sell = False
    entry_raw = entry_px = stop_px = 0.0
    shares = 0
    entry_minute = entry_idx = 0
    forced = False
    slip = costs.slip_ticks * TICK
    same_next = np.zeros(n, dtype=bool)
    same_next[:-1] = b.day[1:] == b.day[:-1]

    def fee(amount: float) -> float:
        return max(amount * costs.commission, costs.min_commission)

    def close_trade(i: int, raw: float, px: float, stuck: bool) -> None:
        nonlocal pos
        buy_amt, sell_amt = entry_px * shares, px * shares
        net = (sell_amt - buy_amt - fee(buy_amt) - fee(sell_amt)) / buy_amt
        res.trades.append(Trade(int(b.day[i]), entry_minute, int(b.minute[i]), entry_px, px, shares,
                                raw / entry_raw - 1, net, forced, stuck))
        pos = False

    for i in range(n):
        o = b.open[i]
        # 开盘：先处理上一根的委托
        if pending_buy:
            pending_buy = False
            if o >= up[i] - 1e-9:
                res.rejected_up_limit += 1
            else:
                entry_raw = o
                entry_px = min(o + slip, up[i])
                shares = int(costs.notional / entry_px / 100) * 100
                if shares > 0:
                    pos, entry_minute, entry_idx, forced = True, int(b.minute[i]), i, False
        if pos and (pending_sell or b.minute[i] >= FORCE_EXIT):
            if b.minute[i] >= FORCE_EXIT and not pending_sell:
                forced = True
            if o > down[i] + 1e-9:
                pending_sell = False
                close_trade(i, o, max(o - slip, down[i]), False)
        # 收盘：出信号
        if pos:
            if not same_next[i]:
                pending_sell = False
                close_trade(i, b.close[i], b.close[i], True)
            elif exit_[i] or (stop_px > 0 and b.close[i] < stop_px) or (max_hold > 0 and i - entry_idx + 1 >= max_hold):
                pending_sell = True
        elif eligible[i] and enter[i] and same_next[i] and b.minute[i] <= LAST_SIGNAL:
            pending_buy = True
            stop_px = stop[i] if np.isfinite(stop[i]) else 0.0
    return res
