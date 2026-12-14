"""
底仓做 T 的撮合：正 T（先买后卖）和倒 T（先卖底仓后买回），当天了结

与 etf_engine.simulate 相同的地方：
- 第 i 根收盘出信号，第 i+1 根开盘成交；下一根不在同一天的信号作废
- 先成交的一边吃 slip_ticks 跳，了结的一边也吃 slip_ticks 跳
- 信号 K 线结束时刻 <= LAST_SIGNAL 才开新 T；FORCE_EXIT 那根开盘了结；
  当天最后一根还了结不了的（停牌、涨跌停）按最后一根收盘价记，stuck = True
- 每次做 T 固定金额 notional，100 份一手；佣金双边，最低 min_commission；收益率按先成交那一边的金额算

另外：
- 正 T 先买：开盘在涨停价买不到；了结卖出：开盘在跌停价卖不掉
- 倒 T 先卖：开盘在跌停价卖不掉；了结买回：开盘在涨停价买不回
- T+1：每做一次 T 都要卖一次昨天以前的底仓，每只每天最多 max_trips 次（底仓 = max_trips × 每次数量）
- 持仓时收到反方向的开仓信号：下一根开盘先了结，再按反方向开（算一次新的 T）
- 止损：正 T 收盘跌破止损价、倒 T 收盘涨过止损价，下一根开盘了结
"""

from dataclasses import dataclass, field

import numpy as np

from etf_engine import FORCE_EXIT, LAST_SIGNAL, TICK, Costs
from etf_rules import Bars, Signals


@dataclass
class TTrade:
    day: int
    side: int             # +1 正 T，-1 倒 T
    entry_minute: int
    exit_minute: int
    entry_px: float
    exit_px: float
    shares: int
    gross: float          # 不扣滑点和佣金：side × (了结开盘价 / 开仓开盘价 - 1)
    net: float
    forced: bool
    stuck: bool


@dataclass
class TResult:
    trades: list[TTrade] = field(default_factory=list)
    rejected: int = 0           # 开仓那根开盘在涨停（正 T）/ 跌停（倒 T）
    capped: int = 0             # 当天次数用完，没开的信号


def simulate_t(b: Bars, long: Signals, short: Signals, eligible: np.ndarray, up: np.ndarray, down: np.ndarray,
               costs: Costs, max_hold: int = 0, max_trips: int = 2) -> TResult:
    """long / short：正 T、倒 T 各自的 (开仓, 了结, 止损价) 数组"""
    n = len(b)
    res = TResult()
    slip = costs.slip_ticks * TICK
    same_next = np.zeros(n, dtype=bool)
    same_next[:-1] = b.day[1:] == b.day[:-1]
    eps = 1e-9

    pos = 0                 # 当前持有：+1 正 T，-1 倒 T，0 没有
    pending_open = 0
    pending_stop = 0.0
    pending_close = False
    trips = 0
    entry_raw = entry_px = stop_px = 0.0
    shares = entry_idx = entry_minute = 0
    forced = False

    def fee(amount: float) -> float:
        return max(amount * costs.commission, costs.min_commission)

    def close_trade(i: int, raw: float, px: float, stuck: bool) -> None:
        nonlocal pos
        amt_in, amt_out = entry_px * shares, px * shares
        pnl = pos * (amt_out - amt_in) - fee(amt_in) - fee(amt_out)
        res.trades.append(TTrade(int(b.day[i]), pos, entry_minute, int(b.minute[i]), entry_px, px, shares,
                                 pos * (raw / entry_raw - 1), pnl / amt_in, forced, stuck))
        pos = 0

    for i in range(n):
        o = b.open[i]
        if b.new_day[i]:
            trips = 0
        # 开盘：先了结，再开新的
        if pos != 0 and (pending_close or b.minute[i] >= FORCE_EXIT):
            if b.minute[i] >= FORCE_EXIT and not pending_close:
                forced = True
            can = o > down[i] + eps if pos > 0 else o < up[i] - eps
            if can:
                pending_close = False
                px = max(o - slip, down[i]) if pos > 0 else min(o + slip, up[i])
                close_trade(i, o, px, False)
        if pending_open != 0:
            side, pending_open = pending_open, 0
            blocked = o >= up[i] - eps if side > 0 else o <= down[i] + eps
            if pos != 0 or blocked:
                res.rejected += int(blocked)
            else:
                entry_raw = o
                entry_px = min(o + slip, up[i]) if side > 0 else max(o - slip, down[i])
                shares = int(costs.notional / entry_px / 100) * 100
                if shares > 0:
                    pos, entry_idx, entry_minute, forced = side, i, int(b.minute[i]), False
                    stop_px = pending_stop
                    trips += 1
        # 收盘：出信号
        if pos != 0:
            if not same_next[i]:
                pending_close = False
                close_trade(i, b.close[i], b.close[i], True)
                continue
            _, ex, _ = long if pos > 0 else short
            stopped = stop_px > 0 and (b.close[i] < stop_px if pos > 0 else b.close[i] > stop_px)
            if ex[i] or stopped or (max_hold > 0 and i - entry_idx + 1 >= max_hold):
                pending_close = True
        can_open = eligible[i] and same_next[i] and b.minute[i] <= LAST_SIGNAL
        want = 0
        if long[0][i] and not short[0][i]:
            want = 1
        elif short[0][i] and not long[0][i]:
            want = -1
        if can_open and want != 0 and (pos == 0 or (pending_close and want == -pos)):
            if trips >= max_trips:
                res.capped += 1
            else:
                pending_open = want
                stop = (long if want > 0 else short)[2][i]
                pending_stop = stop if np.isfinite(stop) else 0.0
    return res
