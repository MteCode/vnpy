"""
日内规则：每条规则对一只 ETF 的整段 5 分钟线给出逐根 K 线的三个数组

- enter[i]：第 i 根 K 线收盘时出现买入信号（下一根开盘买）
- exit[i]：第 i 根收盘时出现卖出信号（下一根开盘卖）
- stop[i]：如果在第 i 根的信号买入，止损价（收盘价跌破就卖）；nan 表示没有止损

所有数组的第 i 个值只用第 i 根及以前的 K 线（截断测试见 test_etf_intraday.py）。
跨日连续计算的指标（均线、通道、缠论）包含前几天的 K 线；当天的量（VWAP、开盘区间）每天重算。
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import polars as pl

from chan import chan_signals


@dataclass
class Bars:
    """一只 ETF 的 5 分钟线（numpy 数组）"""
    day: np.ndarray          # 交易日序号（同一天相同）
    minute: np.ndarray       # bar 结束时刻，从 0 点起的分钟数（09:35 = 575）
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray

    @classmethod
    def from_frame(cls, df: pl.DataFrame) -> "Bars":
        day = df["date"].rank("dense").to_numpy().astype(np.int64)
        minute = (df["datetime"].dt.hour().cast(pl.Int64) * 60 + df["datetime"].dt.minute().cast(pl.Int64)).to_numpy()
        f = lambda c: df[c].cast(pl.Float64).to_numpy()     # noqa: E731
        return cls(day, minute, f("open"), f("high"), f("low"), f("close"), f("volume"), f("amount"))

    def __len__(self) -> int:
        return len(self.close)

    @cached_property
    def new_day(self) -> np.ndarray:
        out = np.ones(len(self), dtype=bool)
        out[1:] = self.day[1:] != self.day[:-1]
        return out

    @cached_property
    def prev_close(self) -> np.ndarray:
        """前一交易日最后一根收盘价（第一天为 nan）"""
        nd = self.new_day
        out = np.full(len(self), np.nan)
        cur = np.nan
        for i in range(len(self)):
            if nd[i] and i > 0:
                cur = self.close[i - 1]
            out[i] = cur
        return out

    def vwap(self) -> np.ndarray:
        """当天到这根为止的成交均价"""
        out = np.empty(len(self))
        amt = vol = 0.0
        nd = self.new_day
        for i in range(len(self)):
            if nd[i]:
                amt = vol = 0.0
            amt += self.amount[i]
            vol += self.volume[i] * 100
            out[i] = amt / vol if vol > 0 else self.close[i]
        return out


Signals = tuple[np.ndarray, np.ndarray, np.ndarray]


def hm(h: int, m: int) -> int:
    return h * 60 + m


def _empty(n: int) -> Signals:
    return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.full(n, np.nan)


def ema(x: np.ndarray, n: int) -> np.ndarray:
    out = np.empty_like(x)
    a = 2.0 / (n + 1)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def baseline(b: Bars) -> Signals:
    """参照：每天 10:00 买、14:50 卖"""
    enter, exit_, stop = _empty(len(b))
    enter[b.minute == hm(10, 0)] = True
    return enter, exit_, stop


def orb(b: Bars, bars_n: int, stop_mode: str) -> Signals:
    """开盘区间突破：开盘后 bars_n 根的最高价被收盘价突破就买（每天只买第一次），跌破区间低点 / 中点止损"""
    enter, exit_, stop = _empty(len(b))
    end = hm(9, 30) + 5 * bars_n
    hi = lo = np.nan
    done = False
    for i in range(len(b)):
        if b.new_day[i]:
            hi, lo, done = -np.inf, np.inf, False
        if b.minute[i] <= end:
            hi, lo = max(hi, b.high[i]), min(lo, b.low[i])
            continue
        if done or not np.isfinite(hi):
            continue
        if b.close[i] > hi:
            enter[i] = True
            stop[i] = lo if stop_mode == "low" else (hi + lo) / 2
            done = True
    return enter, exit_, stop


def momentum(b: Bars, window_end: int, follow: bool, signal_at: int) -> Signals:
    """日内动量：前收到 window_end 的涨跌（跟随：涨了买；反转：跌了买），signal_at 收盘买，14:50 卖"""
    enter, exit_, stop = _empty(len(b))
    pc = b.prev_close
    r = np.nan
    for i in range(len(b)):
        if b.new_day[i]:
            r = np.nan
        if b.minute[i] == window_end and pc[i] > 0:
            r = b.close[i] / pc[i] - 1
        if b.minute[i] == signal_at and np.isfinite(r):
            enter[i] = r > 0 if follow else r < 0
    return enter, exit_, stop


def ema_cross(b: Bars, fast: int, slow: int) -> Signals:
    f, s = ema(b.close, fast), ema(b.close, slow)
    above = f > s
    enter = np.zeros(len(b), dtype=bool)
    enter[1:] = above[1:] & ~above[:-1]
    return enter, ~above, np.full(len(b), np.nan)


def donchian(b: Bars, n: int) -> Signals:
    hh = pl.Series(b.high).rolling_max(n).shift(1).to_numpy()
    ll = pl.Series(b.low).rolling_min(n // 2).shift(1).to_numpy()
    enter = np.nan_to_num(b.close > hh, nan=False).astype(bool)
    exit_ = np.nan_to_num(b.close < ll, nan=False).astype(bool)
    return enter, exit_, np.full(len(b), np.nan)


def vwap_trend(b: Bars) -> Signals:
    """收盘价上穿当天 VWAP、VWAP 比 6 根前高，10:00 以后才买；跌回 VWAP 下方卖"""
    vw = b.vwap()
    enter, exit_, stop = _empty(len(b))
    nd = b.new_day
    bar_no = np.zeros(len(b), dtype=np.int64)
    for i in range(1, len(b)):
        bar_no[i] = 0 if nd[i] else bar_no[i - 1] + 1
    for i in range(1, len(b)):
        if bar_no[i] >= 6 and b.minute[i] >= hm(10, 0):
            enter[i] = b.close[i] > vw[i] and b.close[i - 1] <= vw[i - 1] and vw[i] > vw[i - 6]
    exit_[:] = b.close < vw
    return enter, exit_, stop


def vwap_revert(b: Bars, k: float) -> Signals:
    """收盘价低于当天 VWAP 的 (1 - k)，10:00 以后买；回到 VWAP 卖"""
    vw = b.vwap()
    enter = (b.close < vw * (1 - k)) & (b.minute >= hm(10, 0))
    return enter, b.close >= vw, np.full(len(b), np.nan)


def bollinger_revert(b: Bars, n: int = 20, k: float = 2.0) -> Signals:
    s = pl.Series(b.close)
    ma, sd = s.rolling_mean(n).to_numpy(), s.rolling_std(n).to_numpy()
    enter = np.nan_to_num(b.close < ma - k * sd, nan=False).astype(bool)
    exit_ = np.nan_to_num(b.close >= ma, nan=False).astype(bool)
    return enter, exit_, np.full(len(b), np.nan)


def chan(b: Bars, kinds: str, exit_mode: str) -> Signals:
    """缠论买点 kinds（"1" / "2" / "3" / "123"）买入，跌破买点的底止损；exit_mode：fractal（任一顶分型）/ stroke（向上笔成立）"""
    sig = chan_signals(b.high, b.low, b.close)
    enter = np.zeros(len(b), dtype=bool)
    for k in kinds:
        enter |= {"1": sig.buy1, "2": sig.buy2, "3": sig.buy3}[k]
    exit_ = sig.top_fractal if exit_mode == "fractal" else sig.top_point
    stop = np.where(enter, sig.stop, np.nan)
    return enter, exit_.copy(), stop


@dataclass(frozen=True)
class Rule:
    family: str
    name: str
    fn: Callable[[Bars], Signals]


def all_rules() -> list[Rule]:
    """跑之前定好的全部规则（参照 baseline 不参加挑选）"""
    rules: list[Rule] = [Rule("baseline", "10:00 买 14:50 卖", baseline)]
    for n in (6, 12):
        for mode in ("low", "mid"):
            rules.append(Rule("orb", f"开盘 {n * 5} 分钟区间突破，止损区间{'低点' if mode == 'low' else '中点'}",
                              lambda b, n=n, mode=mode: orb(b, n, mode)))
    for w in (hm(10, 0), hm(10, 30)):
        for follow in (True, False):
            for at in (hm(14, 0), hm(14, 30)):
                rules.append(Rule("momentum", f"前收到 {w // 60}:{w % 60:02d} {'涨了买' if follow else '跌了买'}，{at // 60}:{at % 60:02d} 买",
                                  lambda b, w=w, follow=follow, at=at: momentum(b, w, follow, at)))
    for f, s in ((3, 12), (6, 24), (12, 48)):
        rules.append(Rule("ema", f"EMA{f} 上穿 EMA{s}", lambda b, f=f, s=s: ema_cross(b, f, s)))
    for n in (12, 24, 48):
        rules.append(Rule("donchian", f"突破前 {n} 根最高价，跌破前 {n // 2} 根最低价卖", lambda b, n=n: donchian(b, n)))
    rules.append(Rule("vwap", "上穿 VWAP 且 VWAP 向上", vwap_trend))
    for k in (0.005, 0.01):
        rules.append(Rule("vwap", f"低于 VWAP {k:.1%} 买，回到 VWAP 卖", lambda b, k=k: vwap_revert(b, k)))
    rules.append(Rule("bollinger", "跌破布林下轨（20 根，2 倍）买，回到中轨卖", bollinger_revert))
    for kinds in ("1", "2", "3", "123"):
        for mode in ("fractal", "stroke"):
            label = {"1": "1 买", "2": "2 买", "3": "3 买", "123": "1/2/3 买"}[kinds]
            rules.append(Rule("chan", f"缠论 {label}，{'顶分型' if mode == 'fractal' else '向上笔成立'}卖",
                              lambda b, kinds=kinds, mode=mode: chan(b, kinds, mode)))
    return rules
