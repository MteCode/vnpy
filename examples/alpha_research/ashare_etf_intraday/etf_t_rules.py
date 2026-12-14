"""
底仓做 T 的规则：每条规则给出正 T、倒 T 两组 (开仓, 了结, 止损价) 数组

第 i 个值只用第 i 根及以前的 K 线（截断测试见 test_etf_t.py）。
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from chan import chan_signals
from etf_rules import Bars, Signals, ema, hm

TSignals = tuple[Signals, Signals]


def _nan(n: int) -> np.ndarray:
    return np.full(n, np.nan)


def vwap_band(b: Bars, k: float) -> TSignals:
    """低于当天 VWAP 的 (1 - k) 正 T、高于 (1 + k) 倒 T，10:00 以后才开；回到 VWAP 了结"""
    vw = b.vwap()
    after = b.minute >= hm(10, 0)
    n = len(b)
    long = ((b.close < vw * (1 - k)) & after, b.close >= vw, _nan(n))
    short = ((b.close > vw * (1 + k)) & after, b.close <= vw, _nan(n))
    return long, short


def bollinger_band(b: Bars, n: int = 20, k: float = 2.0) -> TSignals:
    """跌破下轨正 T、涨过上轨倒 T，回到中轨了结（20 根，跨日连续）"""
    s = pl.Series(b.close)
    ma, sd = s.rolling_mean(n).to_numpy(), s.rolling_std(n).to_numpy()
    f = lambda x: np.nan_to_num(x, nan=False).astype(bool)      # noqa: E731
    m = len(b)
    long = (f(b.close < ma - k * sd), f(b.close >= ma), _nan(m))
    short = (f(b.close > ma + k * sd), f(b.close <= ma), _nan(m))
    return long, short


def ema_two(b: Bars, fast: int = 6, slow: int = 24) -> TSignals:
    """EMA 快线上穿慢线正 T、下穿了结；下穿倒 T、上穿了结"""
    above = ema(b.close, fast) > ema(b.close, slow)
    up = np.zeros(len(b), dtype=bool)
    dn = np.zeros(len(b), dtype=bool)
    up[1:] = above[1:] & ~above[:-1]
    dn[1:] = ~above[1:] & above[:-1]
    return (up, ~above, _nan(len(b))), (dn, above.copy(), _nan(len(b)))


def chan_two(b: Bars) -> TSignals:
    """
    缠论任一买点正 T，向上笔成立卖，跌破买点的底止损；
    任一卖点倒 T，向下笔成立买回，涨过卖点的顶止损。
    卖点 = 把价格上下翻过来（高 -> -低，低 -> -高）算出的买点，规则完全对称。
    """
    s = chan_signals(b.high, b.low, b.close)
    m = chan_signals(-b.low, -b.high, -b.close)
    buy = s.buy1 | s.buy2 | s.buy3
    sell = m.buy1 | m.buy2 | m.buy3
    long = (buy, s.top_point.copy(), np.where(buy, s.stop, np.nan))
    short = (sell, m.top_point.copy(), np.where(sell, -m.stop, np.nan))
    return long, short


@dataclass(frozen=True)
class TRule:
    family: str
    name: str
    fn: Callable[[Bars], TSignals]


def all_t_rules() -> list[TRule]:
    """跑之前定好的 5 条规则（模型的 9 种在 etf_t_scan.py）"""
    return [
        TRule("vwap", "偏离 VWAP 0.5% 做 T，回到 VWAP 了结", lambda b: vwap_band(b, 0.005)),
        TRule("vwap", "偏离 VWAP 1% 做 T，回到 VWAP 了结", lambda b: vwap_band(b, 0.01)),
        TRule("bollinger", "布林 20 根 2 倍，出轨做 T，回中轨了结", bollinger_band),
        TRule("ema", "EMA6 / EMA24 交叉做 T", ema_two),
        TRule("chan", "缠论买点正 T、卖点倒 T，笔成立了结", chan_two),
    ]
