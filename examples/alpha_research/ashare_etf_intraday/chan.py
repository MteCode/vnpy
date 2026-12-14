"""
缠论结构（逐根 K 线推进，只用已经走完的 K 线，没有未来函数）

步骤：
1. 包含处理：新 K 线与上一根合并后的 K 线互相包含时合并。方向向上（上一根比再前一根高）取高高、低高，向下取高低、低低
2. 分型：合并后的 K 线 b 比前后两根都高是顶分型、都低是底分型。后一根 c 一出现（第一根不被包含的新 K 线收盘）就确认：
   顶分型之后 c 再被合并只会取更低的高点，底分型之后只会取更高的低点，确认后不会再变
3. 笔：顶底交替，相邻顶底之间至少隔 4 根合并 K 线（中间至少一根独立 K 线），顶要高于底。
   同类分型更极端的，替换上一个端点（笔延伸）
4. 中枢：连续三笔的重叠区间 [ZD, ZG]，ZG = 三笔高点的最小值，ZD = 三笔低点的最大值，ZG > ZD 才算
5. 买点（在底分型成为笔端点、或底端点被更低的底替换的那根 K 线收盘时判断）：
   - 1 买：这一笔向下创新低（低于上一个底），上一个顶也低于再前一个顶，
     且这一笔的 MACD 柱面积（绝对值）小于上一笔向下笔（背驰）
   - 2 买：上一个底端点是 1 买，这个底高于它
   - 3 买：前一笔向上笔离开它之前三笔构成的中枢（高点 > ZG），这一笔回落的低点仍在 ZG 之上
6. 卖出信号：顶分型确认（任意顶分型），顶分型成为笔端点（向上笔成立）

输出逐根 K 线的布尔数组，下标与输入相同。
"""

from dataclasses import dataclass, field

import numpy as np

MIN_GAP: int = 4


@dataclass
class Merged:
    high: float
    low: float
    hi_idx: int         # 最高点所在原始 K 线
    lo_idx: int


@dataclass
class Point:
    kind: str           # "top" / "bottom"
    m_idx: int          # 合并 K 线下标
    price: float
    raw_idx: int        # 极值所在原始 K 线
    buy: str = ""       # 这个底端点触发了哪类买点（"1" / "2" / "3"，可多个）


@dataclass
class ChanSignals:
    top_fractal: np.ndarray
    bottom_fractal: np.ndarray
    top_point: np.ndarray        # 顶分型成为新端点或替换顶端点
    buy1: np.ndarray
    buy2: np.ndarray
    buy3: np.ndarray
    stop: np.ndarray             # 买点对应的底（止损价），没有买点为 nan
    points: list[Point] = field(default_factory=list)


def macd_hist(close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> np.ndarray:
    def ema(x: np.ndarray, n: int) -> np.ndarray:
        out = np.empty_like(x)
        a = 2.0 / (n + 1)
        out[0] = x[0]
        for i in range(1, len(x)):
            out[i] = a * x[i] + (1 - a) * out[i - 1]
        return out
    dif = ema(close, fast) - ema(close, slow)
    return dif - ema(dif, signal)


def _stroke_range(a: Point, b: Point) -> tuple[float, float]:
    return max(a.price, b.price), min(a.price, b.price)


def _pivot(points: list[Point]) -> tuple[float, float] | None:
    """三笔（四个端点）的重叠区间 (ZG, ZD)"""
    ranges = [_stroke_range(points[i], points[i + 1]) for i in range(3)]
    zg = min(r[0] for r in ranges)
    zd = max(r[1] for r in ranges)
    return (zg, zd) if zg > zd else None


def chan_signals(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> ChanSignals:
    n = len(high)
    hist = macd_hist(close)
    csum = np.concatenate([[0.0], np.cumsum(hist)])
    sig = ChanSignals(*(np.zeros(n, dtype=bool) for _ in range(6)), stop=np.full(n, np.nan))
    merged: list[Merged] = []
    points: list[Point] = sig.points

    def area(a: Point, b: Point) -> float:
        lo, hi = sorted((a.raw_idx, b.raw_idx))
        return abs(csum[hi + 1] - csum[lo])

    def check_buy(i: int) -> None:
        p = points[-1]
        kinds = ""
        if len(points) >= 4:
            top, prev_bottom, prev_top = points[-2], points[-3], points[-4]
            if p.price < prev_bottom.price and top.price < prev_top.price and area(top, p) < area(prev_top, prev_bottom):
                kinds += "1"
        if len(points) >= 3 and "1" in points[-3].buy and p.price > points[-3].price:
            kinds += "2"
        if len(points) >= 6:
            zone = _pivot(points[-6:-2])      # 前一笔向上笔之前的三笔
            if zone and points[-2].price > zone[0] and p.price > zone[0]:
                kinds += "3"
        p.buy = kinds
        if kinds:
            sig.buy1[i] |= "1" in kinds
            sig.buy2[i] |= "2" in kinds
            sig.buy3[i] |= "3" in kinds
            sig.stop[i] = p.price

    def on_fractal(f: Point, i: int) -> None:
        if f.kind == "top":
            sig.top_fractal[i] = True
        else:
            sig.bottom_fractal[i] = True
        if not points:
            points.append(f)
            return
        last = points[-1]
        if f.kind == last.kind:
            better = f.price > last.price if f.kind == "top" else f.price < last.price
            if not better:
                return
            points[-1] = f
        else:
            valid = f.price > last.price if f.kind == "top" else f.price < last.price
            if f.m_idx - last.m_idx < MIN_GAP or not valid:
                return
            points.append(f)
        if f.kind == "top":
            sig.top_point[i] = True
        else:
            check_buy(i)

    for i in range(n):
        h, lo = float(high[i]), float(low[i])
        if not merged:
            merged.append(Merged(h, lo, i, i))
            continue
        last = merged[-1]
        if (h <= last.high and lo >= last.low) or (h >= last.high and lo <= last.low):
            up = len(merged) < 2 or last.high > merged[-2].high
            if up:
                if h > last.high:
                    last.hi_idx = i
                if lo > last.low:
                    last.lo_idx = i
                last.high, last.low = max(h, last.high), max(lo, last.low)
            else:
                if h < last.high:
                    last.hi_idx = i
                if lo < last.low:
                    last.lo_idx = i
                last.high, last.low = min(h, last.high), min(lo, last.low)
            continue
        merged.append(Merged(h, lo, i, i))
        if len(merged) < 3:
            continue
        a, b, c = merged[-3], merged[-2], merged[-1]
        k = len(merged) - 2
        if b.high > a.high and b.high > c.high:
            on_fractal(Point("top", k, b.high, b.hi_idx), i)
        elif b.low < a.low and b.low < c.low:
            on_fractal(Point("bottom", k, b.low, b.lo_idx), i)
    return sig
