"""
因子库：Alpha101 / 动量 / 风险 / 反转 / 流动性 / 市值（量价部分，117 个）

矩阵算子复用 factor_mining.py（日期 × 股票，时间在第 0 维）。每个因子在剔除
ST（按时点）、科创板、北交所后的股票池上算三段 RankIC：

    挖掘 2016-2020    验证 2021-2022    测试 2023-2026-10

标签与挖掘一致：t+1 开盘买、t+6 开盘卖的收益。通过验证（方向一致、
|验证IC| ≥ 0.5|挖掘IC|、|验证t| > 3）的因子才存成信号拿去回测。

价格的口径（最容易错的地方）
--------------------------
Qlib 里是后复权价。凡是比较"价格水平"的（截面排名价格、价格差、均线、
log 价格……），后复权价会让历史上送转多的股票价格虚高，截面上没有可比性。
这里的做法：在后复权序列上做时间序列运算（没有除权跳空），需要价格水平时
用当天的复权因子换回当天的真实价格（lvl）——等价于"截至当天的前复权价"，
不用到未来的分红信息。成交量同理（vlvl，换回当天的真实股数）。

定义里的笔误与歧义，处理方式写在各因子旁边；主要有：
- 流动性类窗口写成 w=121/221/321/621/1221/2421，按因子名理解为 1/2/3/6/12/24 个月 × 21 天
- alpha101_19 的后半段混进了别的公式，按世坤原文实现
- small_cap_reversal_21d 的"选市值最小的股票"取流通市值最小的 30%

用法：
    python factor_library.py                       # 全部量价因子算 IC，出报告
    python factor_library.py --only alpha101_1 rsi
"""

import argparse
import json
import sys
import time
import warnings
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import bottleneck as bn
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from factor_mining import (                                           # noqa: E402
    SPLITS, cs_rank, daily_rank_ic, ic_stats, lead, neutralize, shift, ts_corr,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ----------------------------------------------------------------------
# 额外的矩阵算子
# ----------------------------------------------------------------------
def mc(w: int) -> int:
    return max(w // 2, 2)


def ts_mean(x: np.ndarray, w: int) -> np.ndarray:
    return bn.move_mean(x, w, axis=0, min_count=mc(w))


def ts_sum(x: np.ndarray, w: int) -> np.ndarray:
    return bn.move_sum(x, w, axis=0, min_count=mc(w))


def ts_std(x: np.ndarray, w: int) -> np.ndarray:
    return bn.move_std(x, w, axis=0, min_count=mc(w), ddof=1)


def ts_max(x: np.ndarray, w: int) -> np.ndarray:
    return bn.move_max(x, w, axis=0, min_count=mc(w))


def ts_min(x: np.ndarray, w: int) -> np.ndarray:
    return bn.move_min(x, w, axis=0, min_count=mc(w))


def ts_rank(x: np.ndarray, w: int) -> np.ndarray:
    """窗口内当前值的排名，归一到 [-1, 1]"""
    return bn.move_rank(x, w, axis=0, min_count=mc(w))


def ts_argmax(x: np.ndarray, w: int) -> np.ndarray:
    """窗口内最大值出现的位置，0 = 最早一天，w-1 = 当天（世坤口径）"""
    return (w - 1) - bn.move_argmax(x, w, axis=0, min_count=mc(w))


def delta(x: np.ndarray, n: int) -> np.ndarray:
    return x - shift(x, n)


def ts_cov(a: np.ndarray, b: np.ndarray, w: int) -> np.ndarray:
    """滚动协方差，只用两边都有值的日子"""
    gap: np.ndarray = np.isnan(a) | np.isnan(b)
    a, b = np.where(gap, np.nan, a), np.where(gap, np.nan, b)
    m: int = mc(w)
    n: np.ndarray = bn.move_sum((~gap).astype(np.float64), w, axis=0, min_count=1)
    cov = bn.move_mean(a * b, w, axis=0, min_count=m) - bn.move_mean(a, w, axis=0, min_count=m) * \
        bn.move_mean(b, w, axis=0, min_count=m)
    return cov * n / np.maximum(n - 1, 1)


def decay_linear(x: np.ndarray, w: int) -> np.ndarray:
    """线性衰减加权均值，当天权重 w、最早一天权重 1；缺失值不计入、权重重新归一"""
    num: np.ndarray = np.zeros_like(x, dtype=np.float64)
    den: np.ndarray = np.zeros_like(x, dtype=np.float64)
    for k in range(w):
        s: np.ndarray = x if k == 0 else shift(x, k)      # shift(x, 0) 返回全空，不是原值
        ok: np.ndarray = ~np.isnan(s)
        num += np.where(ok, s, 0) * (w - k)
        den += ok * (w - k)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def signed_power(x: np.ndarray, p: float) -> np.ndarray:
    return np.sign(x) * np.abs(x) ** p


def ema(x: np.ndarray, span: float | None = None, alpha: float | None = None) -> np.ndarray:
    return pd.DataFrame(x).ewm(span=span, alpha=alpha, adjust=False).mean().to_numpy()


def safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out: np.ndarray = a / np.where(np.abs(b) > 1e-12, b, np.nan)
    out[~np.isfinite(out)] = np.nan
    return out


def roll_reg(y: np.ndarray, x: np.ndarray, w: int) -> dict[str, np.ndarray]:
    """
    逐只股票滚动一元回归 y = alpha + beta·x + e

    x 可以是一列（指数，按日期）也可以是同形矩阵；两边缺失对齐后再算。
    返回 alpha、beta、残差标准差 sigma（总体口径）。
    """
    if x.ndim == 1:
        x = np.broadcast_to(x[:, None], y.shape)
    gap: np.ndarray = np.isnan(y) | np.isnan(x)
    y, x = np.where(gap, np.nan, y), np.where(gap, np.nan, x)
    m: int = mc(w)
    my, mx = bn.move_mean(y, w, axis=0, min_count=m), bn.move_mean(x, w, axis=0, min_count=m)
    cov: np.ndarray = bn.move_mean(x * y, w, axis=0, min_count=m) - mx * my
    varx: np.ndarray = bn.move_mean(x * x, w, axis=0, min_count=m) - mx * mx
    vary: np.ndarray = bn.move_mean(y * y, w, axis=0, min_count=m) - my * my
    beta: np.ndarray = safe_div(cov, varx)
    return {"alpha": my - beta * mx, "beta": beta, "sigma": np.sqrt(np.maximum(vary - beta * cov, 0))}


def consecutive(cond: np.ndarray) -> np.ndarray:
    """截至每天，条件连续成立的天数"""
    out: np.ndarray = np.zeros(cond.shape, dtype=np.float64)
    run: np.ndarray = np.zeros(cond.shape[1])
    for t in range(cond.shape[0]):
        run = np.where(cond[t], run + 1, 0)
        out[t] = run
    return out


def cs_resid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """逐日截面回归 y = a + b·x，取残差"""
    gap: np.ndarray = np.isnan(y) | np.isnan(x)
    y, x = np.where(gap, np.nan, y), np.where(gap, np.nan, x)
    ym, xm = y - np.nanmean(y, axis=1, keepdims=True), x - np.nanmean(x, axis=1, keepdims=True)
    b: np.ndarray = np.nansum(xm * ym, axis=1, keepdims=True) / np.nansum(xm ** 2, axis=1, keepdims=True)
    return ym - b * xm


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
class Panel:
    """
    日期 × 股票的数据面板

    价格为后复权（o h l c vw），v 为复权成交量（股数 ÷ 复权因子，价×量 = 成交额），
    f 为复权因子。lvl / vlvl 把后复权量换回当天的真实价格 / 股数水平。
    """

    def __init__(self, data: dict[str, np.ndarray], dates: list[str], symbols: list[str],
                 basic: dict[str, np.ndarray], index: dict[str, np.ndarray]) -> None:
        self.dates, self.symbols = dates, symbols
        self.o, self.h, self.l, self.c = (data[k].astype(np.float64) for k in ("open", "high", "low", "close"))
        self.vw, self.v, self.f = (data[k].astype(np.float64) for k in ("vwap", "volume", "factor"))
        self.basic, self.index = basic, index
        with np.errstate(invalid="ignore", divide="ignore"):
            self.ret: np.ndarray = self.c / shift(self.c, 1) - 1
            self.amount: np.ndarray = self.vw * self.v
        self.ret[~np.isfinite(self.ret)] = np.nan
        self._cache: dict[str, np.ndarray] = {}

    def lvl(self, x: np.ndarray) -> np.ndarray:
        """后复权的价格量（1 次齐次）换回当天的真实价格水平"""
        return x / self.f

    def vlvl(self, x: np.ndarray) -> np.ndarray:
        """复权成交量换回当天的真实股数"""
        return x * self.f

    @property
    def adv20(self) -> np.ndarray:
        if "adv20" not in self._cache:
            self._cache["adv20"] = ts_mean(self.v, 20)
        return self._cache["adv20"]

    @property
    def turn(self) -> np.ndarray:
        """日换手率（成交量 / 流通股本），tushare turnover_rate 为百分数"""
        return self.basic["turnover_rate"] / 100


def qlib_symbol_to_ts(s: str) -> str:
    return f"{s[2:]}.{s[:2]}"


def load_panel(qlib_data: str, cache: Path) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    """Qlib 日线（ashare_nost：已剔除科创板、北交所，ST 期间为空）"""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files if k not in ("dates", "symbols")}, list(z["dates"]), list(z["symbols"])

    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=qlib_data, region=REG_CN, kernels=4)
    fields: list[str] = ["$open", "$high", "$low", "$close", "$vwap", "$volume", "$factor"]
    df = D.features(D.instruments("ashare_nost"), fields, start_time="2010-01-01", end_time="2030-12-31")
    df.columns = [f[1:] for f in fields]

    data: dict[str, np.ndarray] = {}
    wide = None
    for col in df.columns:
        wide = df[col].unstack(level="instrument").sort_index()
        data[col] = wide.to_numpy(dtype=np.float32)
    dates: list[str] = [d.strftime("%Y-%m-%d") for d in wide.index]
    symbols: list[str] = list(wide.columns)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, dates=np.array(dates), symbols=np.array(symbols), **data)
    return data, dates, symbols


def load_basic(tushare_dir: Path, dates: list[str], symbols: list[str], cache: Path) -> dict[str, np.ndarray]:
    """tushare 每日指标对齐到面板：换手率、总股本/流通股本（万股）、总市值/流通市值（万元）"""
    cols: list[str] = ["turnover_rate", "turnover_rate_f", "total_share", "float_share", "total_mv", "circ_mv"]
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}

    files: list[Path] = sorted((tushare_dir / "daily_basic").rglob("*.parquet"))
    frames: list[pl.DataFrame] = []
    for p in files:
        d: pl.DataFrame = pl.read_parquet(p)
        if d.height:
            frames.append(d.select(["ts_code", "trade_date", *[pl.col(c).cast(pl.Float64) for c in cols]]))
    raw: pl.DataFrame = pl.concat(frames)

    d_idx: dict[str, int] = {d.replace("-", ""): i for i, d in enumerate(dates)}
    s_idx: dict[str, int] = {qlib_symbol_to_ts(s): j for j, s in enumerate(symbols)}
    raw = raw.with_columns(
        pl.col("trade_date").replace_strict(d_idx, default=None).alias("i"),
        pl.col("ts_code").replace_strict(s_idx, default=None).alias("j"),
    ).drop_nulls(["i", "j"])

    out: dict[str, np.ndarray] = {}
    ii, jj = raw["i"].to_numpy(), raw["j"].to_numpy()
    for c in cols:
        m: np.ndarray = np.full((len(dates), len(symbols)), np.nan)
        m[ii, jj] = raw[c].to_numpy()
        out[c] = m
    np.savez(cache, **out)
    return out


def load_index(dates: list[str], cache: Path) -> dict[str, np.ndarray]:
    """沪深300、上证指数的日收益与成交量，按面板日期对齐"""
    if not cache.exists():
        import tushare as ts
        pro = ts.pro_api()
        frames: list[pd.DataFrame] = []
        for code in ("000300.SH", "000001.SH"):
            for y in range(2005, datetime.now().year + 1):
                frames.append(pro.index_daily(ts_code=code, start_date=f"{y}0101", end_date=f"{y}1231"))
                time.sleep(0.4)
        pl.from_pandas(pd.concat(frames, ignore_index=True)).write_parquet(cache)

    df: pl.DataFrame = pl.read_parquet(cache)
    out: dict[str, np.ndarray] = {}
    for code, tag in (("000300.SH", "000300"), ("000001.SH", "000001")):
        s: pl.DataFrame = df.filter(pl.col("ts_code") == code).sort("trade_date")
        close: dict[str, float] = dict(zip(s["trade_date"], s["close"], strict=True))
        vol: dict[str, float] = dict(zip(s["trade_date"], s["vol"], strict=True))
        c: np.ndarray = np.array([close.get(d.replace("-", ""), np.nan) for d in dates])
        out[f"ret_{tag}"] = c / np.concatenate([[np.nan], c[:-1]]) - 1
        out[f"vol_{tag}"] = np.array([vol.get(d.replace("-", ""), np.nan) for d in dates])
    return out


# ----------------------------------------------------------------------
# 因子定义
# ----------------------------------------------------------------------
FACTORS: dict[str, tuple[str, Callable[[Panel], np.ndarray]]] = {}


def factor(name: str, category: str):
    def wrap(fn: Callable[[Panel], np.ndarray]) -> Callable[[Panel], np.ndarray]:
        FACTORS[name] = (category, fn)
        return fn
    return wrap


R = cs_rank


# ---------------- Alpha101 ----------------
@factor("alpha101_1", "alpha101")
def _a1(p: Panel) -> np.ndarray:
    x = np.where(p.ret < 0, ts_std(p.ret, 20), p.c)
    return R(ts_argmax(signed_power(x, 2), 5)) - 0.5


@factor("alpha101_2", "alpha101")
def _a2(p: Panel) -> np.ndarray:
    return -ts_corr(R(delta(np.log(p.v), 2)), R(safe_div(p.c - p.o, p.o)), 6)


@factor("alpha101_3", "alpha101")
def _a3(p: Panel) -> np.ndarray:
    return -ts_corr(R(p.lvl(p.o)), R(p.vlvl(p.v)), 10)


@factor("alpha101_4", "alpha101")
def _a4(p: Panel) -> np.ndarray:
    return -ts_rank(R(p.lvl(p.l)), 9)


@factor("alpha101_5", "alpha101")
def _a5(p: Panel) -> np.ndarray:
    return R(p.lvl(p.o - ts_mean(p.vw, 10))) * (-np.abs(R(p.lvl(p.c - p.vw))))


@factor("alpha101_6", "alpha101")
def _a6(p: Panel) -> np.ndarray:
    return -ts_corr(p.o, p.v, 10)


@factor("alpha101_7", "alpha101")
def _a7(p: Panel) -> np.ndarray:
    d7 = delta(p.c, 7)
    out = np.where(p.adv20 < p.v, -ts_rank(np.abs(d7), 60) * np.sign(d7), -1.0)
    return np.where(np.isnan(p.adv20) | np.isnan(d7), np.nan, out)


@factor("alpha101_8", "alpha101")
def _a8(p: Panel) -> np.ndarray:
    x = ts_sum(p.o, 5) * ts_sum(p.ret, 5)
    return -R(p.lvl(x - shift(x, 10)))


def _a9_core(p: Panel, w: int) -> np.ndarray:
    d1 = delta(p.c, 1)
    out = np.where(ts_min(d1, w) > 0, d1, np.where(ts_max(d1, w) < 0, d1, -d1))
    return p.lvl(np.where(np.isnan(d1), np.nan, out))


@factor("alpha101_9", "alpha101")
def _a9(p: Panel) -> np.ndarray:
    return _a9_core(p, 5)


@factor("alpha101_10", "alpha101")
def _a10(p: Panel) -> np.ndarray:
    return R(_a9_core(p, 4))


@factor("alpha101_11", "alpha101")
def _a11(p: Panel) -> np.ndarray:
    d = p.lvl(p.vw - p.c)
    return (R(ts_max(d, 3)) + R(ts_min(d, 3))) * R(p.vlvl(delta(p.v, 3)))


@factor("alpha101_12", "alpha101")
def _a12(p: Panel) -> np.ndarray:
    return np.sign(delta(p.v, 1)) * (-p.lvl(delta(p.c, 1)))


@factor("alpha101_13", "alpha101")
def _a13(p: Panel) -> np.ndarray:
    return -R(ts_cov(R(p.lvl(p.c)), R(p.vlvl(p.v)), 5))


@factor("alpha101_14", "alpha101")
def _a14(p: Panel) -> np.ndarray:
    return -R(delta(p.ret, 3)) * ts_corr(p.o, p.v, 10)


@factor("alpha101_15", "alpha101")
def _a15(p: Panel) -> np.ndarray:
    return -ts_sum(R(ts_corr(R(p.lvl(p.h)), R(p.vlvl(p.v)), 3)), 3)


@factor("alpha101_16", "alpha101")
def _a16(p: Panel) -> np.ndarray:
    return -R(ts_cov(R(p.lvl(p.h)), R(p.vlvl(p.v)), 5))


@factor("alpha101_17", "alpha101")
def _a17(p: Panel) -> np.ndarray:
    return (-R(ts_rank(p.c, 10))) * R(p.lvl(delta(delta(p.c, 1), 1))) * R(ts_rank(safe_div(p.v, p.adv20), 5))


@factor("alpha101_18", "alpha101")
def _a18(p: Panel) -> np.ndarray:
    return -R(p.lvl(ts_std(np.abs(p.c - p.o), 5) + (p.c - p.o)) + ts_corr(p.c, p.o, 10))


@factor("alpha101_19", "alpha101")
def _a19(p: Panel) -> np.ndarray:
    # 按世坤原文：给出的定义后半段混进了别的公式
    return (-np.sign((p.c - shift(p.c, 7)) + delta(p.c, 7))) * (1 + R(1 + ts_sum(p.ret, 250)))


@factor("alpha101_20", "alpha101")
def _a20(p: Panel) -> np.ndarray:
    return (-R(p.lvl(p.o - shift(p.h, 1)))) * R(p.lvl(p.o - shift(p.c, 1))) * R(p.lvl(p.o - shift(p.l, 1)))


@factor("alpha101_22", "alpha101")
def _a22(p: Panel) -> np.ndarray:
    return -delta(ts_corr(p.h, p.v, 5), 5) * R(p.lvl(ts_std(p.c, 20)))


@factor("alpha101_23", "alpha101")
def _a23(p: Panel) -> np.ndarray:
    out = np.where(ts_mean(p.h, 20) < p.h, -p.lvl(delta(p.h, 2)), 0.0)
    return np.where(np.isnan(p.h), np.nan, out)


@factor("alpha101_25", "alpha101")
def _a25(p: Panel) -> np.ndarray:
    return R(-p.ret * p.vlvl(p.adv20) * p.lvl(p.vw) * p.lvl(p.h - p.c))


@factor("alpha101_33", "alpha101")
def _a33(p: Panel) -> np.ndarray:
    return R(-(1 - safe_div(p.o, p.c)))


@factor("alpha101_34", "alpha101")
def _a34(p: Panel) -> np.ndarray:
    return R(1 - R(safe_div(ts_std(p.ret, 2), ts_std(p.ret, 5))) + 1 - R(p.lvl(delta(p.c, 1))))


@factor("alpha101_41", "alpha101")
def _a41(p: Panel) -> np.ndarray:
    return p.lvl(np.sqrt(p.h * p.l) - p.vw)


@factor("alpha101_52", "alpha101")
def _a52(p: Panel) -> np.ndarray:
    m5 = ts_min(p.l, 5)
    return (p.lvl(-m5 + shift(m5, 5)) * R((ts_sum(p.ret, 240) - ts_sum(p.ret, 20)) / 220)) * ts_rank(p.v, 5)


@factor("alpha101_53", "alpha101")
def _a53(p: Panel) -> np.ndarray:
    return -delta(safe_div((p.c - p.l) - (p.h - p.c), p.c - p.l), 9)


@factor("alpha101_54", "alpha101")
def _a54(p: Panel) -> np.ndarray:
    return safe_div(-(p.l - p.c) * p.o ** 5, (p.l - p.h) * p.c ** 5)


@factor("alpha101_57", "alpha101")
def _a57(p: Panel) -> np.ndarray:
    return -safe_div(p.lvl(p.c - p.vw), decay_linear(R(ts_argmax(p.c, 30)), 2))


@factor("alpha101_101", "alpha101")
def _a101(p: Panel) -> np.ndarray:
    return safe_div(p.lvl(p.c - p.o), p.lvl(p.h - p.l) + 0.001)


# ---------------- 动量 ----------------
def ret_n(p: Panel, n: int) -> np.ndarray:
    return p.c / shift(p.c, n) - 1


for _n in (5, 21, 42, 63, 126, 252):
    factor(f"return_{_n}d", "momentum")(lambda p, n=_n: ret_n(p, n))


@factor("ma_20d", "momentum")
def _ma20(p: Panel) -> np.ndarray:
    return p.lvl(ts_mean(p.c, 20))


@factor("price_position_ir_60d", "momentum")
def _ppir(p: Panel) -> np.ndarray:
    r = safe_div(p.c - p.o, p.h - p.l)
    return safe_div(ts_mean(r, 60), ts_std(r, 60))


for _w, _tag in ((125, "000300"), (250, "000300"), (500, "000300"), (1000, "000300"),
                 (528, "000001"), (792, "000001"), (1320, "000001")):
    factor(f"alpha_{_w}d_{_tag}", "momentum")(
        lambda p, w=_w, tag=_tag: roll_reg(p.ret, p.index[f"ret_{tag}"], w)["alpha"])


@factor("rsrs", "momentum")
def _rsrs(p: Panel) -> np.ndarray:
    slope = roll_reg(p.l, p.h, 18)["beta"]
    return safe_div(slope - ts_mean(slope, 200), ts_std(slope, 200))


def _macd_parts(p: Panel) -> tuple[np.ndarray, np.ndarray]:
    dif = ema(p.c, span=12) - ema(p.c, span=26)
    return dif, ema(dif, span=9)


@factor("MACD", "momentum")
def _macd(p: Panel) -> np.ndarray:
    dif, dea = _macd_parts(p)
    return p.lvl(2 * (dif - dea))


@factor("dif", "momentum")
def _dif(p: Panel) -> np.ndarray:
    return p.lvl(_macd_parts(p)[0])


@factor("dea", "momentum")
def _dea(p: Panel) -> np.ndarray:
    return p.lvl(_macd_parts(p)[1])


@factor("days_down_up", "momentum")
def _ddu(p: Panel) -> np.ndarray:
    up, down = consecutive(p.ret > 0), consecutive(p.ret < 0)
    return np.where(np.isnan(p.ret), np.nan, np.abs(up - down - 1))


# ---------------- 风险 ----------------
@factor("days_beyond_upper_lower_21d", "risk")
def _dbul(p: Panel) -> np.ndarray:
    z = safe_div(p.c - ts_mean(p.c, 21), ts_std(p.c, 21))
    up = np.where(np.isnan(z), np.nan, (z > 1) * 1.0)
    lo = np.where(np.isnan(z), np.nan, (z < -1) * 1.0)
    return ts_sum(up, 21) - ts_sum(lo, 21)


for _n in (21, 42, 63, 126, 252):
    factor(f"return_std_{_n}d", "risk")(lambda p, n=_n: ts_std(p.ret, n))
    # 净值曲线的高低比：后复权收盘价与累计净值成正比，直接用它
    factor(f"high_low_{_n}d", "risk")(lambda p, n=_n: safe_div(ts_max(p.c, n), ts_min(p.c, n)))

factor("sharpe_60d", "risk")(lambda p: safe_div(ts_mean(p.ret, 60), ts_std(p.ret, 60)))
factor("sharpe_750d", "risk")(lambda p: safe_div(ts_mean(p.ret, 750), ts_std(p.ret, 750)))
factor("adjusted_sharpe_750d", "risk")(lambda p: safe_div(ts_mean(p.ret, 750), ts_std(p.ret, 750) ** 4))

for _w, _tag in ((60, "000300"), (125, "000300"), (250, "000300"), (500, "000300"), (1000, "000300"),
                 (1320, "000001")):
    factor(f"beta_{_w}d_{_tag}", "risk")(
        lambda p, w=_w, tag=_tag: roll_reg(p.ret, p.index[f"ret_{tag}"], w)["beta"])

for _tag in ("000001", "000300"):
    factor(f"sigma_1320d_{_tag}", "risk")(
        lambda p, tag=_tag: roll_reg(p.ret, p.index[f"ret_{tag}"], 1320)["sigma"])


@factor("beta_consistency_1320d_000300", "risk")
def _bc(p: Panel) -> np.ndarray:
    # 窗口内 beta 是常数，StdDev(beta × 残差) = |beta| × 残差标准差
    r = roll_reg(p.ret, p.index["ret_000300"], 1320)
    return np.abs(r["beta"]) * r["sigma"]


def vol_momentum(v: np.ndarray) -> np.ndarray:
    s = bn.move_sum(v, 5, axis=0, min_count=5)
    return safe_div(s - shift(s, 1), shift(s, 1))


@factor("volume_beta_120d_000300", "risk")
def _vb(p: Panel) -> np.ndarray:
    return roll_reg(vol_momentum(p.v), vol_momentum(p.index["vol_000300"][:, None])[:, 0], 120)["beta"]


@factor("log_price", "risk")
def _lp(p: Panel) -> np.ndarray:
    return np.log(p.lvl(p.c))


# ---------------- 反转 ----------------
@factor("small_cap_reversal_21d", "reversal")
def _scr(p: Panel) -> np.ndarray:
    # "选市值最小的股票"：取当天流通市值最小的 30%，其余为空
    mv = p.basic["circ_mv"]
    small = cs_rank(mv) <= 0.3
    rev = np.where(small, -ret_n(p, 21), np.nan)
    r = cs_rank(rev) + 1e-9
    return r / np.nansum(r, axis=1, keepdims=True)


@factor("rsi", "reversal")
def _rsi(p: Panel) -> np.ndarray:
    d = delta(p.c, 1)
    gain, loss = ema(np.maximum(d, 0), alpha=1 / 14), ema(np.maximum(-d, 0), alpha=1 / 14)
    out = 100 - 100 / (1 + safe_div(gain, loss))
    return np.where(np.isnan(d), np.nan, out)


@factor("price_dist", "reversal")
def _pd(p: Panel) -> np.ndarray:
    raw = p.lvl(p.c)
    scaled = np.where(raw < 10, raw, np.where(raw < 100, raw / 10, raw / 100))
    return np.floor(scaled) + 1 - scaled


# ---------------- 流动性 ----------------
for _n in (5, 10, 20, 21, 42, 63, 126, 252):
    factor(f"avg_turnover_{_n}d", "liquidity")(lambda p, n=_n: ts_mean(p.turn, n))
for _n in (21, 42, 63, 126, 252):
    factor(f"std_turnover_{_n}d", "liquidity")(lambda p, n=_n: ts_std(p.turn, n))
for _s in (21, 42, 63, 126):
    for _l in (252, 504):
        factor(f"bias_turn_{_s}d_{_l}d", "liquidity")(
            lambda p, s=_s, lo=_l: safe_div(ts_mean(p.turn, s), ts_mean(p.turn, lo)) - 1)
        factor(f"bias_std_turn_{_s}d_{_l}d", "liquidity")(
            lambda p, s=_s, lo=_l: safe_div(ts_std(p.turn, s), ts_std(p.turn, lo)) - 1)

factor("amount_ma_20d", "liquidity")(lambda p: ts_mean(p.amount, 20))
factor("sum_abs_rtn_amount_20d", "liquidity")(lambda p: safe_div(ts_sum(np.abs(p.ret), 20), ts_sum(p.amount, 20)))


def vol_cap_ratio(p: Panel) -> np.ndarray:
    """成交量（股）/ 流通市值（元），按定义原样实现"""
    return safe_div(p.vlvl(p.v), p.basic["circ_mv"] * 1e4)


factor("turnover_ma_20d", "liquidity")(lambda p: -ts_mean(vol_cap_ratio(p), 20))
factor("turnover_ma_20d_120d", "liquidity")(
    lambda p: -safe_div(ts_mean(vol_cap_ratio(p), 20), ts_mean(vol_cap_ratio(p), 120)))

for _tag in ("000001", "000300"):
    factor(f"volume_alpha_300d_{_tag}", "liquidity")(
        lambda p, tag=_tag: roll_reg(vol_momentum(p.v), vol_momentum(p.index[f"vol_{tag}"][:, None])[:, 0],
                                     300)["alpha"])


# ---------------- 市值 ----------------
factor("float_size", "size")(lambda p: -np.log(p.basic["circ_mv"] * 1e4 / 1e6))
factor("size", "size")(lambda p: -np.log(p.basic["total_mv"] * 1e4 / 1e6))


@factor("nl_size", "size")
def _nls(p: Panel) -> np.ndarray:
    s = -np.log(p.basic["total_mv"] * 1e4 / 1e6)
    return cs_resid(s ** 3, s)


# ----------------------------------------------------------------------
# 评估
# ----------------------------------------------------------------------
def top_excess(f: np.ndarray, label: np.ndarray, rows: np.ndarray, mask: np.ndarray, k: int,
               bottom: bool = False) -> float:
    """
    每天买因子排名前 k 只（bottom=True 时为最后 k 只）、持有 5 天，相对可买股票平均的超额，逐日平均（%）

    IC 衡量的是全部股票的排序，而只做多的策略只用到最前面几只。两者可以完全背离：
    IC 可能大半来自"把最差的排到最后"，排在最前的却是一堆波动最大的票。
    这个指标直接看策略真正会买的那一头。mask 为当天可买的股票（流动性够、次日不是一字涨停）。
    """
    out: list[float] = []
    for t in rows:
        ok: np.ndarray = mask[t] & ~np.isnan(f[t]) & ~np.isnan(label[t])
        if ok.sum() < 200:
            continue
        v, y = f[t][ok], label[t][ok]
        pick: np.ndarray = np.argpartition(v, k)[:k] if bottom else np.argpartition(-v, k)[:k]
        out.append(float(y[pick].mean() - y.mean()))
    return float(np.mean(out)) * 100 if out else np.nan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="因子库：量价因子三段 IC")
    parser.add_argument("--qlib-data", default="D:/WorkSpace/alpha_lab/qlib_cn_v2")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--save-signals", action="store_true", help="通过验证的因子存成信号（验证期+测试期）")
    parser.add_argument("--fin", action="store_true", help="同时评估 85 个财务因子（fin_factors.py）")
    parser.add_argument("--fin-only", action="store_true", help="只评估财务因子（量价因子已经算过时用）")
    parser.add_argument("--mined", action="store_true", help="同时评估 mining/mined_factors.json 里挖掘出的因子")
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def main() -> None:
    args: argparse.Namespace = parse_args()
    out_dir: Path = Path(args.lab) / "factor_lib"
    out_dir.mkdir(parents=True, exist_ok=True)

    log("载入面板")
    data, dates, symbols = load_panel(args.qlib_data, out_dir / "panel.npz")
    basic = load_basic(Path(args.tushare), dates, symbols, out_dir / "basic.npz")
    index = load_index(dates, out_dir / "index_daily.parquet")
    p = Panel(data, dates, symbols, basic, index)
    args.fin = args.fin or args.fin_only
    if args.fin:
        import fin_factors                                            # noqa: F401  注册财务因子
        log("载入财务数据（首次需逐只读取并派生单季/TTM，之后读缓存）")
        p.fin = fin_factors.load_fin(Path(args.tushare), dates, symbols, out_dir / "fin_quarterly.parquet")
        p.dividend = fin_factors.load_dividend(Path(args.tushare), dates, symbols)
        log(f"财务：{len(p.fin.rows)} 只股票有财报")
    log(f"面板 {len(dates)} 天（{dates[0]} ~ {dates[-1]}）× {len(symbols)} 只；"
        f"每日指标覆盖 {np.mean(~np.isnan(basic['circ_mv'][~np.isnan(p.c)])):.1%}")

    with np.errstate(invalid="ignore", divide="ignore"):
        label: np.ndarray = lead(p.o, 6) / lead(p.o, 1) - 1
    label[~np.isfinite(label)] = np.nan

    d: np.ndarray = np.array(dates)
    idx: dict[str, np.ndarray] = {k: np.flatnonzero((d >= a) & (d <= b)) for k, (a, b) in SPLITS.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        z_rank: np.ndarray = cs_rank(np.log(ts_mean(p.amount, 20)))

    # 可买：20 日均成交额 ≥ 500 万（与回测的流动性门槛一致），次日开盘不是涨停（跳空 ≥ 9.5% 一律视为买不到）
    with np.errstate(invalid="ignore", divide="ignore"):
        buyable: np.ndarray = (ts_mean(p.amount, 20) >= 5e6) & ~(lead(p.o, 1) / p.c - 1 >= 0.095)

    registry: dict[str, tuple[str, Callable[[Panel], np.ndarray]]] = dict(FACTORS)
    fin_cats: tuple[str, ...] = ("growth", "quality", "value")
    if args.fin:
        # 本文件作为脚本运行时是 __main__，fin_factors 导入的是另一份 factor_library 模块，
        # 财务因子注册在那一份的 FACTORS 里，要显式并进来
        import fin_factors
        registry.update({k: v for k, v in fin_factors.FACTORS.items() if v[0] in fin_cats})
    if args.mined:
        from factor_mining import evaluate, parse_formula
        mined: dict = json.loads((Path(args.lab) / "mining" / "mined_factors.json").read_text(encoding="utf-8"))
        tree_data: dict[str, np.ndarray] = {"open": p.o, "high": p.h, "low": p.l, "close": p.c, "vwap": p.vw,
                                            "volume": p.v, "ret": p.ret}
        for r in mined["selected"]:
            registry[r["name"]] = ("mined", lambda _p, fm=r["formula"]: neutralize(
                evaluate(parse_formula(fm), tree_data), z_rank))


    def wanted(cat: str) -> bool:
        if args.fin_only:
            return cat in fin_cats
        return args.fin or cat not in fin_cats

    names: list[str] = args.only or [n for n, (c, _) in registry.items() if wanted(c)]
    rows: list[dict] = []
    for n, name in enumerate(names, 1):
        cat, fn = registry[name]
        t0: float = time.time()
        try:
            f: np.ndarray = fn(p).astype(np.float64)
        except Exception as e:                                        # noqa: BLE001
            log(f"[{n}/{len(names)}] {name} 计算失败：{type(e).__name__} {e}")
            continue
        f[~np.isfinite(f)] = np.nan
        if hasattr(p, "fin"):
            p.fin.clear()                                             # 财务字段矩阵很占内存，用完即清
        fn_neu: np.ndarray = neutralize(f, z_rank)

        rec: dict = {"name": name, "category": cat}
        for k in SPLITS:
            s = ic_stats(daily_rank_ic(f, label, idx[k]))
            rec.update({f"{k}_ic": s["ic"], f"{k}_icir": s["icir"], f"{k}_t": s["t"], f"{k}_days": s["n"]})
            rec[f"{k}_ic_neu"] = ic_stats(daily_rank_ic(fn_neu, label, idx[k]))["ic"]
        rec["coverage"] = float(np.mean(~np.isnan(f[idx["test"]]) & ~np.isnan(p.c[idx["test"]])) /
                                max(np.mean(~np.isnan(p.c[idx["test"]])), 1e-9))

        tr_ic, va_ic, va_t = rec["train_ic"], rec["valid_ic"], rec["valid_t"]
        if np.isnan(tr_ic):
            rec["pass_valid"], rec["note"] = False, "挖掘期没有数据（窗口太长）"
        else:
            rec["pass_valid"] = bool(np.sign(tr_ic) == np.sign(va_ic) and abs(va_ic) >= 0.5 * abs(tr_ic)
                                     and abs(va_t) > 3 and abs(rec["train_t"]) > 3)
            rec["note"] = ""

        # 只做多：按挖掘期方向排好，看最前/最后 k 只的超额
        sign: float = 1.0 if (tr_ic if not np.isnan(tr_ic) else va_ic) > 0 else -1.0
        for k in ("valid", "test"):
            for top in (10, 50):
                rec[f"{k}_top{top}"] = top_excess(f * sign, label, idx[k], buyable, top)
            rec[f"{k}_bottom10"] = top_excess(f * sign, label, idx[k], buyable, 10, bottom=True)
        rows.append(rec)
        log(f"[{n}/{len(names)}] {name:32s} 挖掘IC {tr_ic:+.4f}  验证IC {va_ic:+.4f}  测试IC {rec['test_ic']:+.4f}"
            f"  测试ICIR {rec['test_icir']:+.3f}  前10超额 验证{rec['valid_top10']:+.2f}% 测试{rec['test_top10']:+.2f}%"
            f"  {'通过' if rec['pass_valid'] else ''}  {time.time() - t0:.1f}s")

        if args.save_signals and rec["pass_valid"] and cat != "mined":
            from factor_mining import save_signal
            rows_sig: np.ndarray = np.concatenate([idx["valid"], idx["test"]])
            save_signal(args.lab, f"lib_{name}", f, 1.0 if tr_ic > 0 else -1.0, rows_sig, dates, symbols)

    report: pl.DataFrame = pl.DataFrame(rows)
    stamp: str = "partial" if args.only else ("fin" if args.fin_only else "all")
    report.write_csv(out_dir / f"ic_report_{stamp}.csv")
    (out_dir / f"ic_report_{stamp}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=float),
                                                    encoding="utf-8")

    # 只按验证期排序：测试期只看、不参与挑选
    passed: pl.DataFrame = report.filter(pl.col("pass_valid")).sort("valid_top10", descending=True)
    log(f"共 {report.height} 个因子，通过验证 {passed.height} 个，其中验证期前10只有正超额 "
        f"{passed.filter(pl.col('valid_top10') > 0).height} 个。报告：{out_dir / f'ic_report_{stamp}.csv'}")
    with pl.Config(tbl_rows=130, tbl_width_chars=220, tbl_hide_dataframe_shape=True, tbl_cols=12):
        print(passed.select(["name", "category", "valid_ic", "test_ic", "test_icir", "valid_top10", "test_top10",
                             "valid_top50", "test_top50", "valid_bottom10", "test_bottom10"]))


if __name__ == "__main__":
    main()
