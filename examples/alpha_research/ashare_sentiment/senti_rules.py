"""
情绪龙头第二轮的规则（SENTIMENT.md 的 A、B、C 三部分）

每条规则只给出「哪天、买哪只、按什么价」，卖出和成本在 senti_engine.py。
  A  人气榜：交易日 E 开盘前用前一个自然日的排名，E 开盘买
  B  盘中：某一分钟出信号，下一分钟开盘买
  C  日线事件：T 日收盘后出信号，下一个交易日开盘买
"""

import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from senti_data import LAB_ROOT, TOL, calendar
from senti_minute import BARS, k_of

K_LAST: int = k_of(14, 30)          # 14:30 以后不再开新仓
FOLLOW_MIN_RET: float = 0.03        # 跟风最强：此刻涨幅至少 3%
HALF_WAY: float = 0.7               # 半路：涨到涨停幅度的 70%

KEY = ["vt_symbol", "date"]


# ----------------------------------------------------------------------
# C 日线事件
# ----------------------------------------------------------------------
def first_break(panel: pl.DataFrame, boards: int) -> pl.DataFrame:
    """首阴：昨天还是 boards 连板以上，今天收盘没封住"""
    return panel.filter(pl.col("eligible") & (pl.col("lb_prev") >= boards) & ~pl.col("zt")).select(KEY)


def yizi_open(panel: pl.DataFrame) -> pl.DataFrame:
    """一字开板：到昨天连续 2 个以上一字板，今天最低价低于涨停价"""
    return panel.filter(pl.col("eligible") & (pl.col("yz_prev") >= 2) & ~pl.col("yizi")).select(KEY)


def space_leader(panel: pl.DataFrame) -> pl.DataFrame:
    """空间龙头：全市场连板数最高的（>= 3 板），并列取成交额最大"""
    z = panel.filter(pl.col("eligible") & pl.col("zt") & (pl.col("lb") >= 3))
    return z.sort(["date", "lb", "amount", "vt_symbol"], descending=[False, True, True, False]).group_by(
        "date", maintain_order=True).first().select(KEY)


def sector_leader(panel: pl.DataFrame) -> pl.DataFrame:
    """板块龙头：涨停最多的申万二级行业（>= 3 只，并列取涨停股成交额合计大的）里连板数最高的，并列取成交额最大"""
    z = panel.filter(pl.col("eligible") & pl.col("zt") & pl.col("l2").is_not_null())
    top = z.group_by(["date", "l2"]).agg(pl.len().alias("n"), pl.col("amount").sum().alias("amt")).filter(pl.col("n") >= 3).sort(
        ["date", "n", "amt", "l2"], descending=[False, True, True, False]).group_by("date", maintain_order=True).first()
    return z.join(top.select("date", "l2"), on=["date", "l2"], how="inner").sort(
        ["date", "lb", "amount", "vt_symbol"], descending=[False, True, True, False]).group_by(
        "date", maintain_order=True).first().select(KEY)


def load_inst_net(first_year: int = 2016) -> pl.DataFrame:
    """龙虎榜机构专用席位净买入：vt_symbol、date、inst_net。同一天多个上榜原因取净买入最大的那个原因"""
    root: Path = LAB_ROOT / "tushare" / "top_inst"
    files = [f for y in sorted(root.iterdir()) if y.name.isdigit() and int(y.name) >= first_year for f in sorted(y.glob("*.parquet"))]
    columns = ["trade_date", "ts_code", "exalter", "net_buy", "reason"]
    frames = [x.select(columns) for x in (pl.read_parquet(f) for f in files) if x.width]      # 当天没有数据的是空文件
    df = pl.concat(frames)
    vt = pl.col("ts_code").str.replace(r"\.SH$", ".SSE").str.replace(r"\.SZ$", ".SZSE")
    return df.filter(pl.col("exalter") == "机构专用").group_by(["trade_date", "ts_code", "reason"]).agg(
        pl.col("net_buy").sum()).group_by(["trade_date", "ts_code"]).agg(pl.col("net_buy").max().alias("inst_net")).select(
        vt.alias("vt_symbol"), pl.col("trade_date").str.to_date("%Y%m%d").alias("date"), "inst_net")


def lhb_inst(panel: pl.DataFrame, inst: pl.DataFrame) -> pl.DataFrame:
    """龙虎榜机构：今天涨停、机构专用净买入为正，取净买入最大的一只"""
    z = panel.filter(pl.col("eligible") & pl.col("zt")).join(inst, on=KEY, how="inner").filter(pl.col("inst_net") > 0)
    return z.sort(["date", "inst_net", "vt_symbol"], descending=[False, True, False]).group_by(
        "date", maintain_order=True).first().select(KEY)


def prev_limit_up(panel: pl.DataFrame) -> pl.DataFrame:
    """对照：今天收盘涨停的全部（不是规则，只用来比较）"""
    return panel.filter(pl.col("eligible") & pl.col("zt")).select(KEY)


def next_open(panel: pl.DataFrame, signals: pl.DataFrame) -> pl.DataFrame:
    """T 日的信号 -> 下一个交易日开盘买：vt_symbol、date（买入日）、px、sig_date。开盘在涨停价或当天没成交的买不到"""
    cal = calendar(panel)
    s = signals.join(cal.select("date", "next_day"), on="date", how="inner").drop_nulls("next_day").select(
        "vt_symbol", pl.col("date").alias("sig_date"), pl.col("next_day").alias("date"))
    p = panel.select("vt_symbol", "date", "open", "up_limit")
    return s.join(p, on=KEY, how="inner").filter(pl.col("open") < pl.col("up_limit") - TOL).select(
        "vt_symbol", "date", pl.col("open").alias("px"), "sig_date")


# ----------------------------------------------------------------------
# A 人气榜
# ----------------------------------------------------------------------
def load_rank() -> pl.DataFrame:
    """
    东财每只股票每天的人气排名：date（自然日）、vt_symbol、rank。
    下载当天那一行是下载时刻的排名，不是全天的，去掉。同一天有多份的取后下载的。
    """
    frames = []
    for f in sorted((LAB_ROOT / "sector" / "em_hot" / "rank").glob("*.parquet")):
        taken = pl.lit(f.stem).str.to_date("%Y%m%d")
        frames.append(pl.read_parquet(f, columns=["date", "vt_symbol", "rank"]).filter(pl.col("date") < taken))
    return pl.concat(frames).unique(["date", "vt_symbol"], keep="last").sort(["date", "vt_symbol"])


def hot_table(panel: pl.DataFrame, rank: pl.DataFrame) -> pl.DataFrame:
    """能做、开盘买得到的股票，带上开盘前知道的人气：r1 前一个自然日的排名、r2 再前一天的排名"""
    r1 = rank.select("vt_symbol", (pl.col("date") + timedelta(days=1)).alias("date"), pl.col("rank").alias("r1"))
    r2 = rank.select("vt_symbol", (pl.col("date") + timedelta(days=2)).alias("date"), pl.col("rank").alias("r2"))
    p = panel.filter(pl.col("eligible") & (pl.col("open") < pl.col("up_limit") - TOL)).select(
        "vt_symbol", "date", pl.col("open").alias("px"), "zt_prev")
    return p.join(r1, on=KEY, how="inner").join(r2, on=KEY, how="left")


HOT_RULES: dict[str, pl.Expr] = {
    "人气前 1": pl.col("r1") <= 1,
    "人气前 3": pl.col("r1") <= 3,
    "人气前 10": pl.col("r1") <= 10,
    "人气飙升": (pl.col("r1") <= 30) & (pl.col("r2") > 200),
    "人气前 10 且昨天涨停": (pl.col("r1") <= 10) & pl.col("zt_prev"),
    "人气前 10 且昨天没涨停": (pl.col("r1") <= 10) & ~pl.col("zt_prev"),
}


# ----------------------------------------------------------------------
# B 盘中
# ----------------------------------------------------------------------
def ffill_rows(a: np.ndarray) -> np.ndarray:
    """每行把 NaN 用左边最近的数补上（最左边没有数的保持 NaN）"""
    idx = np.where(~np.isnan(a), np.arange(a.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    return a[np.arange(a.shape[0])[:, None], idx]


def intraday_day(opn: np.ndarray, close: np.ndarray, amount: np.ndarray, pre: np.ndarray, up: np.ndarray,
                 eligible: np.ndarray, ind: np.ndarray, prev_zt: np.ndarray, k_last: int = K_LAST) -> list[tuple]:
    """
    一天的盘中信号。opn / close / amount：[股票数, 241]；pre 前收、up 涨停价、eligible 能不能做、
    ind 行业编号（没有为 -1）、prev_zt 昨天涨停：[股票数]。

    第 k 分钟的信号只用第 k 分钟及以前的 K 线，按第 k + 1 分钟的开盘价买。
    返回 [(规则, K, 股票下标, k, 买入的市价, 盘中情绪是否为正)]，买不到的不返回。
    """
    ok = eligible & np.isfinite(pre) & (pre > 0) & np.isfinite(up)
    cf = ffill_rows(close)
    with np.errstate(invalid="ignore"):
        sealed = (cf >= (up - TOL)[:, None]) & ok[:, None]
        ret = cf / pre[:, None] - 1
        reach = (cf >= (pre * (1 + HALF_WAY * np.round(up / pre - 1, 2)) - TOL)[:, None]) & ok[:, None]     # 分钟价是 float32，留半分
    members = ok & (ind >= 0)
    groups = int(ind.max()) + 1 if members.any() else 0
    cnt = np.zeros((groups, BARS), dtype=np.int32)
    np.add.at(cnt, ind[members], sealed[members].astype(np.int32))
    cum_amt = np.nancumsum(amount, axis=1)
    base = prev_zt & ok
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # 某一分钟这些股票都没有价格
        mood = np.nanmean(ret[base], axis=0) > 0 if base.any() else np.zeros(BARS, dtype=bool)

    found: list[tuple[str, int, int, int]] = []
    for need in (2, 3):
        hit = cnt[:, :k_last + 1] >= need
        for g in np.flatnonzero(hit.any(axis=1)):
            k = int(hit[g].argmax())
            mem = np.flatnonzero(members & (ind == g) & ~sealed[:, k] & np.isfinite(cf[:, k]))
            strong = mem[ret[mem, k] >= FOLLOW_MIN_RET]
            if len(strong):
                found.append(("跟风最强", need, int(strong[np.argmax(ret[strong, k])]), k))
            rising = mem[ret[mem, k] > 0]
            if len(rising):
                found.append(("中军", need, int(rising[np.argmax(cum_amt[rising, k])]), k))
    first = reach[:, :k_last + 1].argmax(axis=1)
    for s in np.flatnonzero(reach[:, :k_last + 1].any(axis=1) & members):
        k = int(first[s])
        if not sealed[s, k] and cnt[ind[s], k] >= 1:
            found.append(("半路", 0, int(s), k))

    out = []
    for rule, need, s, k in found:
        px = opn[s, k + 1]
        if np.isfinite(px) and px < up[s] - TOL:
            out.append((rule, need, s, k, float(px), bool(mood[k])))
    return out
