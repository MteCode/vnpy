"""
情绪龙头：涨停识别、特征与标签

策略形态：今天收盘后在当天封涨停的股票里挑，次日开盘买入，再下一个交易日
开盘卖出（T+1）。不做打板——涨停价排队能不能成交，日线看不出来，回测会把
买不到的票当成买到了。开盘价是集合竞价的真实成交价，次日不是开盘封死涨停
就买得到；开盘封死的直接跳过，不假装成交。

数据
----
涨停价必须用交易所的昨收价算：昨收 × (1 ± 涨跌幅)，四舍五入到分。用复权价
反推会因为分红口径差一分钱，涨停判断就错了。所以真实价格（开高低收、昨收、
停牌标记）直接从 miniQMT 取不复权数据；收益率用研究实验室的等比后复权价。

涨跌幅限制
----------
主板 10%；创业板 2020-08-24 起 20%，之前 10%。科创板、北交所剔除。
ST 按硬性条件剔除（剔除 ST 是所有研究的硬性条件）。上市不满60个交易日的
次新股剔除（上市初期不设涨跌幅，且走势与情绪股不是一回事）。

题材（数据驱动）
----------------
能拿到的概念数据都只有当天名单，不能用于回测（见 snapshot_concepts.py）。
这里改用行情本身识别题材：当天一起涨停、且过去20天走势高度相关的股票，大概率
同属一个主线。theme_peers 是当天涨停股里与它相关系数超过0.5的个数。完全基于
当时已发生的行情，没有未来信息。

幸存者偏差
----------
miniQMT 的股票池只有当前上市的股票，炒作后退市的股票不在数据里，结果偏乐观。

用法：
    python emotion_data.py
"""

import argparse
import sys
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from download_common import CHINEXT_20PCT_FROM, Board, get_board      # noqa: E402
from st_filter import require_st_periods, filter_st                   # noqa: E402


MIN_LISTED_DAYS: int = 60
THEME_WINDOW: int = 20
THEME_CORR: float = 0.5

# 涨跌停价比较的容差：价格精确到分，取半分
TICK_TOL: float = 0.005


# ----------------------------------------------------------------------
# 涨跌停价
# ----------------------------------------------------------------------
def limit_pct(vt_symbol: str, day: date) -> float:
    """涨跌幅限制比例（不含 ST，ST 已剔除）"""
    board: Board = get_board(vt_symbol)

    if board == Board.CHINEXT:
        return 0.20 if day >= CHINEXT_20PCT_FROM else 0.10

    return 0.10


def round_price(value: float) -> float:
    """交易所的价格取整：四舍五入到分。用 Decimal，避免 2.675 这类浮点误差"""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def limit_prices(pre_close: float, pct: float) -> tuple[float, float]:
    """
    (涨停价, 跌停价)，全程十进制运算

    不能先用浮点数相乘再取整：4.35 × 0.9 在浮点里是 3.91499999…，
    取整成 3.91；交易所按 3.915 四舍五入是 3.92。正好落在半分上的
    价格都会少算一分钱，涨跌停就判错了。
    """
    pre: Decimal = Decimal(str(pre_close))
    p: Decimal = Decimal(str(pct))
    cent: Decimal = Decimal("0.01")

    up: Decimal = (pre * (1 + p)).quantize(cent, rounding=ROUND_HALF_UP)
    down: Decimal = (pre * (1 - p)).quantize(cent, rounding=ROUND_HALF_UP)

    return float(up), float(down)


def round_price_vec(values: np.ndarray) -> np.ndarray:
    """
    round_price 的向量化版本，逐行 Decimal 在千万行上太慢

    先在 1e-6 量级上取整消掉浮点尾差（9.9 * 1.1 = 10.890000000000001），
    再四舍五入到分。test_emotion.py 用大量随机价格核对与 Decimal 版本一致。
    """
    cents: np.ndarray = np.round(values * 100, 6)
    return np.floor(cents + 0.5) / 100


def limit_pct_expr() -> pl.Expr:
    """limit_pct 的表达式版本"""
    chinext: pl.Expr = pl.col("vt_symbol").str.starts_with("30")
    after: pl.Expr = pl.col("datetime") >= pl.lit(datetime(2020, 8, 24))
    return pl.when(chinext & after).then(0.20).otherwise(0.10)


# ----------------------------------------------------------------------
# 真实价格面板
# ----------------------------------------------------------------------
def to_qmt(vt_symbol: str) -> str:
    code, ex = vt_symbol.split(".")
    return f"{code}.{'SH' if ex == 'SSE' else 'SZ'}"


def load_real_panel(symbols: list[str], start: str, end: str) -> pl.DataFrame:
    """从 miniQMT 本地缓存取不复权日线（含交易所昨收与停牌标记）"""
    from xtquant import xtdata                                         # type: ignore
    xtdata.enable_hello = False

    fields: list[str] = ["open", "high", "low", "close", "preClose", "suspendFlag", "volume", "amount"]
    frames: list[pl.DataFrame] = []

    for i in range(0, len(symbols), 300):
        batch: list[str] = symbols[i:i + 300]
        data: dict = xtdata.get_market_data_ex(
            fields, [to_qmt(s) for s in batch], period="1d",
            start_time=start.replace("-", ""), end_time=end.replace("-", ""),
            dividend_type="none", fill_data=False,
        )

        for vt_symbol in batch:
            df = data.get(to_qmt(vt_symbol))
            if df is None or df.empty:
                continue

            frames.append(pl.DataFrame({
                "datetime": [datetime.strptime(str(t)[:8], "%Y%m%d") for t in df.index],
                "vt_symbol": vt_symbol,
                "open": df["open"].astype(float).to_numpy(),
                "high": df["high"].astype(float).to_numpy(),
                "low": df["low"].astype(float).to_numpy(),
                "close": df["close"].astype(float).to_numpy(),
                "pre_close": df["preClose"].astype(float).to_numpy(),
                "suspended": df["suspendFlag"].astype(int).to_numpy() != 0,
                "amount": df["amount"].astype(float).to_numpy(),
            }))

        print(f"  真实价格 {min(i + 300, len(symbols))}/{len(symbols)}", flush=True)

    return pl.concat(frames).with_columns(pl.col("datetime").cast(pl.Datetime("us")))


def attach_limits(panel: pl.DataFrame) -> pl.DataFrame:
    """逐行算涨跌停价，并标出涨停、一字、炸板、跌停、开盘涨停/跌停"""
    pct: np.ndarray = panel.select(limit_pct_expr()).to_series().to_numpy()
    pre: np.ndarray = panel["pre_close"].to_numpy()

    tradable: pl.Expr = ~pl.col("suspended") & (pl.col("amount") > 0)

    return panel.with_columns(
        pl.Series("limit_up", round_price_vec(pre * (1 + pct))),
        pl.Series("limit_down", round_price_vec(pre * (1 - pct))),
    ).with_columns(
        (tradable & (pl.col("close") >= pl.col("limit_up") - TICK_TOL)).alias("is_zt"),
        (tradable & (pl.col("low") >= pl.col("limit_up") - TICK_TOL)).alias("one_word"),
        (tradable & (pl.col("high") >= pl.col("limit_up") - TICK_TOL)
         & (pl.col("close") < pl.col("limit_up") - TICK_TOL)).alias("zhaban"),
        (tradable & (pl.col("close") <= pl.col("limit_down") + TICK_TOL)).alias("is_dt"),
        (pl.col("open") >= pl.col("limit_up") - TICK_TOL).alias("open_zt"),
        (pl.col("open") <= pl.col("limit_down") + TICK_TOL).alias("open_dt"),
        tradable.alias("tradable"),
    )


# ----------------------------------------------------------------------
# 特征
# ----------------------------------------------------------------------
def stock_features(panel: pl.DataFrame) -> pl.DataFrame:
    """个股特征（按股票的时间序列）"""
    by: str = "vt_symbol"
    ret: pl.Expr = pl.col("adj_close") / pl.col("adj_close").shift(1).over(by) - 1

    df: pl.DataFrame = panel.sort([by, "datetime"]).with_columns(
        pl.int_range(pl.len()).over(by).alias("listed_days"),
        ret.alias("ret_1"),
        ((~pl.col("is_zt")).cast(pl.Int32).cum_sum().over(by)).alias("_grp"),
    )

    return df.with_columns(
        # 连板数：连续涨停的天数
        pl.col("is_zt").cast(pl.Int32).cum_sum().over([by, "_grp"]).alias("lb"),
        *[pl.col("is_zt").cast(pl.Int32).rolling_sum(n).over(by).alias(f"zt_{n}") for n in (5, 10, 20)],
        *[(pl.col("adj_close") / pl.col("adj_close").shift(n).over(by) - 1).alias(f"ret_{n}") for n in (5, 10, 20)],
        pl.col("ret_1").rolling_std(10).over(by).alias("vol_10"),
        (pl.col("adj_close") / pl.col("adj_high").rolling_max(60).over(by)).alias("dist_high_60"),
        (pl.col("amount") / pl.col("amount").shift(1).rolling_mean(5).over(by)).alias("amount_ratio"),
        pl.col("amount").log1p().alias("log_amount"),
        (pl.col("open") / pl.col("pre_close") - 1).alias("open_gap"),
        (pl.col("low") / pl.col("pre_close") - 1).alias("low_gap"),
        (pl.col("close") / pl.col("open") - 1).alias("body"),
        pl.col("close").alias("price"),
        # 前一个交易日的状态，在全量数据上取，避免过滤后跳到更早的日子
        pl.col("is_zt").shift(1).over(by).fill_null(False).alias("prev_zt"),
        (pl.col("vt_symbol").str.slice(0, 1) == "3").cast(pl.Int8).alias("chinext"),
    ).with_columns(
        (pl.col("lb").shift(1).over(by) >= 2).fill_null(False).alias("prev_lb2"),
    ).drop("_grp")


def market_features(df: pl.DataFrame) -> pl.DataFrame:
    """全市场情绪（按日），只在可交易、非次新的股票上统计"""
    pool: pl.DataFrame = df.filter(pl.col("eligible"))

    # 昨天涨停的股票今天的表现：赚钱效应
    prev_zt: pl.DataFrame = pool.with_columns(
        (pl.col("close") / pl.col("pre_close") - 1).alias("day_ret"),
    )

    daily: pl.DataFrame = pool.group_by("datetime").agg(
        pl.col("is_zt").sum().alias("mkt_n_zt"),
        pl.col("is_dt").sum().alias("mkt_n_dt"),
        pl.col("zhaban").sum().alias("mkt_n_zhaban"),
        pl.col("lb").max().alias("mkt_max_lb"),
        (pl.col("lb") >= 2).sum().alias("mkt_n_lb2"),
    ).with_columns(
        (pl.col("mkt_n_zhaban") / (pl.col("mkt_n_zt") + pl.col("mkt_n_zhaban")).clip(1)).alias("mkt_zhaban_rate"),
    )

    effect: pl.DataFrame = prev_zt.group_by("datetime").agg(
        pl.col("day_ret").filter(pl.col("prev_zt")).mean().alias("mkt_prev_zt_ret"),
        pl.col("day_ret").filter(pl.col("prev_lb2")).mean().alias("mkt_prev_lb2_ret"),
    )

    return daily.join(effect, on="datetime", how="left")


def theme_features(df: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    """
    数据驱动的题材强度

    对每天的每只候选，看当天其他候选里有几只与它过去20天走势高度相关。
    """
    wide = df.select(["datetime", "vt_symbol", "ret_1"]).pivot(
        values="ret_1", index="datetime", on="vt_symbol"
    ).sort("datetime")

    dates: list = wide["datetime"].to_list()
    cols: list[str] = wide.columns[1:]
    col_index: dict[str, int] = {c: i for i, c in enumerate(cols)}
    date_index: dict = {d: i for i, d in enumerate(dates)}
    mat: np.ndarray = wide.select(cols).to_numpy().astype(np.float32)

    rows: list[dict] = []
    for d, group in candidates.group_by("datetime"):
        day = d[0]
        i: int = date_index[day]
        syms: list[str] = [s for s in group["vt_symbol"] if s in col_index]
        if i < THEME_WINDOW or len(syms) < 2:
            rows.extend({"datetime": day, "vt_symbol": s, "theme_peers": 0, "theme_corr": 0.0} for s in syms)
            continue

        window: np.ndarray = mat[i - THEME_WINDOW + 1: i + 1, [col_index[s] for s in syms]]
        window = np.nan_to_num(window - np.nanmean(window, axis=0), nan=0.0)
        norm: np.ndarray = np.linalg.norm(window, axis=0)
        norm[norm == 0] = 1.0
        z: np.ndarray = window / norm
        corr: np.ndarray = z.T @ z
        np.fill_diagonal(corr, np.nan)

        peers: np.ndarray = np.nansum(corr > THEME_CORR, axis=1)
        top: np.ndarray = -np.sort(-np.nan_to_num(corr, nan=-1.0), axis=1)[:, :5]

        for s, p, t in zip(syms, peers, top.mean(axis=1), strict=True):
            rows.append({"datetime": day, "vt_symbol": s, "theme_peers": int(p), "theme_corr": float(t)})

    return pl.DataFrame(rows).with_columns(pl.col("datetime").cast(pl.Datetime("us")))


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="情绪龙头数据与特征")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2026-10-14")
    parser.add_argument("--reuse-panel", action="store_true", help="复用已存的真实价格面板")
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def main() -> None:
    args: argparse.Namespace = parse_args()

    lab: Path = Path(args.lab)
    out: Path = lab / "emotion"
    out.mkdir(parents=True, exist_ok=True)

    # 实验室里除了个股还存着两只指数（沪深300、300银行），排除掉
    indexes: set[str] = {"000300.SSE", "000951.SSE"}
    symbols: list[str] = sorted(
        p.stem for p in (lab / "daily").glob("*.parquet") if p.stem not in indexes
    )
    symbols = [s for s in symbols if get_board(s) not in (Board.STAR, Board.BSE)]

    panel_path: Path = out / "real_panel.parquet"
    if args.reuse_panel and panel_path.exists():
        panel: pl.DataFrame = pl.read_parquet(panel_path)
        log(f"复用真实价格面板 {panel.height:,} 行")
    else:
        log(f"从 miniQMT 取 {len(symbols)} 只股票的不复权日线")
        panel = attach_limits(load_real_panel(symbols, args.start, args.end))
        panel.write_parquet(panel_path)
        log(f"真实价格面板 {panel.height:,} 行，涨停 {panel['is_zt'].sum():,} 次")

    # 复权价（收益率用）
    adj: pl.DataFrame = pl.concat([
        pl.read_parquet(lab / "daily" / f"{s}.parquet", columns=["datetime", "open", "high", "close"])
        .with_columns(pl.lit(s).alias("vt_symbol"))
        for s in symbols if (lab / "daily" / f"{s}.parquet").exists()
    ]).rename({"open": "adj_open", "high": "adj_high", "close": "adj_close"})
    adj = adj.with_columns(pl.col("datetime").cast(pl.Datetime("us")))

    df: pl.DataFrame = panel.join(adj, on=["datetime", "vt_symbol"], how="inner")
    df = stock_features(df)

    # 可参与的股票：可交易、上市满60天、当天不是 ST
    st_periods: pl.DataFrame = require_st_periods(args.lab)
    not_st: pl.DataFrame = filter_st(df.select(["datetime", "vt_symbol"]), st_periods).with_columns(pl.lit(True).alias("not_st"))
    df = df.join(not_st, on=["datetime", "vt_symbol"], how="left").with_columns(
        (pl.col("tradable") & (pl.col("listed_days") >= MIN_LISTED_DAYS) & pl.col("not_st").fill_null(False)).alias("eligible")
    )

    market: pl.DataFrame = market_features(df)

    # 次日、再下一日的交易信息，用于标签和回测
    by: str = "vt_symbol"
    df = df.sort([by, "datetime"]).with_columns(
        pl.col("datetime").shift(-1).over(by).alias("d1"),
        pl.col("open").shift(-1).over(by).alias("open1"),
        pl.col("open_zt").shift(-1).over(by).alias("open_zt1"),
        pl.col("tradable").shift(-1).over(by).alias("tradable1"),
        pl.col("adj_open").shift(-1).over(by).alias("adj_open1"),
        pl.col("adj_open").shift(-2).over(by).alias("adj_open2"),
    ).with_columns(
        (pl.col("adj_open2") / pl.col("adj_open1") - 1).alias("label"),
        (pl.col("tradable1").fill_null(False) & ~pl.col("open_zt1").fill_null(True)).alias("fillable"),
    )

    # 候选：当天封住涨停的可参与股票
    cand: pl.DataFrame = df.filter(pl.col("eligible") & pl.col("is_zt"))
    log(f"候选（当天封涨停、非ST非次新）{cand.height:,} 个，平均每天 {cand.group_by('datetime').len()['len'].mean():.1f} 只")

    theme: pl.DataFrame = theme_features(df, cand.select(["datetime", "vt_symbol"]))
    cand = cand.join(market, on="datetime", how="left").join(theme, on=["datetime", "vt_symbol"], how="left")

    cand = cand.with_columns(
        (pl.col("lb") / pl.col("mkt_max_lb").clip(1)).alias("lb_rel"),
        (pl.col("lb") == pl.col("mkt_max_lb")).cast(pl.Int8).alias("is_top_lb"),
        pl.col("log_amount").rank().over("datetime").alias("amount_rank"),
        pl.col("one_word").cast(pl.Int8),
    )

    cand.write_parquet(out / "candidates.parquet")
    log(f"写入 {out / 'candidates.parquet'}：{cand.height:,} 行，次日可买入 {cand['fillable'].mean():.1%}")


if __name__ == "__main__":
    main()
