"""
打板：用分钟线给收益估一个上下界

打板的核心问题是成交：在涨停价挂买单，能不能买到取决于排队位置，日线和
分钟线都看不到。而且成交天然被逆向选择——封得死的板（最可能继续涨）排在
后面买不到；封不住被砸开的板（最可能下跌），砸盘就是在吃排队的买单，
一定能成交。日线回测默认涨停价都能买到，等于把这个损失整个抹掉。

分钟线能看到第一次摸板的时刻、之后有没有开板、收盘封没封住，于是可以
算两个极端：

    乐观：摸板就买到（上限，现实做不到）
    悲观：只有板被砸开过才买到（下限，排队靠后时的真实处境）

乐观都亏，打板可以放弃；悲观都赚，就值得做；落在中间，要 Level-2 才能回答。

范围：小盘股池（逐日流通市值最小30%，已剔除ST/科创/北交所），分钟线覆盖的
2025-09-08 ~ 2026-10-14。开盘即涨停的不算（集合竞价封板排队更靠后）。
买入价=涨停价；卖出：次日开盘或次日收盘，含冲击成本与费用。

用法：
    python daban_study.py
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from emotion_backtest import Costs                                    # noqa: E402

TOL: float = 0.005


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="打板上下界研究")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--pool", default=r"D:\WorkSpace\alpha_lab\smallcap_1m\smallcap_pool.parquet")
    parser.add_argument("--start", default="2025-09-08", help="分钟线从 2025-09-05 13:40 才开始，首日不完整")
    parser.add_argument("--end", default="2026-10-13", help="要留一天看次日")
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def to_qmt(vt_symbol: str) -> str:
    code, ex = vt_symbol.split(".")
    return f"{code}.{'SH' if ex == 'SSE' else 'SZ'}"


def intraday(code: str, day: str, limit_up: float) -> dict | None:
    """
    一只股票一天的分钟线：首次摸板时刻、摸板后是否开过板

    开过板 = 首次摸板那一分钟没收在涨停价，或之后任何一分钟的最低价低于涨停价。
    """
    from xtquant import xtdata                                         # type: ignore

    m = xtdata.get_market_data_ex(
        ["high", "low", "close"], [code], period="1m",
        start_time=day + "093000", end_time=day + "150000", dividend_type="none",
    ).get(code)
    if m is None or m.empty:
        return None

    hit = np.flatnonzero(m["high"].to_numpy() >= limit_up - TOL)
    if hit.size == 0:
        return None

    first: int = int(hit[0])
    low_after = m["low"].to_numpy()[first + 1:]
    broke: bool = bool(m["close"].iloc[first] < limit_up - TOL or (low_after < limit_up - TOL).any())

    t = str(m.index[first])
    minutes: int = (int(t[8:10]) * 60 + int(t[10:12])) - (9 * 60 + 30)
    if minutes > 120:
        minutes -= 90                                                 # 扣掉午休

    return {"touch_min": minutes, "broke": broke}


def summarize(df: pl.DataFrame, label: str) -> dict:
    out: dict = {"口径": label, "笔数": df.height}
    for col, name in (("net_open", "次日开盘卖"), ("net_close", "次日收盘卖")):
        s = df[col].drop_nulls()
        out[f"{name}均值%"] = round(float(s.mean()) * 100, 2) if len(s) else None
        out[f"{name}胜率%"] = round(float((s > 0).mean()) * 100, 1) if len(s) else None
    return out


def main() -> None:
    args: argparse.Namespace = parse_args()
    lab: Path = Path(args.lab)
    start, end = (datetime.strptime(x, "%Y-%m-%d") for x in (args.start, args.end))

    panel: pl.DataFrame = pl.read_parquet(lab / "emotion" / "real_panel.parquet").sort(["vt_symbol", "datetime"])
    panel = panel.with_columns(
        pl.col("is_zt").cast(pl.Int32).alias("_z"),
        ((~pl.col("is_zt")).cast(pl.Int32).cum_sum().over("vt_symbol")).alias("_g"),
    ).with_columns(
        pl.col("_z").cum_sum().over(["vt_symbol", "_g"]).shift(1).over("vt_symbol").fill_null(0).alias("prev_lb"),
        pl.col("open").shift(-1).over("vt_symbol").alias("open1"),
        pl.col("close").shift(-1).over("vt_symbol").alias("close1"),
        pl.col("pre_close").shift(-1).over("vt_symbol").alias("pre_close1"),
        pl.col("open_dt").shift(-1).over("vt_symbol").alias("open_dt1"),
        pl.col("tradable").shift(-1).over("vt_symbol").alias("tradable1"),
    )

    pool: pl.DataFrame = pl.read_parquet(args.pool).with_columns(
        pl.col("date").str.to_datetime("%Y-%m-%d").cast(pl.Datetime("us")).alias("datetime")
    ).select(["datetime", "vt_symbol"])

    ev: pl.DataFrame = panel.join(pool, on=["datetime", "vt_symbol"], how="inner").filter(
        (pl.col("datetime") >= start) & (pl.col("datetime") <= end) & pl.col("tradable")
        & (pl.col("high") >= pl.col("limit_up") - TOL) & ~pl.col("open_zt")
    )
    log(f"盘中摸板事件 {ev.height:,} 个（已剔除开盘即涨停），逐个读分钟线")

    rows: list[dict] = []
    for i, r in enumerate(ev.iter_rows(named=True)):
        info = intraday(to_qmt(r["vt_symbol"]), r["datetime"].strftime("%Y%m%d"), r["limit_up"])
        if info:
            rows.append({"datetime": r["datetime"], "vt_symbol": r["vt_symbol"], **info})
        if (i + 1) % 1000 == 0:
            log(f"  {i + 1}/{ev.height}")

    ev = ev.join(pl.DataFrame(rows).with_columns(pl.col("datetime").cast(pl.Datetime("us"))),
                 on=["datetime", "vt_symbol"], how="inner")

    # 收益：买在涨停价。次日价格换到今天的口径（除权时次日昨收≠今天收盘），用次日昨收/今日收盘做比例
    costs: Costs = Costs()
    adj: pl.Expr = pl.col("close") / pl.col("pre_close1")
    buy_cost: float = costs.commission + costs.transfer
    sell_cost: float = costs.slippage + costs.commission + costs.transfer + costs.stamp_new

    ev = ev.with_columns(
        (pl.col("open1") * adj / pl.col("limit_up") - 1).alias("gross_open"),
        (pl.col("close1") * adj / pl.col("limit_up") - 1).alias("gross_close"),
    ).with_columns(
        pl.when(pl.col("tradable1") & ~pl.col("open_dt1"))
        .then(pl.col("gross_open") - buy_cost - sell_cost).alias("net_open"),
        pl.when(pl.col("tradable1")).then(pl.col("gross_close") - buy_cost - sell_cost).alias("net_close"),
    )

    print()
    print(f"样本：{ev.height:,} 次盘中摸板，{ev['datetime'].n_unique()} 个交易日；"
          f"摸板后开过板 {ev['broke'].mean():.1%}，收盘封住 {ev['is_zt'].mean():.1%}")
    print(f"成本：买入佣金过户；卖出冲击{costs.slippage:.2%}+佣金+印花税万5+过户，合计来回约 {buy_cost + sell_cost:.2%}\n")

    table: list[dict] = [
        summarize(ev, "乐观：摸板就买到"),
        summarize(ev.filter(pl.col("broke")), "悲观：只在开板时买到"),
        summarize(ev.filter(~pl.col("broke")), "参考：一直封死（基本买不到）"),
    ]
    for prev, name in ((0, "首板"), (1, "二板"), (2, "三板及以上")):
        cond = pl.col("prev_lb") == prev if prev < 2 else pl.col("prev_lb") >= 2
        table.append(summarize(ev.filter(cond), f"乐观·{name}"))
        table.append(summarize(ev.filter(cond & pl.col("broke")), f"悲观·{name}"))
    for lo, hi, name in ((0, 30, "开盘半小时内摸板"), (30, 120, "上午其余"), (120, 241, "下午")):
        cond = (pl.col("touch_min") >= lo) & (pl.col("touch_min") < hi)
        table.append(summarize(ev.filter(cond), f"乐观·{name}"))
        table.append(summarize(ev.filter(cond & pl.col("broke")), f"悲观·{name}"))

    with pl.Config(tbl_rows=40, tbl_width_chars=160, tbl_hide_dataframe_shape=True):
        print(pl.DataFrame(table))


if __name__ == "__main__":
    main()
