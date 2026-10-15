"""
银行股轮动策略的数据准备

原策略（聚宽）：始终持有沪深300银行指数成分股中市净率最低的那只，每周检查，
有更便宜的就换。这里把它的选股依据做成信号写进研究实验室，交给 vnpy 的
回测引擎和已有的 AShareMultiFactorStrategy 去执行（持仓数1、每期淘汰1），
复用已经验证过的真实价格整手、先卖后买、剔除 ST 这些处理。

信号 = -市净率（越便宜分数越高），只给当天在指数里的股票打分。

两个口径
--------
bank_pb_all    指数全部成分股——这是原代码实际的行为
bank_pb_joint  只取股份制银行——这是原代码注释写的意图。代码用的是全部成分，
               会选到国有大行和城商行，两者结果可以差很多

为什么要历史成分
----------------
用今天的24只去回测2019年是未来函数：有几家城商行是后来才进指数的。
这里用 tushare index_weight 的月度成分，某天取最近一期已公布的名单。

用法：
    python bank_rotation_data.py
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from download_common import to_vt_symbol                              # noqa: E402
from st_filter import require_st_periods, filter_st                   # noqa: E402


INDEX_CODE: str = "000951.CSI"            # 沪深300银行（tushare 代码）
BENCHMARK_VT: str = "000951.SSE"          # 存进实验室时用的代码

# A 股上市的全国性股份制商业银行
JOINT_STOCK: set[str] = {
    "600036.SSE",   # 招商银行
    "600000.SSE",   # 浦发银行
    "601998.SSE",   # 中信银行
    "601818.SSE",   # 光大银行
    "600015.SSE",   # 华夏银行
    "600016.SSE",   # 民生银行
    "601166.SSE",   # 兴业银行
    "000001.SZSE",  # 平安银行
    "601916.SSE",   # 浙商银行
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="银行股轮动数据准备")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def load_constituents(pro, start: str, end: str) -> pl.DataFrame:
    """月度成分名单 (date, vt_symbol)，date 为名单的公布日"""
    w: pd.DataFrame = pro.index_weight(
        index_code=INDEX_CODE, start_date=start.replace("-", ""), end_date=end.replace("-", "")
    )
    return pl.DataFrame({
        "list_date": [t.to_pydatetime() for t in pd.to_datetime(w["trade_date"])],
        "vt_symbol": [to_vt_symbol(c) for c in w["con_code"]],
    }).with_columns(pl.col("list_date").cast(pl.Datetime("us")))


def load_pb(pro, symbols: list[str], start: str, end: str) -> pl.DataFrame:
    """逐只拉日度市净率"""
    frames: list[pl.DataFrame] = []

    for i, vt_symbol in enumerate(symbols, 1):
        code, ex = vt_symbol.split(".")
        ts_code: str = f"{code}.{'SH' if ex == 'SSE' else 'SZ'}"

        d: pd.DataFrame = pro.daily_basic(
            ts_code=ts_code, start_date=start.replace("-", ""), end_date=end.replace("-", ""),
            fields="trade_date,pb",
        )
        if d is None or d.empty:
            continue

        frames.append(pl.DataFrame({
            "datetime": [t.to_pydatetime() for t in pd.to_datetime(d["trade_date"])],
            "vt_symbol": [vt_symbol] * len(d),
            "pb": d["pb"].astype(float).tolist(),
        }).with_columns(pl.col("datetime").cast(pl.Datetime("us"))))

        if i % 10 == 0:
            log(f"  市净率 {i}/{len(symbols)}")
        time.sleep(0.3)

    return pl.concat(frames).drop_nulls().filter(pl.col("pb") > 0)


def attach_membership(pb: pl.DataFrame, cons: pl.DataFrame) -> pl.DataFrame:
    """
    每个交易日只保留当时在指数里的股票

    用最近一期已公布的名单（list_date <= 当天）。join_asof 按日期向后找最近的名单，
    再看这只股票在不在那期名单里。
    """
    dates: pl.DataFrame = cons.select("list_date").unique().sort("list_date")

    day_list: pl.DataFrame = (
        pb.select("datetime").unique().sort("datetime")
        .join_asof(dates, left_on="datetime", right_on="list_date", strategy="backward")
        .drop_nulls()
    )

    members: pl.DataFrame = day_list.join(cons, on="list_date").select(["datetime", "vt_symbol"])

    return pb.join(members, on=["datetime", "vt_symbol"], how="inner")


def save_benchmark(lab_path: str, pro, start: str, end: str) -> None:
    """300银行指数日线存进实验室，作为回测基准"""
    from vnpy.alpha import AlphaLab
    from vnpy.trader.constant import Exchange, Interval
    from vnpy.trader.object import BarData

    d: pd.DataFrame = pro.index_daily(
        ts_code=INDEX_CODE, start_date=start.replace("-", ""), end_date=end.replace("-", "")
    ).sort_values("trade_date")

    bars: list[BarData] = []
    for r in d.itertuples(index=False):
        bars.append(BarData(
            symbol=BENCHMARK_VT.split(".")[0], exchange=Exchange.SSE,
            datetime=datetime.strptime(r.trade_date, "%Y%m%d"), interval=Interval.DAILY,
            open_price=r.open, high_price=r.high, low_price=r.low, close_price=r.close,
            volume=float(r.vol), turnover=float(r.amount) * 1000, open_interest=r.close,
            gateway_name="TUSHARE",
        ))

    AlphaLab(lab_path).save_bar_data(bars)
    log(f"基准 {BENCHMARK_VT}（300银行）{len(bars)} 根K线")


def main() -> None:
    args: argparse.Namespace = parse_args()

    import tushare as ts
    pro = ts.pro_api()

    cons: pl.DataFrame = load_constituents(pro, args.start, args.end)
    symbols: list[str] = sorted(cons["vt_symbol"].unique().to_list())
    log(f"成分名单 {cons['list_date'].n_unique()} 期，历史上出现过 {len(symbols)} 只")

    pb: pl.DataFrame = load_pb(pro, symbols, args.start, args.end)
    pb = attach_membership(pb, cons)

    # 硬性条件：剔除 ST
    pb = filter_st(pb, require_st_periods(args.lab))

    from vnpy.alpha import AlphaLab
    lab = AlphaLab(args.lab)

    for name, frame in [
        ("bank_pb_all", pb),
        ("bank_pb_joint", pb.filter(pl.col("vt_symbol").is_in(JOINT_STOCK))),
    ]:
        signal: pl.DataFrame = (
            frame.with_columns((-pl.col("pb")).alias("signal"))
            .select(["datetime", "vt_symbol", "signal"]).sort(["datetime", "vt_symbol"])
        )
        lab.save_signal(name, signal)

        per_day: float = signal.group_by("datetime").len()["len"].mean()
        last = signal.filter(pl.col("datetime") == signal["datetime"].max()).sort("signal", descending=True)
        log(f"信号 {name}：{signal.height:,} 行，平均每天 {per_day:.1f} 只候选，"
            f"最新最便宜 {last['vt_symbol'][0]}（PB {-last['signal'][0]:.3f}）")

    save_benchmark(args.lab, pro, args.start, args.end)


if __name__ == "__main__":
    main()
