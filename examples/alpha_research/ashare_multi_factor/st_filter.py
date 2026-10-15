"""
ST 股票过滤

硬性条件：所有策略研究、训练、回测与实盘都必须剔除 ST 股票。

为什么要时点数据
----------------
回测和训练里判断"某天某只股票是不是 ST"，必须用那一天的状态，
不能拿今天的 ST 名单去回填历史——那是未来函数：一只 2024 年才
戴帽的股票，2021 年时是正常股票，当时完全可以买；反过来，2021 年
戴帽、2023 年摘帽的股票，2021 年就必须剔除，哪怕今天它已经正常了。

数据来自 tushare 的 namechange（曾用名）：每次更名都有起止日期，
名称里带 ST 的那些区间就是戴帽期。

什么算 ST
---------
名称里含 "ST" 的都算，覆盖 ST、*ST、SST、S*ST。名称里含 "退" 的
（退市整理期）也一并剔除——风险比 ST 更高，而且同样不该买。

为什么缺数据就报错而不是放行
----------------------------
这是硬性条件。ST 数据缺失时如果静默放行，训练出的信号会把 ST 股
排进前列，第二天实盘就可能买进去，而且没有任何报错。所以
require_st_periods 在文件不存在或为空时直接抛异常。
"""

from datetime import datetime
from pathlib import Path

import polars as pl


ST_FILENAME: str = "st_periods.parquet"

# 区间没有结束日期表示至今仍是该名称
OPEN_END: str = "2099-12-31"


def is_st_name(name: str | None) -> bool:
    """按证券简称判断是否为 ST 或退市整理股"""
    if not name:
        return False

    upper: str = name.upper()

    return "ST" in upper or "退" in name


def get_st_path(lab_path: str | Path) -> Path:
    """ST 区间文件的路径"""
    return Path(lab_path) / "st" / ST_FILENAME


def load_st_periods(lab_path: str | Path) -> pl.DataFrame:
    """
    读取 ST 区间表

    Returns
    -------
    pl.DataFrame
        vt_symbol, start, end 三列，start/end 为 Datetime，区间两端都包含
    """
    path: Path = get_st_path(lab_path)

    if not path.exists():
        return pl.DataFrame(schema={
            "vt_symbol": pl.Utf8, "start": pl.Datetime, "end": pl.Datetime
        })

    return pl.read_parquet(path)


def require_st_periods(lab_path: str | Path) -> pl.DataFrame:
    """
    读取 ST 区间表，缺失即报错

    硬性条件不能静默放行：没有 ST 数据就训练，信号会把 ST 股排进前列。
    """
    periods: pl.DataFrame = load_st_periods(lab_path)

    if periods.is_empty():
        raise RuntimeError(
            f"缺少 ST 数据：{get_st_path(lab_path)}。剔除 ST 是硬性条件，"
            f"先运行 python download_st_data.py --lab {lab_path}"
        )

    return periods


def filter_st(df: pl.DataFrame, periods: pl.DataFrame) -> pl.DataFrame:
    """
    剔除 df 中处于 ST 区间的 (datetime, vt_symbol) 行

    df 至少要有 datetime 与 vt_symbol 两列。
    """
    if df.is_empty() or periods.is_empty():
        return df

    flagged: pl.DataFrame = (
        df.select(["datetime", "vt_symbol"])
        .join(periods, on="vt_symbol", how="inner")
        .filter((pl.col("datetime") >= pl.col("start")) & (pl.col("datetime") <= pl.col("end")))
        .select(["datetime", "vt_symbol"])
        .unique()
    )

    if flagged.is_empty():
        return df

    return df.join(flagged, on=["datetime", "vt_symbol"], how="anti")


def filter_st_next_day(signal: pl.DataFrame, periods: pl.DataFrame) -> pl.DataFrame:
    """
    剔除信号日或下一个交易日处于 ST 的行

    回测在 t 日收盘按信号下单、t+1 日成交。t 日还不是 ST、t+1 日戴帽的股票，
    只按 t 日剔除会在 t+1 买进一只 ST——回测里实际发生过。戴帽在前一晚就已公告，
    实盘下单前按名称也能识别，所以按 t+1 的状态剔除不是未来函数。
    下一个交易日取信号里出现的下一个日期。
    """
    if signal.is_empty() or periods.is_empty():
        return signal

    days: pl.DataFrame = signal.select(pl.col("datetime").unique().sort())
    days = days.with_columns(pl.col("datetime").shift(-1).alias("next_dt"))
    with_next: pl.DataFrame = signal.join(days, on="datetime", how="left")

    out: pl.DataFrame = filter_st(with_next, periods)
    probe: pl.DataFrame = out.select(pl.col("next_dt").alias("datetime"), "vt_symbol").drop_nulls()
    st_next: pl.DataFrame = probe.join(filter_st(probe, periods), on=["datetime", "vt_symbol"], how="anti")
    st_next = st_next.rename({"datetime": "next_dt"})
    return out.join(st_next, on=["next_dt", "vt_symbol"], how="anti").drop("next_dt")


def count_st(df: pl.DataFrame, periods: pl.DataFrame) -> int:
    """df 中处于 ST 区间的行数，用于日志"""
    return df.height - filter_st(df, periods).height


def st_symbols_on(periods: pl.DataFrame, date: str | datetime) -> set[str]:
    """某一天处于 ST 状态的股票"""
    if isinstance(date, str):
        date = datetime.strptime(date[:10], "%Y-%m-%d")

    hit: pl.DataFrame = periods.filter(
        (pl.col("start") <= date) & (pl.col("end") >= date)
    )

    return set(hit["vt_symbol"])


def apply_st_filter(dataset, lab_path: str | Path) -> tuple[int, int]:
    """
    从已完成 process_data 的数据集中剔除 ST 股票的行

    learn_df（算因子 IC 用）和 infer_df（合成信号用）都要剔除：
    只剔除 infer_df 的话 ST 股不会出现在信号里，但因子权重是在含 ST 的
    截面上学出来的，ST 股的极端收益会扭曲 IC。

    剔除发生在 process_data 之后，所以标签的截面标准化里还含有 ST 股。
    影响很小：IC 计算和信号合成都会在剔除后的截面上重新做排序归一化
    （factor_signal.cs_rank_normalize），真正参与比较的是剔除后的排名。

    Returns
    -------
    tuple[int, int]
        (learn_df 剔除行数, infer_df 剔除行数)
    """
    periods: pl.DataFrame = require_st_periods(lab_path)

    learn_before: int = dataset.learn_df.height
    infer_before: int = dataset.infer_df.height

    dataset.learn_df = filter_st(dataset.learn_df, periods)
    dataset.infer_df = filter_st(dataset.infer_df, periods)

    return learn_before - dataset.learn_df.height, infer_before - dataset.infer_df.height
