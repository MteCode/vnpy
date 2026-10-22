"""
把已退市股票补进实验室，消除幸存者偏差

实验室的日线来自 QMT，QMT 的全市场板块只列当前上市的股票，退市股一只都没有。
回测和滚动训练因此只在"活下来的股票"里选股：退市前一路下跌、最后归零的那些
从来不会出现在股票池里，小市值、低价、反转这类因子的效果被高估。

数据来自清洗后的 tushare 日线（clean_daily.py 的输出）：
    后复权 OHLC  = 不复权价 × 复权因子，与 QMT 后复权实测相差 0.05% 以内
    volume       = 股（tushare 原始单位是手，清洗时已换算）
    turnover     = 元
    open_interest = 当天不复权收盘价（与实验室约定一致，策略按它算真实股数）
停牌日不写K线（与 QMT 一致：停牌日没有K线，回测引擎据此判定停牌不成交）。

ST 区间表（st/st_periods.parquet）已经包含退市股的戴帽记录，补数据前后都会核对：
清洗数据里是 ST 的交易日，ST 区间表里必须也是，否则报错退出（剔除 ST 是硬性条件）。

只新建缺失的文件，不改已有文件。改动前把成分股与合约配置备份到 <lab>/backup_<时间>/。

用法：
    python add_delisted.py --dry-run        # 只列出要补的股票
    python add_delisted.py                  # 补数据、写合约配置、重建全市场股票池
"""

import argparse
import shutil
import sys
from datetime import date, datetime
from pathlib import Path

import polars as pl

from vnpy.alpha import AlphaLab, logger

sys.path.insert(0, str(Path(__file__).parent))

from download_common import build_universe_components, lab_stock_symbols, save_contract_settings   # noqa: E402
from st_filter import require_st_periods                                                         # noqa: E402

COLUMNS: list[str] = [
    "date", "vt_symbol", "board", "list_status", "suspended", "is_st",
    "open_hfq", "high_hfq", "low_hfq", "close_hfq", "close", "volume", "amount",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="把已退市股票补进实验室")
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    p.add_argument("--clean", default=r"D:\WorkSpace\alpha_lab\clean")
    p.add_argument("--universe", default="ASHARE")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def load_delisted(lab: AlphaLab, clean: Path, start: date) -> pl.DataFrame:
    """清洗数据里已退市、实验室里没有的股票，从实验室起始日起的全部交易日"""
    years: range = range(start.year, datetime.now().year + 1)
    df: pl.DataFrame = pl.concat([
        pl.read_parquet(clean / "daily" / f"{y}.parquet", columns=COLUMNS)
        for y in years if (clean / "daily" / f"{y}.parquet").exists()
    ]).filter(pl.col("date") >= start)

    existing: set[str] = {p.stem for p in lab.daily_path.glob("*.parquet")}
    boards: set[str] = set(df.filter(pl.col("vt_symbol").is_in(list(existing)))["board"].unique())

    # 只补实验室已有的板块（实验室没有北交所，就不补北交所的退市股）
    return df.filter(
        (pl.col("list_status") == "D")
        & pl.col("board").is_in(list(boards))
        & ~pl.col("vt_symbol").is_in(list(existing))
    )


def check_st(df: pl.DataFrame, periods: pl.DataFrame) -> None:
    """清洗数据里的 ST 交易日必须都在 ST 区间表里"""
    days = df.select(["vt_symbol", "date", "is_st"]).unique()
    hit = (
        days.join(periods, on="vt_symbol", how="left")
        .with_columns(((pl.col("date") >= pl.col("start").dt.date())
                       & (pl.col("date") <= pl.col("end").dt.date())).fill_null(False).alias("in_period"))
        .group_by(["vt_symbol", "date"])
        .agg(pl.col("in_period").any(), pl.col("is_st").first())
    )
    bad: pl.DataFrame = hit.filter(pl.col("is_st") != pl.col("in_period"))
    if not bad.is_empty():
        raise RuntimeError(
            f"退市股的 ST 记录与 ST 区间表不一致：{bad.height} 个交易日，"
            f"例如 {bad.head(5).to_dicts()}。先运行 download_st_data.py 刷新 ST 区间"
        )
    logger.info(f"ST 核对通过：{days.height:,} 个交易日，其中 ST {int(days['is_st'].sum()):,} 个")


def to_bars(df: pl.DataFrame) -> pl.DataFrame:
    """转成实验室日线格式；停牌、无成交、价格缺失的日子不写"""
    return (
        df.filter(~pl.col("suspended") & (pl.col("volume") > 0)
                  & pl.col("open_hfq").is_not_null() & pl.col("close").is_not_null())
        .select(
            pl.col("date").cast(pl.Datetime("us")).alias("datetime"),
            pl.col("open_hfq").alias("open"),
            pl.col("high_hfq").alias("high"),
            pl.col("low_hfq").alias("low"),
            pl.col("close_hfq").alias("close"),
            pl.col("volume").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64).alias("turnover"),
            pl.col("close").alias("open_interest"),
        )
        .sort("datetime")
    )


def backup(lab_path: Path) -> Path:
    folder: Path = lab_path / f"backup_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir()
    shutil.copytree(lab_path / "component", folder / "component")
    shutil.copy2(lab_path / "contract.json", folder / "contract.json")
    return folder


def main() -> int:
    args: argparse.Namespace = parse_args()
    lab = AlphaLab(args.lab)
    lab_path = Path(args.lab)

    start: date = pl.read_parquet(lab.daily_path / "600000.SSE.parquet", columns=["datetime"])["datetime"].min().date()
    df: pl.DataFrame = load_delisted(lab, Path(args.clean), start)
    symbols: list[str] = sorted(df["vt_symbol"].unique())

    summary = (df.group_by("vt_symbol")
               .agg(pl.col("board").last(), pl.col("date").min().alias("first"), pl.col("date").max().alias("last"),
                    pl.col("is_st").last().alias("st_at_end"))
               .sort("last"))
    logger.info(f"实验室起始 {start}；要补的退市股 {len(symbols)} 只")
    with pl.Config(tbl_rows=10):
        print(summary.group_by("board").len())
        print(summary.group_by(pl.col("last").dt.year().alias("退市年份")).len().sort("退市年份"))
        print(f"退市前最后一天是 ST 的：{int(summary['st_at_end'].sum())} 只，"
              f"不是 ST 的（吸收合并、面值退市等）：{int((~summary['st_at_end']).sum())} 只")

    check_st(df, require_st_periods(args.lab))

    if args.dry_run or not symbols:
        return 0

    folder: Path = backup(lab_path)
    logger.info(f"已备份成分股与合约配置到 {folder}")

    rows: int = 0
    for sym, part in df.partition_by("vt_symbol", as_dict=True).items():
        path: Path = lab.daily_path / f"{sym[0]}.parquet"
        if path.exists():
            raise RuntimeError(f"{path} 已存在，不覆盖")
        bars: pl.DataFrame = to_bars(part)
        if bars.is_empty():
            continue
        bars.write_parquet(path)
        rows += bars.height
    logger.info(f"写入 {len(symbols)} 只退市股日线，共 {rows:,} 根K线")

    save_contract_settings(lab, symbols)

    components: dict[str, list[str]] = build_universe_components(lab, lab_stock_symbols(lab), args.universe)
    lab.save_component_data(args.universe, components)
    logger.info(f"全市场股票池已重建：{len(components)} 个月份")
    return 0


if __name__ == "__main__":
    sys.exit(main())
