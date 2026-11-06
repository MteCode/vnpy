"""
用 tushare 把实验室日线续到最新（miniQMT 停用后，替代 download_data_qmt.py）

流程
----
1. download_tushare_all.py：逐日拉 daily、adj_factor、daily_basic、stk_limit、suspend_d
   （stock_basic、trade_cal 每次都会先整表拉；当天的数据 20 点后才拉）
2. clean_daily.py --start <年份>：合成 clean/daily/<年>.parquet，后复权价 = 不复权价 × 复权因子
3. 实验室最后 RESPLICE_DAYS 个交易日起（--resplice-from 可指定）的K线换成 tushare 的，再追加新的
4. 指数（沪深300）用 tushare index_daily 按同样的方法拼接：回测的基准、export_qlib_data.py 的交易日历
   都取它，不续的话 Qlib 数据会停在指数的最后一天（2026-11-06 发现 qlib_cn_v3 因此停在 10-23）
5. 新股写合约配置，重建全市场股票池（按月，含新的月份）

为什么要重写最后几天，而不是只追加
----------------------------------
miniQMT 时期每晚增量下载，当天是除权日、QMT 还没更新分红数据时，写进去的后复权K线就没复权，
之后重新下载也盖不掉（save_bar_data 旧值恒胜）。2026-11-06 与 tushare 逐日核对：2016 年到
2026-09-22 的 1092 万个交易日只有约 200 天对不上，而 2026-09-23 起增量写入的有 388 天
（387 只）除权日没复权。tushare 当晚的复权因子也可能晚到，所以每次都重写最后几天，自愈。
首次切换用 --resplice-from 2026-09-21。

拼接口径（最要紧）
------------------
实验室历史是 QMT 等比后复权，tushare 后复权与它相差 0.05% 以内，但不是 0。直接拼会在接缝处
留下一个小跳空，因子里的收益率、均线都会受影响。所以每只股票取接缝之前的重叠日（两边都有的
最后 OVERLAP_DAYS 个交易日），用最后一个重叠日的收盘价比值把 tushare K线缩放到实验室口径，并核对：
    - 重叠日收盘价比值的离散 ≤ MAX_RATIO_SPREAD（超了说明两边复权不一致，例如漏了除权）
    - 不复权收盘价（open_interest）与 tushare 收盘价一致（≤ 0.5%）
    - 成交量单位一致（都是股，比值在 0.98~1.02）
任何一项不过就不动这只股票，列在报告里，退出码非 0。接缝之前没有重叠日的、接缝之后实验室有而
tushare 没有的K线，同样不动。

实验室没有的股票：只为在实验室最后一天之后上市的新股建文件（不缩放，上市首日两边的复权
因子都是 1）。在实验室时间范围内就存在、实验室却没有的，只报告不补：补进去会改变历史股票池，
历史信号与当时实盘算出的对不上（截断测试不过）。

停牌日不写K线（与 QMT 一致，回测引擎据此判定停牌不成交）。接缝之前的K线一根不动；被换掉的旧K线
备份到 <lab>/backup_<时间>/daily_replaced.parquet，运行记录写 <lab>/log/update_lab_<时间>.json。

用法：
    python update_lab_tushare.py --dry-run                            # 下载、清洗、核对拼接，不写实验室
    python update_lab_tushare.py --resplice-from 2026-09-21           # 首次：换掉 miniQMT 增量写入的K线
    python update_lab_tushare.py                                      # 每天：重写最后 5 天，续到最新
    python update_lab_tushare.py --skip-download                      # tushare 已经下好了，只清洗和拼接
"""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from vnpy.alpha import AlphaLab, logger

HERE: Path = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from download_common import build_universe_components, lab_stock_symbols, save_contract_settings   # noqa: E402

DAILY_APIS: list[str] = ["daily", "adj_factor", "daily_basic", "stk_limit", "suspend_d"]
OVERLAP_DAYS: int = 5
RESPLICE_DAYS: int = 5
MAX_RATIO_SPREAD: float = 0.003
MAX_RAW_CLOSE_DIFF: float = 0.005
VOLUME_RATIO_RANGE: tuple[float, float] = (0.98, 1.02)
BAR_COLUMNS: list[str] = ["datetime", "open", "high", "low", "close", "volume", "turnover", "open_interest"]
# 实验室里的指数 → tushare 代码
INDEXES: dict[str, str] = {"000300.SSE": "000300.SH"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="用 tushare 把实验室日线续到最新")
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    p.add_argument("--tushare", default=r"D:\WorkSpace\alpha_lab\tushare")
    p.add_argument("--clean", default=r"D:\WorkSpace\alpha_lab\clean")
    p.add_argument("--universe", default="ASHARE")
    p.add_argument("--end", default="", help="最多续到这一天（YYYY-MM-DD），默认不限")
    p.add_argument("--resplice-from", default="",
                   help=f"实验室从这一天（YYYY-MM-DD）起的K线换成 tushare；默认实验室最后 {RESPLICE_DAYS} 个交易日")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run(cmd: list[str]) -> None:
    logger.info("运行：" + " ".join(Path(c).name if i == 1 else c for i, c in enumerate(cmd)))
    proc = subprocess.run(cmd, cwd=HERE)
    if proc.returncode != 0:
        raise RuntimeError(f"{Path(cmd[1]).name} 失败，退出码 {proc.returncode}")


def lab_last_dates(lab: AlphaLab) -> dict[str, datetime]:
    """实验室每只个股最后一根K线的日期"""
    out: dict[str, datetime] = {}
    for sym in lab_stock_symbols(lab):
        dt = pl.read_parquet(lab.daily_path / f"{sym}.parquet", columns=["datetime"])["datetime"]
        if len(dt):
            out[sym] = dt.max()
    return out


def load_clean_bars(clean: Path, years: list[int]) -> pl.DataFrame:
    """
    清洗后的日线转成实验室格式（带 vt_symbol、board）；无成交、价格缺失的日子不要

    不按 suspended 剔：tushare 停复牌表把盘中临时停牌（新股首日涨幅触发、退市整理期等）也记成
    停牌，那些天是有成交的，QMT 有K线。全天停牌的日子 tushare 日线本来就没有这一行。
    """
    cols: list[str] = ["date", "vt_symbol", "board", "open_hfq", "high_hfq", "low_hfq",
                       "close_hfq", "close", "volume", "amount"]
    frames: list[pl.DataFrame] = [pl.read_parquet(clean / "daily" / f"{y}.parquet", columns=cols)
                                  for y in years if (clean / "daily" / f"{y}.parquet").exists()]
    if not frames:
        raise RuntimeError(f"{clean / 'daily'} 下没有 {years} 年的清洗数据")
    return (
        pl.concat(frames)
        .filter((pl.col("volume") > 0) & pl.col("open_hfq").is_not_null() & pl.col("close").is_not_null())
        .select(
            "vt_symbol", "board",
            pl.col("date").cast(pl.Datetime("us")).alias("datetime"),
            pl.col("open_hfq").alias("open"),
            pl.col("high_hfq").alias("high"),
            pl.col("low_hfq").alias("low"),
            pl.col("close_hfq").alias("close"),
            pl.col("volume").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64).alias("turnover"),
            pl.col("close").cast(pl.Float64).alias("open_interest"),
        )
        .unique(["vt_symbol", "datetime"], keep="last")
        .sort(["vt_symbol", "datetime"])
    )


def splice(old: pl.DataFrame, new: pl.DataFrame, since: datetime) -> tuple[pl.DataFrame | None, str, int]:
    """
    实验室 old 里 since 及以后的K线换成 new（tushare 口径），按 since 之前的重叠日缩放到实验室口径

    返回 (拼好的整段K线, 问题说明, 改动了的旧K线数)。有问题时第一项为 None；没有变化时第一项为 old。
    since 之前的K线一根不动；since 之后 old 有、new 没有的日子视为问题（不知道该信哪边）。
    """
    keep: pl.DataFrame = old.filter(pl.col("datetime") < since)
    redo: pl.DataFrame = old.filter(pl.col("datetime") >= since)
    tail: pl.DataFrame = new.filter(pl.col("datetime") >= since)
    if tail.is_empty():
        return (old, "", 0) if redo.is_empty() else (None, f"tushare 缺 {redo.height} 根K线", 0)

    missing: int = redo.join(tail, on="datetime", how="anti").height
    if missing:
        return None, f"tushare 缺 {missing} 根实验室有的K线", 0

    if keep.is_empty():
        scale: float = 1.0                       # 接缝之后才上市：上市首日两边复权因子都是 1
        first = redo.head(1).join(tail.select("datetime", pl.col("close").alias("c2")), on="datetime")
        if first.height and abs(float(first["close"][0] / first["c2"][0]) - 1) > MAX_RATIO_SPREAD:
            return None, "上市首日两边价格不一致", 0
    else:
        both: pl.DataFrame = (
            keep.select("datetime", "close", "volume", "open_interest")
            .join(new.select("datetime", pl.col("close").alias("c2"), pl.col("volume").alias("v2"),
                             pl.col("open_interest").alias("raw2")), on="datetime")
            .sort("datetime").tail(OVERLAP_DAYS)
        )
        if both.is_empty():
            return None, "接缝之前没有重叠日", 0

        ratio: pl.Series = both["close"] / both["c2"]
        scale = float(ratio[-1])
        spread: float = float((ratio / scale - 1).abs().max())
        raw_diff: float = float((both["open_interest"] / both["raw2"] - 1).abs().max())
        vol_ratio: float = float((both["volume"] / both["v2"]).median())
        if spread > MAX_RATIO_SPREAD:
            return None, f"接缝前重叠日复权比值离散 {spread:.3%}", 0
        if raw_diff > MAX_RAW_CLOSE_DIFF:
            return None, f"不复权收盘价差 {raw_diff:.2%}", 0
        if not VOLUME_RATIO_RANGE[0] <= vol_ratio <= VOLUME_RATIO_RANGE[1]:
            return None, f"成交量比值 {vol_ratio:.3f}（单位不一致？）", 0

    tail = tail.with_columns(*[(pl.col(c) * scale) for c in ("open", "high", "low", "close")]).select(old.columns)
    diff: pl.Series = (
        redo.join(tail.select("datetime", pl.col("close").alias("c2")), on="datetime")
        .select((pl.col("close") / pl.col("c2") - 1).abs())
        .to_series()
    )
    if tail.height == redo.height and (diff.is_empty() or float(diff.max()) < 1e-9):
        return old, "", 0
    return pl.concat([keep, tail]), "", int((diff > MAX_RATIO_SPREAD).sum())


def index_bars(raw: pl.DataFrame) -> pl.DataFrame:
    """tushare index_daily 转实验室格式：vol 手 → 股，amount 千元 → 元，open_interest 存收盘价（指数不复权）"""
    return raw.select(
        pl.col("trade_date").str.strptime(pl.Datetime("us"), "%Y%m%d").alias("datetime"),
        *[pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close")],
        (pl.col("vol").cast(pl.Float64) * 100).alias("volume"),
        (pl.col("amount").cast(pl.Float64) * 1000).alias("turnover"),
        pl.col("close").cast(pl.Float64).alias("open_interest"),
    ).sort("datetime")


def fetch_index(ts_code: str, start: datetime, end: datetime) -> pl.DataFrame:
    """tushare 指数日线（token 用 tushare 自己保存的）"""
    import tushare as ts
    df = ts.pro_api().index_daily(ts_code=ts_code, start_date=f"{start:%Y%m%d}", end_date=f"{end:%Y%m%d}")
    if df is None or df.empty:
        return pl.DataFrame(schema={c: (pl.Datetime("us") if c == "datetime" else pl.Float64) for c in BAR_COLUMNS})
    return index_bars(pl.from_pandas(df))


def seam(old: pl.DataFrame, since: datetime) -> datetime:
    """接缝日：文件最后一天早于 since 的（例如很久没续的指数），从它最后一天的次日起接，中间不能空"""
    if old.is_empty():
        return since
    return min(since, old["datetime"].max() + timedelta(days=1))


def write_atomic(df: pl.DataFrame, path: Path) -> None:
    tmp: Path = path.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def main() -> int:
    args: argparse.Namespace = parse_args()
    lab = AlphaLab(args.lab)
    lab_path, clean = Path(args.lab), Path(args.clean)

    logger.info("读取实验室各股票最后日期")
    lasts: dict[str, datetime] = lab_last_dates(lab)
    lab_end: datetime = max(lasts.values())
    logger.info(f"实验室 {len(lasts)} 只个股，最后一天 {lab_end:%Y-%m-%d}")

    if not args.skip_download:
        start: str = (lab_end - timedelta(days=40)).strftime("%Y%m%d")
        run([sys.executable, str(HERE / "download_tushare_all.py"), "--out", args.tushare,
             "--start", start, "--only", *DAILY_APIS])
    clean_from: int = lab_end.year
    run([sys.executable, str(HERE / "clean_daily.py"), "--tushare", args.tushare, "--lab", args.lab,
         "--out", args.clean, "--start", str(clean_from)])

    years: list[int] = list(range(clean_from - 1, datetime.now().year + 1))
    bars: pl.DataFrame = load_clean_bars(clean, years)
    if args.end:
        bars = bars.filter(pl.col("datetime") <= datetime.strptime(args.end, "%Y-%m-%d"))
    boards: set[str] = set(bars.filter(pl.col("vt_symbol").is_in(list(lasts)))["board"].unique())
    bars = bars.filter(pl.col("board").is_in(list(boards)))
    data_end: datetime = bars["datetime"].max()
    days: list[datetime] = sorted(d for d in bars["datetime"].unique().to_list() if d <= lab_end)
    since: datetime = (datetime.strptime(args.resplice_from, "%Y-%m-%d") if args.resplice_from
                       else days[-RESPLICE_DAYS])
    logger.info(f"清洗数据到 {data_end:%Y-%m-%d}，板块 {sorted(boards)}；实验室 {since:%Y-%m-%d} 起的K线换成 tushare")

    created: list[str] = []
    problems: dict[str, str] = {}
    unknown: list[str] = []
    corrected: dict[str, int] = {}
    replaced: list[pl.DataFrame] = []
    pending: dict[str, pl.DataFrame] = {}
    new_rows: int = 0

    for (sym,), part in bars.partition_by("vt_symbol", as_dict=True).items():
        part = part.select(BAR_COLUMNS)
        path: Path = lab.daily_path / f"{sym}.parquet"
        if sym in lasts:
            old: pl.DataFrame = pl.read_parquet(path)
            merged, problem, n_corrected = splice(old, part, seam(old, since))
            if merged is None:
                problems[sym] = problem
                continue
            if merged is old:
                continue
            pending[sym] = merged
            replaced.append(old.filter(pl.col("datetime") >= seam(old, since)).with_columns(pl.lit(sym).alias("vt_symbol")))
            new_rows += merged.height - old.height
            if n_corrected:
                corrected[sym] = n_corrected
        elif part["datetime"].min() > lab_end:
            pending[sym] = part
            created.append(sym)
            new_rows += part.height
        else:
            unknown.append(sym)

    for vt, ts_code in INDEXES.items():
        path = lab.daily_path / f"{vt}.parquet"
        if not path.exists():
            continue
        old = pl.read_parquet(path)
        cut: datetime = seam(old, since)
        merged, problem, _ = splice(old, fetch_index(ts_code, cut - timedelta(days=30), data_end), cut)
        if merged is None:
            problems[vt] = problem
        elif merged is not old:
            pending[vt] = merged
            replaced.append(old.filter(pl.col("datetime") >= cut).with_columns(pl.lit(vt).alias("vt_symbol")))
            logger.info(f"指数 {vt} 续到 {merged['datetime'].max():%Y-%m-%d}")

    logger.info(f"改写 {len(pending) - len(created)} 只、新股 {len(created)} 只，净增 {new_rows:,} 根K线；"
                f"修正了实验室错误K线的 {len(corrected)} 只（共 {sum(corrected.values())} 根，与 tushare 差超过 "
                f"{MAX_RATIO_SPREAD:.1%}）；拼接核对不过 {len(problems)} 只；实验室没有、不是新股的 {len(unknown)} 只（不补）")
    for sym, problem in sorted(problems.items())[:30]:
        logger.warning(f"  不写 {sym}：{problem}")
    if unknown:
        logger.warning(f"  实验室没有、不是新股：{unknown[:20]}")
    if created:
        logger.info(f"  新股：{created[:30]}")

    if args.dry_run:
        logger.info("--dry-run：不写实验室")
        return 1 if problems else 0

    stamp: str = f"{datetime.now():%Y%m%d_%H%M%S}"
    backup: Path = lab_path / f"backup_{stamp}"
    backup.mkdir()
    shutil.copytree(lab_path / "component", backup / "component")
    shutil.copy2(lab_path / "contract.json", backup / "contract.json")
    if replaced:
        pl.concat(replaced).write_parquet(backup / "daily_replaced.parquet")
    (lab_path / "log").mkdir(exist_ok=True)
    manifest: Path = lab_path / "log" / f"update_lab_{stamp}.json"
    manifest.write_text(json.dumps({"lab_end_before": lab_end.strftime("%Y-%m-%d"), "since": since.strftime("%Y-%m-%d"),
                                    "data_end": data_end.strftime("%Y-%m-%d"), "created": created,
                                    "corrected": corrected, "problems": problems},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    for sym, df in pending.items():
        write_atomic(df, lab.daily_path / f"{sym}.parquet")
    logger.info(f"已写入；运行记录 {manifest}；被换掉的旧K线、成分股与合约配置备份在 {backup}")

    if created:
        save_contract_settings(lab, created)
    components: dict[str, list[str]] = build_universe_components(lab, lab_stock_symbols(lab), args.universe)
    lab.save_component_data(args.universe, components)
    logger.info(f"全市场股票池已重建：{len(components)} 个月份，最新 {max(components)} 有 "
                f"{len(components[max(components)])} 只")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
