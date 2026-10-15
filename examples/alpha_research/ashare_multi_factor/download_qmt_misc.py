"""
miniQMT 的非行情数据：财务、股本、除权、板块成分、合约信息

    财务     Balance / Income / CashFlow / Capital（股本变动）/ HolderNum /
             Top10Holder / Top10FlowHolder / PershareIndex，按公告时间口径
             （report_type=announce_time），带 m_anntime，可与 tushare 交叉核对
    除权     每次分红送转的明细与除权因子
    板块     全部板块（申万一二三级行业、指数成分、概念等 7000 多个）当天的成分快照。
             QMT 只给当前成分，不给历史，所以要每天存一份才能攒出时点数据
    合约     上市日期、流通股本、总股本、涨跌停价等当天快照

全市场（沪深京A股），含 ST、科创板、北交所——数据层不筛选。

输出：
    <out>/qmt_fin/<表名>/<vt_symbol>.parquet
    <out>/qmt_divid/<vt_symbol>.parquet
    <out>/qmt_sector/YYYYMMDD.parquet          （sector, vt_symbol）
    <out>/qmt_instrument/YYYYMMDD.parquet

财务逐只下载约 3 秒，已下过且不超过 --refresh-days 天的跳过；到 --deadline 停。

用法：
    python download_qmt_misc.py
    python download_qmt_misc.py --skip-fin        # 只存板块、合约、除权快照（几分钟）
"""

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from download_common import to_vt_symbol                              # noqa: E402

TABLES: list[str] = ["Balance", "Income", "CashFlow", "Capital", "HolderNum",
                     "Top10Holder", "Top10FlowHolder", "PershareIndex"]
LOG_FILE: Path | None = None


def log(msg: str) -> None:
    line: str = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    print(line, flush=True)
    if LOG_FILE:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="miniQMT 财务、股本、除权、板块、合约数据")
    parser.add_argument("--out", default=r"D:\WorkSpace\alpha_lab\qmt")
    parser.add_argument("--deadline", default="08:30")
    parser.add_argument("--refresh-days", type=int, default=7)
    parser.add_argument("--skip-fin", action="store_true")
    return parser.parse_args()


def save(df: pd.DataFrame | pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out: pl.DataFrame = df if isinstance(df, pl.DataFrame) else pl.from_pandas(
        df.astype({c: "string" for c in df.columns if df[c].dtype == object}))
    tmp: Path = path.with_suffix(".tmp")
    out.write_parquet(tmp, compression="zstd")
    tmp.replace(path)


def snapshot_sectors(xtdata, out: Path, today: str) -> None:
    """全部板块的当天成分"""
    sectors: list[str] = xtdata.get_sector_list()
    rows: list[tuple[str, str]] = []
    for i, s in enumerate(sectors, 1):
        for code in xtdata.get_stock_list_in_sector(s):
            rows.append((s, code))
        if i % 1000 == 0:
            log(f"  板块 {i}/{len(sectors)}")
    df = pl.DataFrame(rows, schema=["sector", "code"], orient="row")
    save(df, out / "qmt_sector" / f"{today}.parquet")
    log(f"板块快照：{len(sectors)} 个板块，{df.height:,} 条成分")


def snapshot_instruments(xtdata, out: Path, codes: list[str], today: str) -> None:
    rows: list[dict] = []
    for code in codes:
        d: dict | None = xtdata.get_instrument_detail(code)
        if d:
            rows.append({"code": code, **{k: (str(v) if isinstance(v, (dict, list)) else v) for k, v in d.items()}})
    save(pd.DataFrame(rows), out / "qmt_instrument" / f"{today}.parquet")
    log(f"合约快照：{len(rows)} 只")


def save_divid(xtdata, out: Path, codes: list[str]) -> None:
    n: int = 0
    for code in codes:
        df = xtdata.get_divid_factors(code)
        if df is not None and not df.empty:
            save(df.reset_index(names="date"), out / "qmt_divid" / f"{to_vt_symbol(code)}.parquet")
            n += 1
    log(f"除权：{n} 只有分红送转记录")


def save_fin(xtdata, out: Path, codes: list[str], refresh_days: int, deadline: datetime) -> None:
    fresh: float = time.time() - refresh_days * 86400
    marker: Path = out / "qmt_fin" / "Capital"
    todo: list[str] = [c for c in codes
                       if not (p := marker / f"{to_vt_symbol(c)}.parquet").exists() or p.stat().st_mtime < fresh]
    log(f"财务：待下载 {len(todo)} 只（共 {len(codes)} 只）")

    t0: float = time.time()
    for i, code in enumerate(todo, 1):
        if datetime.now() >= deadline:
            log(f"财务：到截止时间停止，剩余 {len(todo) - i + 1} 只，下次接着下")
            return
        try:
            xtdata.download_financial_data2([code], table_list=TABLES, start_time="", end_time="")
            data: dict = xtdata.get_financial_data([code], table_list=TABLES, start_time="", end_time="",
                                                   report_type="announce_time").get(code, {})
        except Exception as e:                                        # noqa: BLE001
            log(f"  {code} 财务失败：{e}")
            continue
        vt: str = to_vt_symbol(code)
        # Capital 最后写：它是"这只下完了"的标记，中途中断不会被误判为已完成
        for table in sorted(TABLES, key=lambda t: t == "Capital"):
            df = data.get(table)
            save(df if df is not None else pd.DataFrame(), out / "qmt_fin" / table / f"{vt}.parquet")
        if i % 200 == 0:
            avg: float = (time.time() - t0) / i
            log(f"  财务 {i}/{len(todo)}  平均 {avg:.1f}s/只  剩余约 {avg * (len(todo) - i) / 3600:.1f} 小时")
    log(f"财务：完成 {len(todo)} 只，用时 {(time.time() - t0) / 60:.0f} 分钟")


def main() -> None:
    global LOG_FILE
    args: argparse.Namespace = parse_args()
    out: Path = Path(args.out)
    (out / "log").mkdir(parents=True, exist_ok=True)
    LOG_FILE = out / "log" / f"qmt_misc_{datetime.now():%Y%m%d}.log"

    hh, mm = (int(x) for x in args.deadline.split(":"))
    now: datetime = datetime.now()
    deadline: datetime = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += timedelta(days=1)

    from xtquant import xtdata                                        # type: ignore
    xtdata.enable_hello = False

    today: str = now.strftime("%Y%m%d")
    codes: list[str] = sorted(set(xtdata.get_stock_list_in_sector("沪深京A股")))
    log(f"沪深京A股 {len(codes)} 只，截止 {deadline:%m-%d %H:%M}")

    snapshot_sectors(xtdata, out, today)
    snapshot_instruments(xtdata, out, codes, today)
    save_divid(xtdata, out, codes)
    if not args.skip_fin:
        save_fin(xtdata, out, codes, args.refresh_days, deadline)


if __name__ == "__main__":
    main()
