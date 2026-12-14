"""
把 QMT 本地分钟线文件（datadir/<市场>/<60|300>/<代码>.DAT）续接进数据仓库

miniQMT 停用后 download_minute_qmt.py 用不了，仓库的分钟线停在 2026-10-16。现在的办法：
在 QMT「数据管理」里下载 1 分钟 / 5 分钟线（QMT 服务器只留最近一年），再用本脚本把
文件里比仓库新的 K 线追加进去。只读 QMT 的文件，不连 QMT。

口径与仓库 <alpha_lab>/minute/<周期>/<vt_symbol>.parquet 相同（2026-11-11 逐根核对过）：
不复权，datetime 为 bar 结束时刻，volume 为手，amount 为元。

安全检查
--------
- 重叠部分的收盘价逐根比对，超过 1% 的 bar 对不上就不追加这只（多半是文件坏了或口径变了）
- 当天 15:30 以前不导入当天的 K 线；文件最后一天没到 15:00 的（盘中下载的半天）也不导，
  仓库里已有的这种半天会去掉，等下次下载完整了再补
- 重叠的 K 线以 QMT 文件为准（较新的下载）
- 仓库里没有的 K 线都补进来，不只是最后一根之后的：QMT 文件中间有断档时，以后下载了那段再跑一次就补上
- 2026-10-16 以后多数股票同时缺的交易日，日志里列出来（要在 QMT 里把那几天补下）

股票、指数写进 <alpha_lab>/minute/；ETF、可转债写进 <alpha_lab>/minute_etf_cb/，免得
清洗脚本把它们当股票处理。

用法：
    python import_qmt_minute.py                    # 股票和指数，1m + 5m
    python import_qmt_minute.py --kinds etf cb     # ETF 和可转债
"""

import argparse
import sys
from datetime import date, datetime, time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent.parent / "ashare_t0"))

from qmt_dat import DATADIR, PERIODS, read_bars                      # noqa: E402

COLUMNS: list[str] = ["datetime", "open", "high", "low", "close", "volume", "amount"]
INDEXES: set[str] = {"000001.SH", "000016.SH", "000300.SH", "000905.SH", "000852.SH", "000688.SH",
                     "399001.SZ", "399006.SZ"}
SUFFIX: dict[str, str] = {"SH": "SSE", "SZ": "SZSE", "BJ": "BSE"}
MAX_MISMATCH: float = 0.01
GAP_CHECK_FROM: date = date(2026, 10, 16)        # 仓库原来的分钟线下到这天，之后靠本脚本续接
CLOSE_TIME: time = time(15, 0)

LOG_FILE: Path | None = None


def log(msg: str) -> None:
    line: str = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    print(line, flush=True)
    if LOG_FILE:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def kind_of(code: str) -> str:
    """600000.SH -> stock / index / etf / cb / 空串（其他品种不导入）"""
    if code in INDEXES:
        return "index"
    symbol, market = code.split(".")
    if market == "SH":
        if symbol.startswith(("60", "68")):
            return "stock"
        if symbol.startswith(("51", "56", "58")):
            return "etf"
        if symbol.startswith(("110", "111", "113", "118")):
            return "cb"
    elif market == "SZ":
        if symbol.startswith(("00", "30")):
            return "stock"
        if symbol.startswith("159"):
            return "etf"
        if symbol.startswith(("123", "127", "128")):
            return "cb"
    elif market == "BJ" and symbol.startswith(("4", "8", "92")):
        return "stock"
    return ""


def merge(old: pl.DataFrame, new: pl.DataFrame, cutoff: datetime) -> tuple[pl.DataFrame | None, str]:
    """
    返回 (合并后的表或 None, 说明)。None 表示不用写（没有新 K 线或校验没通过）
    """
    new = drop_unfinished_last_day(new.filter(pl.col("datetime") < cutoff).select(COLUMNS).sort("datetime"))
    if new.is_empty():
        return None, "QMT 文件里没有 K 线"
    if old.is_empty():
        return new, f"新建 {new.height} 根"
    both = old.join(new, on="datetime", suffix="_q")
    if both.height:
        bad: int = int(((both["close"] - both["close_q"]).abs() > 0.0005).sum())
        if bad > both.height * MAX_MISMATCH:
            return None, f"重叠 {both.height} 根里收盘价对不上 {bad} 根，没有追加"
    # 仓库里没有的 K 线都补进来（不只是最后一根之后的），之前断档的那段以后下载了也能补上；
    # 重叠的以 QMT 文件为准（较新的下载）
    trimmed = drop_unfinished_last_day(old, since=GAP_CHECK_FROM)
    add = new.join(trimmed.select("datetime"), on="datetime", how="anti")
    if add.is_empty() and trimmed.height == old.height:
        return None, "没有新 K 线"
    merged = pl.concat([trimmed.join(new.select("datetime"), on="datetime", how="anti"), new]).sort("datetime")
    note: str = f"补进 {add.height} 根" + (f"（{add['datetime'].min():%m-%d} ~ {add['datetime'].max():%m-%d}）" if add.height else "")
    if trimmed.height < old.height:
        note += f"，去掉原来最后一天没到收盘的 {old.height - trimmed.height} 根"
    return merged, note


def drop_unfinished_last_day(df: pl.DataFrame, since: date | None = None) -> pl.DataFrame:
    """
    最后一天最后一根没到 15:00 的，是盘中下载的半天数据，整天去掉（下次下载完整了再补）。
    只看最后一天：盘中下载只会让文件末尾不完整。since 之前的不动（仓库原有数据）。
    """
    if df.is_empty():
        return df
    last: datetime = df["datetime"].max()
    if last.time() >= CLOSE_TIME or (since is not None and last.date() < since):
        return df
    return df.filter(pl.col("datetime").dt.date() != last.date())


def missing_days(table: pl.DataFrame, since: date, trading_days: list[date]) -> list[date]:
    """since 之后到表里最后一天之间，表里没有的交易日（停牌也会算进来，只看很多只同时缺的日子）"""
    have: set[date] = set(table["datetime"].dt.date().unique().to_list())
    last: date = max(have)
    return [d for d in trading_days if since < d <= last and d not in have]


def main() -> int:
    global LOG_FILE
    p = argparse.ArgumentParser(description="QMT 分钟线文件续接进数据仓库")
    p.add_argument("--periods", nargs="+", default=["1m", "5m"], choices=["1m", "5m"])
    p.add_argument("--kinds", nargs="+", default=["stock", "index"], choices=["stock", "index", "etf", "cb"])
    p.add_argument("--datadir", default=str(DATADIR))
    p.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab")
    p.add_argument("--codes", nargs="*", default=[], help="只导这几只（如 600000.SH），试跑用")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    lab = Path(args.lab)
    (lab / "minute" / "log").mkdir(parents=True, exist_ok=True)
    now: datetime = datetime.now()
    LOG_FILE = lab / "minute" / "log" / f"import_dat_{now:%Y%m%d}.log"
    cutoff: datetime = datetime.combine(now.date(), datetime.min.time()) if now.strftime("%H%M") < "1530" else now
    cal = pl.read_parquet(lab / "tushare" / "trade_cal" / "trade_cal.parquet").filter(
        (pl.col("exchange") == "SSE") & (pl.col("is_open") == 1))
    trading_days: list[date] = sorted(datetime.strptime(d, "%Y%m%d").date() for d in cal["cal_date"].to_list())

    datadir = Path(args.datadir)
    failed: int = 0
    for period in args.periods:
        files: list[tuple[str, Path]] = []
        for market in SUFFIX:
            folder: Path = datadir / market / PERIODS[period]
            if folder.exists():
                files += [(f"{f.stem}.{market}", f) for f in folder.glob("*.DAT")]
        files = [(c, f) for c, f in files if kind_of(c) in args.kinds and (not args.codes or c in args.codes)]
        log(f"{period}：QMT 文件里有 {len(files)} 个 {args.kinds}")
        stats: dict[str, int] = {"新建": 0, "补进": 0, "没有新": 0, "对不上": 0, "空": 0}
        gaps: dict[date, int] = {}
        newest: date | None = None
        for code, _ in sorted(files):
            symbol, market = code.split(".")
            vt: str = f"{symbol}.{SUFFIX[market]}"
            root: str = "minute" if kind_of(code) in ("stock", "index") else "minute_etf_cb"
            path: Path = lab / root / period / f"{vt}.parquet"
            old: pl.DataFrame = pl.read_parquet(path) if path.exists() else pl.DataFrame()
            try:
                merged, msg = merge(old, read_bars(code, period, datadir), cutoff)
            except Exception as e:                                    # noqa: BLE001
                failed += 1
                log(f"  {vt} 出错：{e}")
                continue
            if merged is None:
                key = "对不上" if "对不上" in msg else ("空" if "没有 K 线" in msg else "没有新")
                stats[key] += 1
                if key == "对不上":
                    log(f"  {vt}：{msg}")
                continue
            if not old.is_empty():
                for d in missing_days(merged, GAP_CHECK_FROM, trading_days):
                    gaps[d] = gaps.get(d, 0) + 1
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp: Path = path.with_suffix(".tmp")
            merged.write_parquet(tmp, compression="zstd")
            tmp.replace(path)
            stats["新建" if old.is_empty() else "补进"] += 1
            last_day: date = merged["datetime"].max().date()
            newest = last_day if newest is None or last_day > newest else newest
        log(f"{period}：" + "，".join(f"{k} {v}" for k, v in stats.items()) + f"；最新到 {newest}")
        updated: int = stats["补进"]
        wide: list[str] = [f"{d:%m-%d}" for d, n in sorted(gaps.items()) if updated and n > updated * 0.5]
        if wide:
            log(f"  {GAP_CHECK_FROM} 以后有 {len(wide)} 个交易日多数股票都没有 K 线，在 QMT 里把这几天补下后重跑：{wide}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
