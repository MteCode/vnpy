"""
QMT 板块成分快照：直接读 QMT 本地板块文件，存成带日期的 parquet

实盘策略跑在 QMT 内置 Python 里，只能用 QMT 自己的板块（get_stock_list_in_sector），
所以研究要有和实盘同口径的历史名单。QMT 只有"当前名单"，从现在起每次有变化就存一份。

板块文件
--------
<QMT>/datadir/Sector/<分类>/<板块名>，内容是逗号分隔的代码（600000.SH,000001.SZ,...），
sectorConfig.xml 是目录说明，不读。分类有 T概念、D概念、T行业、申万一/二/三级、证监会、
指数成分股板块、地域等；"我的"是用户自建板块，不存。

这些文件只在 QMT「数据管理」下载板块数据时才更新（2026-11-11 看到概念文件停在 10-14），
QMT 不下载，这里每天读到的就是同一份。所以：
- 内容和上一份完全相同就不重复存；
- 每行带 file_date（板块文件的修改日期），研究时以 file_date 作为名单的时点，而不是快照文件名。

旧的快照：<lab>/ashare10y_v2/concept/2026101x.parquet（miniQMT 时期的通达信概念，10-15 ~ 10-23）、
<lab>/qmt/qmt_sector/2026101{5,6}.parquet（全部板块），格式不同，没有合并进来。

输出：<out>/<YYYYMMDD>.parquet，列 category sector code vt_symbol file_date

用法：
    python snapshot_qmt_sector.py
"""

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

import polars as pl

SECTOR_DIR: Path = Path(r"D:\NEW-QMT\国金QMT交易端模拟\datadir\Sector")
SKIP_CATEGORIES: set[str] = {"我的"}
SUFFIX: dict[str, str] = {"SH": "SSE", "SZ": "SZSE", "BJ": "BSE"}
SCHEMA: dict[str, pl.DataType] = {"category": pl.Utf8, "sector": pl.Utf8, "code": pl.Utf8,
                                  "vt_symbol": pl.Utf8, "file_date": pl.Date}


def vt_symbol(code: str) -> str | None:
    """600000.SH -> 600000.SSE；港股等其他市场返回 None"""
    symbol, _, market = code.partition(".")
    return f"{symbol}.{SUFFIX[market]}" if market in SUFFIX else None


def parse_codes(text: str) -> list[str]:
    return [c.strip() for c in text.replace("\n", ",").replace("\r", ",").split(",") if c.strip()]


def read_sectors(root: Path) -> pl.DataFrame:
    rows: list[tuple] = []
    for category in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in SKIP_CATEGORIES):
        for f in sorted(category.iterdir()):
            if not f.is_file() or f.name == "sectorConfig.xml":
                continue
            file_date: date = datetime.fromtimestamp(f.stat().st_mtime).date()
            for code in parse_codes(f.read_text(encoding="ascii", errors="ignore")):
                rows.append((category.name, f.name, code, vt_symbol(code), file_date))
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")


def same_members(a: pl.DataFrame, b: pl.DataFrame) -> bool:
    cols: list[str] = ["category", "sector", "code"]
    return a.select(cols).sort(cols).equals(b.select(cols).sort(cols))


def main() -> int:
    p = argparse.ArgumentParser(description="QMT 板块成分快照")
    p.add_argument("--sector-dir", default=str(SECTOR_DIR))
    p.add_argument("--out", default=r"D:\WorkSpace\alpha_lab\sector\qmt_sector")
    p.add_argument("--date", default=datetime.now().strftime("%Y%m%d"))
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    snap: pl.DataFrame = read_sectors(Path(args.sector_dir))
    if snap.is_empty():
        print("没有读到任何板块文件，检查 QMT 目录")
        return 1
    newest: dict[str, date] = dict(snap.group_by("category").agg(pl.col("file_date").max()).iter_rows())
    summary: str = "，".join(f"{k} {v:%m-%d}" for k, v in sorted(newest.items()))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    previous: list[Path] = sorted(f for f in out.glob("*.parquet") if f.stem < args.date)
    if previous and same_members(snap, pl.read_parquet(previous[-1])):
        print(f"板块成分和上一份（{previous[-1].stem}）相同，不重复存。各分类文件最后更新：{summary}")
        stale = [k for k, v in newest.items() if (datetime.now().date() - v).days > 7]
        if stale:
            print(f"提示：{len(stale)} 个分类超过一周没更新，在 QMT「数据管理」里下载板块数据：{stale}")
        return 0

    path: Path = out / f"{args.date}.parquet"
    snap.write_parquet(path, compression="zstd")
    counts = snap.group_by("category").agg(pl.col("sector").n_unique().alias("n")).sort("category")
    print(f"板块快照 {path}：{snap.height:,} 条，{snap['vt_symbol'].n_unique():,} 只 A 股；"
          + "，".join(f"{c} {n}" for c, n in counts.iter_rows()))
    print(f"各分类文件最后更新：{summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
