"""
概念板块成分的每日快照

情绪龙头研究需要题材概念，但能拿到的概念数据都只有"今天的成分名单"：
QMT 有1900多个概念板块（通达信口径，TDGN 开头），没有纳入日期；同花顺、
东方财富、开盘啦的概念接口在当前 tushare 积分下没有权限。

只有今天的名单不能用于回测：情绪股往往是先被炒起来、后被归进概念的，拿今天
的名单回测过去，等于提前知道了它当时属于最热的题材。

所以从现在起每天收盘后存一份快照，攒够几个月就有了真正的时点数据。
挂在每日信号生产任务里，失败不影响信号生产。

输出：<lab>/concept/<YYYYMMDD>.parquet，两列 sector, vt_symbol

用法：
    python snapshot_concepts.py
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from download_common import to_vt_symbol                              # noqa: E402


# 通达信概念板块的前缀。QMT 板块列表里还有行业、地域、指数等，只取概念
CONCEPT_PREFIX: str = "TDGN"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="概念板块成分快照")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--date", default=datetime.now().strftime("%Y%m%d"))
    return parser.parse_args()


def take_snapshot() -> pl.DataFrame:
    """取当前全部概念板块的成分"""
    from xtquant import xtdata                                         # type: ignore
    xtdata.enable_hello = False

    xtdata.download_sector_data()

    rows: list[dict] = []
    for sector in xtdata.get_sector_list():
        if not sector.startswith(CONCEPT_PREFIX):
            continue

        for code in xtdata.get_stock_list_in_sector(sector) or []:
            try:
                rows.append({"sector": sector[len(CONCEPT_PREFIX):], "vt_symbol": to_vt_symbol(code)})
            except Exception:                                          # noqa: BLE001
                continue

    return pl.DataFrame(rows, schema={"sector": pl.Utf8, "vt_symbol": pl.Utf8})


def main() -> None:
    args: argparse.Namespace = parse_args()

    snapshot: pl.DataFrame = take_snapshot()
    if snapshot.is_empty():
        raise RuntimeError("没有取到任何概念板块，miniQMT 可能没启动")

    folder: Path = Path(args.lab) / "concept"
    folder.mkdir(parents=True, exist_ok=True)

    path: Path = folder / f"{args.date}.parquet"
    snapshot.write_parquet(path)

    print(f"概念快照 {path.name}：{snapshot['sector'].n_unique()} 个概念，"
          f"{snapshot.height:,} 条成分，覆盖 {snapshot['vt_symbol'].n_unique()} 只股票")


if __name__ == "__main__":
    main()
