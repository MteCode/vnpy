"""
下载 ST 区间数据

从 tushare 的 namechange（曾用名）接口拉取全部更名记录，名称含 ST 或
"退" 的区间即为戴帽期，保存到 <lab>/st/st_periods.parquet，供训练、
回测与每日信号生产剔除 ST 股票使用。原因见 st_filter.py。

token 从 tushare 自己保存的位置读取（ts.set_token 写入的那份），
脚本里不出现明文。

用法：
    python download_st_data.py --lab D:/WorkSpace/alpha_lab/ashare10y_v2
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from download_common import to_vt_symbol                     # noqa: E402
from st_filter import OPEN_END, get_st_path, is_st_name, st_symbols_on    # noqa: E402


# namechange 单次最多返回的行数，实测为10000
PAGE_SIZE: int = 10000


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="下载 ST 区间数据")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument(
        "--no-check", action="store_true",
        help="不和 miniQMT 当前的证券简称做交叉核对"
    )
    parser.add_argument(
        "--names-json", default="",
        help="用这个 JSON（{QMT代码: 证券简称}，由 QMT 内置策略经共享内存送出）代替 miniQMT 做交叉核对"
    )
    return parser.parse_args()


def fetch_namechange() -> pd.DataFrame:
    """分页拉取全部更名记录"""
    import tushare as ts

    pro = ts.pro_api()

    pages: list[pd.DataFrame] = []
    offset: int = 0

    while True:
        page: pd.DataFrame = pro.namechange(
            fields="ts_code,name,start_date,end_date",
            offset=offset, limit=PAGE_SIZE,
        )
        if page is None or page.empty:
            break

        pages.append(page)
        print(f"  已取 {offset + len(page)} 行")

        if len(page) < PAGE_SIZE:
            break

        offset += PAGE_SIZE

    if not pages:
        raise RuntimeError("namechange 没有返回任何数据，检查 tushare token 与网络")

    return pd.concat(pages).drop_duplicates()


def build_periods(raw: pd.DataFrame) -> pl.DataFrame:
    """
    从更名记录构造 ST 区间

    每个名称的有效期取 [start_date, 下一个名称的 start_date 前一天]，
    而不是直接用 end_date：接口里偶有旧名称 end_date 为空的记录，照搬
    会把一只早已摘帽的股票标成"至今仍是 ST"，在训练里凭空少掉一截。
    """
    df: pd.DataFrame = raw.dropna(subset=["ts_code", "name", "start_date"]).copy()
    df["start"] = pd.to_datetime(df["start_date"], format="%Y%m%d")
    df["end_raw"] = pd.to_datetime(df["end_date"], format="%Y%m%d", errors="coerce")

    df = df.sort_values(["ts_code", "start"])
    df["next_start"] = df.groupby("ts_code")["start"].shift(-1)

    cap: pd.Series = df["next_start"] - timedelta(days=1)
    end: pd.Series = df["end_raw"].fillna(pd.Timestamp(OPEN_END))
    df["end"] = end.where(cap.isna() | (end <= cap), cap)

    st: pd.DataFrame = df[df["name"].map(is_st_name)]

    rows: list[dict] = []
    for r in st.itertuples(index=False):
        try:
            vt_symbol: str = to_vt_symbol(r.ts_code)
        except Exception:                                  # noqa: BLE001
            continue

        rows.append({
            "vt_symbol": vt_symbol,
            "name": r.name,
            "start": r.start.to_pydatetime(),
            "end": r.end.to_pydatetime(),
        })

    return pl.DataFrame(rows).sort(["vt_symbol", "start"])


def miniqmt_names() -> dict[str, str] | None:
    """miniQMT 当前在市股票的证券简称 {QMT代码: 简称}；连不上返回 None"""
    try:
        from xtquant import xtdata                          # type: ignore
        xtdata.enable_hello = False
    except Exception as e:                                  # noqa: BLE001
        print(f"跳过交叉核对：{e}")
        return None

    names: dict[str, str] = {}
    for code in xtdata.get_stock_list_in_sector("沪深A股") or []:
        detail = xtdata.get_instrument_detail(code) or {}
        names[code] = detail.get("InstrumentName", "")
    return names


def cross_check(periods: pl.DataFrame, names: dict[str, str] | None) -> None:
    """
    和 QMT 当前的证券简称核对今天的 ST 名单

    两个数据源对"今天谁是 ST"应该基本一致。差得多说明区间构造有问题
    （比如结束日期处理错了），这时候训练出来的过滤就不可信。
    names：{QMT代码: 证券简称}，来自 miniQMT 或 QMT 内置策略
    """
    if names is None:
        return

    today: str = datetime.now().strftime("%Y-%m-%d")

    listed: set[str] = {to_vt_symbol(code) for code in names}
    qmt_st: set[str] = {to_vt_symbol(code) for code, name in names.items() if is_st_name(name)}

    if not listed:
        print("QMT 没返回板块成分，跳过交叉核对")
        return

    # 只在当前在市的股票里比。退市股最后的简称是 *ST 或"退市xx"，之后再没
    # 更名，区间会一直开着；QMT 的板块里没有它们。这对过滤无害（退市后没有
    # K线），但会把一致率拉低到毫无意义。
    ts_st: set[str] = st_symbols_on(periods, today) & listed

    # 要紧的是这个方向：QMT 认为是 ST、tushare 区间里却没有，训练和回测
    # 就会漏掉它——硬性条件被静默破坏
    missed: set[str] = qmt_st - ts_st
    extra: set[str] = ts_st - qmt_st

    print(
        f"今天在市股票里的 ST：tushare {len(ts_st)} 只，QMT {len(qmt_st)} 只，"
        f"tushare 漏掉 {len(missed)} 只，多出 {len(extra)} 只"
    )
    if missed:
        print(f"  tushare 漏掉：{sorted(missed)[:20]}")
    if extra:
        print(f"  tushare 多出：{sorted(extra)[:20]}")

    # 漏掉的必须极少。多出的通常是今天刚摘帽、简称变更还没同步到某一边，
    # 多剔除几只不违反硬性条件，只报告不报错
    if len(missed) > max(3, len(qmt_st) * 0.02):
        raise RuntimeError(
            f"tushare 区间漏掉了 {len(missed)} 只 QMT 认定的 ST 股，"
            f"按它过滤会让 ST 股混进训练和回测"
        )


def main() -> None:
    """主函数"""
    args: argparse.Namespace = parse_args()

    print("拉取 tushare 更名记录")
    raw: pd.DataFrame = fetch_namechange()
    print(f"共 {len(raw)} 条更名记录，覆盖 {raw.ts_code.nunique()} 只")

    periods: pl.DataFrame = build_periods(raw)
    print(f"ST 区间 {periods.height} 段，涉及 {periods['vt_symbol'].n_unique()} 只")

    if args.names_json:
        cross_check(periods, json.loads(Path(args.names_json).read_text(encoding="utf-8")))
    elif not args.no_check:
        cross_check(periods, miniqmt_names())

    path: Path = get_st_path(args.lab)
    path.parent.mkdir(parents=True, exist_ok=True)
    periods.write_parquet(path)
    print(f"已保存 {path}")


if __name__ == "__main__":
    main()
