"""
把研究实验室的日线数据转换成 Qlib 的二进制格式

转换后的目录可以直接作为 qlib.init(provider_uri=...) 的数据源。
Qlib 官方提供的 A 股数据源早已不维护，这里用我们自己从 miniQMT 下载、
校准过单位、剔除过问题的那份数据。

价格口径
--------
实验室里的 OHLC 是后复权价，真实收盘价存在 open_interest 里。按 Qlib 的约定：
    $open/$high/$low/$close/$vwap   后复权价
    $volume                         成交量（股）÷ 复权因子，使价格×成交量仍等于成交额
    $factor                         复权因子 = 后复权收盘价 / 真实收盘价
    $change                         复权收盘价的日涨跌幅
vwap 用 成交额/成交量 得到真实均价，再乘复权因子。

股票池（剔除 ST 是硬性条件）
---------------------------
instruments/all.txt          全部股票，按上市期间
instruments/ashare_nost.txt  剔除科创板、北交所，并按时点剔除 ST 期间
                             （Qlib 允许一只股票有多段区间，ST 期间被切掉）
训练和预测都用 ashare_nost，Qlib 的模型从头到尾看不到 ST。

二进制格式（Qlib 的 FileFeatureStorage）
---------------------------------------
features/<代码小写>/<字段>.day.bin：float32 小端，第一个数是该股票首个数据
在交易日历里的下标，后面是逐日数值，停牌日为 NaN。

用法：
    python export_qlib_data.py
    python export_qlib_data.py --out D:/WorkSpace/alpha_lab/qlib_cn
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from download_common import Board, get_board                         # noqa: E402
from st_filter import require_st_periods                             # noqa: E402


FIELDS: list[str] = ["open", "high", "low", "close", "vwap", "volume", "factor", "change"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="实验室数据转 Qlib 格式")
    parser.add_argument("--lab", default=r"D:\WorkSpace\alpha_lab\ashare10y_v2")
    parser.add_argument("--out", default=r"D:\WorkSpace\alpha_lab\qlib_cn")
    parser.add_argument("--benchmark", default="000300.SSE")
    return parser.parse_args()


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}", flush=True)


def to_qlib_code(vt_symbol: str) -> str:
    """600000.SSE -> SH600000"""
    code, exchange = vt_symbol.split(".")
    return ("SH" if exchange == "SSE" else "SZ") + code


def from_qlib_code(code: str) -> str:
    """SH600000 -> 600000.SSE"""
    return f"{code[2:]}.{'SSE' if code[:2].upper() == 'SH' else 'SZSE'}"


def write_bin(path: Path, start_index: int, values: np.ndarray) -> None:
    """Qlib 的特征文件：首个数是日历下标，后面是数值"""
    np.hstack([[start_index], values]).astype("<f").tofile(path)


def convert_symbol(
    df: pl.DataFrame, calendar: list[str], cal_index: dict[str, int], is_index: bool
) -> tuple[int, dict[str, np.ndarray]] | None:
    """
    一只股票转成按交易日历对齐的各字段数组

    Returns
    -------
    (首个数据在日历中的下标, {字段: 数组})，数据为空时返回 None
    """
    df = df.with_columns(pl.col("datetime").dt.strftime("%Y-%m-%d").alias("date")).sort("date")
    df = df.filter(pl.col("date").is_in(cal_index.keys()))
    if df.is_empty():
        return None

    first: int = cal_index[df["date"][0]]
    last: int = cal_index[df["date"][-1]]
    span: list[str] = calendar[first: last + 1]

    real_close: pl.Expr = (
        pl.when(pl.col("open_interest") > 0).then(pl.col("open_interest")).otherwise(pl.col("close"))
    )
    df = df.with_columns(
        (pl.col("close") / real_close).alias("factor"),
    ).with_columns(
        pl.when(pl.col("volume") > 0)
        .then(pl.col("turnover") / pl.col("volume") * pl.col("factor"))
        .otherwise(pl.col("close"))
        .alias("vwap"),
        (pl.col("volume") / pl.col("factor")).alias("volume_adj"),
    )

    if is_index:
        # 指数没有复权，成交量单位与个股不同，vwap 没有意义
        df = df.with_columns(pl.lit(1.0).alias("factor"), pl.col("close").alias("vwap"),
                             pl.col("volume").alias("volume_adj"))

    aligned: pl.DataFrame = pl.DataFrame({"date": span}).join(df, on="date", how="left")
    aligned = aligned.with_columns(
        (pl.col("close") / pl.col("close").shift(1) - 1).alias("change")
    )

    arrays: dict[str, np.ndarray] = {}
    for field in FIELDS:
        col: str = "volume_adj" if field == "volume" else field
        arrays[field] = aligned[col].cast(pl.Float64).fill_null(np.nan).to_numpy()

    return first, arrays


def st_free_ranges(
    vt_symbol: str, start: str, end: str, periods: pl.DataFrame, calendar: list[str]
) -> list[tuple[str, str]]:
    """上市区间扣掉 ST 期间后剩下的若干段"""
    st: pl.DataFrame = periods.filter(pl.col("vt_symbol") == vt_symbol)
    if st.is_empty():
        return [(start, end)]

    blocked: list[tuple[str, str]] = sorted(
        (str(s)[:10], str(e)[:10]) for s, e in zip(st["start"], st["end"], strict=True)
    )

    days: list[str] = [d for d in calendar if start <= d <= end]
    ranges: list[tuple[str, str]] = []
    run_start: str | None = None
    prev: str | None = None

    for d in days:
        is_st: bool = any(s <= d <= e for s, e in blocked)
        if not is_st and run_start is None:
            run_start = d
        elif is_st and run_start is not None:
            ranges.append((run_start, prev))
            run_start = None
        prev = d

    if run_start is not None:
        ranges.append((run_start, prev))

    return ranges


def main() -> None:
    args: argparse.Namespace = parse_args()

    lab: Path = Path(args.lab)
    out: Path = Path(args.out)
    for sub in ("calendars", "instruments", "features"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    files: list[Path] = sorted((lab / "daily").glob("*.parquet"))
    log(f"实验室日线 {len(files)} 个文件")

    # 交易日历取基准指数的日期，指数不停牌
    bench: pl.DataFrame = pl.read_parquet(lab / "daily" / f"{args.benchmark}.parquet")
    calendar: list[str] = sorted({str(d)[:10] for d in bench["datetime"]})
    cal_index: dict[str, int] = {d: i for i, d in enumerate(calendar)}
    (out / "calendars" / "day.txt").write_text("\n".join(calendar) + "\n", encoding="utf-8")
    log(f"交易日历 {len(calendar)} 天：{calendar[0]} ~ {calendar[-1]}")

    periods: pl.DataFrame = require_st_periods(args.lab)

    all_rows: list[str] = []
    nost_rows: list[str] = []
    st_cut: int = 0

    for i, path in enumerate(files, 1):
        vt_symbol: str = path.stem
        is_index: bool = vt_symbol == args.benchmark

        result = convert_symbol(pl.read_parquet(path), calendar, cal_index, is_index)
        if result is None:
            continue

        first, arrays = result
        code: str = to_qlib_code(vt_symbol)
        folder: Path = out / "features" / code.lower()
        folder.mkdir(exist_ok=True)

        for field, values in arrays.items():
            write_bin(folder / f"{field}.day.bin", first, values)

        start: str = calendar[first]
        end: str = calendar[first + len(arrays["close"]) - 1]

        if is_index:
            continue

        all_rows.append(f"{code}\t{start}\t{end}")

        if get_board(vt_symbol) in (Board.STAR, Board.BSE):
            continue

        ranges: list[tuple[str, str]] = st_free_ranges(vt_symbol, start, end, periods, calendar)
        if len(ranges) != 1 or ranges[0] != (start, end):
            st_cut += 1
        nost_rows.extend(f"{code}\t{s}\t{e}" for s, e in ranges)

        if i % 500 == 0:
            log(f"  {i}/{len(files)}")

    (out / "instruments" / "all.txt").write_text("\n".join(all_rows) + "\n", encoding="utf-8")
    (out / "instruments" / "ashare_nost.txt").write_text("\n".join(nost_rows) + "\n", encoding="utf-8")

    log(f"股票池 all：{len(all_rows)} 只")
    log(f"股票池 ashare_nost：{len({r.split(chr(9))[0] for r in nost_rows})} 只、{len(nost_rows)} 段"
        f"（剔除科创板、北交所；{st_cut} 只按时点切掉了 ST 期间）")
    log(f"完成：{out}")


if __name__ == "__main__":
    main()
