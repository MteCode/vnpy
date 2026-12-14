"""
直接读 QMT 本地行情文件（datadir/<市场>/<周期秒数>/<代码>.DAT），只读，不连 QMT

miniQMT 停用后 xtquant 连不上服务，get_local_data 也用不了；QMT 下载的数据都在这些文件里。

文件格式（2026-11-11 对照仓库里已清洗的个股日线、5 分钟线逐根核对）
------------------------------------------------------------------
8 字节文件头，之后每根 K 线 64 字节，小端：
    0   uint32  时间（Unix 秒，按 UTC+8 换成北京时间；分钟线是这根 bar 的结束时刻，与仓库 clean/minute_* 相同：1 分钟第一根 09:30 是集合竞价）
    4   int32   开盘 × 1000
    8   int32   最高 × 1000
    12  int32   最低 × 1000
    16  int32   收盘 × 1000
    24  uint32  成交量（股票、ETF 为手）
    32  int64   成交额（元）
    52  int32   前收盘 × 1000
其余字段没有用到。价格不复权。

周期目录：60 = 1 分钟，300 = 5 分钟，86400 = 日线，0 = 分笔。
QMT 写文件时最后一根可能不完整，读的时候按 64 字节取整。
"""

from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

DATADIR: Path = Path(r"D:\NEW-QMT\国金QMT交易端模拟\datadir")
HEADER: int = 8
RECORD = np.dtype([
    ("time", "<u4"), ("open", "<i4"), ("high", "<i4"), ("low", "<i4"), ("close", "<i4"), ("_r20", "<u4"),
    ("volume", "<u4"), ("_r28", "<u4"), ("amount", "<i8"), ("_r40", "<u4"), ("_r44", "<f4"), ("_r48", "<f4"),
    ("pre_close", "<i4"), ("_r56", "<u4"), ("_r60", "<u4"),
])
PERIODS: dict[str, str] = {"1m": "60", "5m": "300", "1d": "86400"}
assert RECORD.itemsize == 64


def dat_path(code: str, period: str, datadir: Path = DATADIR) -> Path:
    """code 形如 510300.SH"""
    symbol, market = code.split(".")
    return datadir / market / PERIODS[period] / f"{symbol}.DAT"


def decode(raw: bytes) -> pl.DataFrame:
    """文件内容 -> K 线表（datetime 为北京时间；分钟线是结束时刻）"""
    body = raw[HEADER:]
    body = body[: len(body) // RECORD.itemsize * RECORD.itemsize]
    arr = np.frombuffer(body, dtype=RECORD)
    df = pl.DataFrame({
        "datetime": (pl.Series(arr["time"].astype("int64")) * 1_000_000).cast(pl.Datetime("us")) + timedelta(hours=8),
        "open": arr["open"] / 1000.0, "high": arr["high"] / 1000.0, "low": arr["low"] / 1000.0, "close": arr["close"] / 1000.0,
        "volume": arr["volume"].astype("int64"), "amount": arr["amount"].astype("float64"), "pre_close": arr["pre_close"] / 1000.0,
    })
    return df.filter(pl.col("close") > 0)


def read_bars(code: str, period: str, datadir: Path = DATADIR) -> pl.DataFrame:
    path = dat_path(code, period, datadir)
    if not path.exists():
        return pl.DataFrame()
    return decode(path.read_bytes())

