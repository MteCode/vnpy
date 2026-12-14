"""
QMT 本地行情文件解析：用 510300.SH 日线文件开头的真实字节核对

运行：
    pytest examples/alpha_research/ashare_t0/test_qmt_dat.py -q
"""

import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from qmt_dat import dat_path, decode, read_bars    # noqa: E402

# datadir/SH/86400/510300.DAT 的文件头和前两根（2012-05-28 上市第一天、第二天）
RAW = bytes.fromhex(
    "feffffffffffff7f"
    "804fc24ff70900002f0a0000f00900002c0a00000000000013efc20037020000b8a5d8c300000000000000000000803f0000803f0e0a000000000000fb7f0000"
    "00a1c34f2a0a0000650a00002a0a0000540a000000000000b2176d00370200008a48cb6f00000000000000000000803f0000803f2c0a000000000000fb7f0000"
)


def test_decode_known_bytes() -> None:
    df = decode(RAW)
    assert df["datetime"].to_list() == [datetime(2012, 5, 28), datetime(2012, 5, 29)]
    first = df.row(0, named=True)
    assert (first["open"], first["high"], first["low"], first["close"]) == (2.551, 2.607, 2.544, 2.604)
    assert first["volume"] == 12775187 and first["amount"] == pytest.approx(3285757368.0)
    assert df["pre_close"][1] == 2.604, "第二天的前收盘就是第一天的收盘"


def test_partial_last_record_is_ignored() -> None:
    """QMT 正在写文件时最后一根可能只写了一半"""
    assert decode(RAW + b"\x01\x02\x03").height == 2


def test_paths_and_missing_file(tmp_path: Path) -> None:
    assert dat_path("510300.SH", "1m", tmp_path) == tmp_path / "SH" / "60" / "510300.DAT"
    assert dat_path("123107.SZ", "1d", tmp_path) == tmp_path / "SZ" / "86400" / "123107.DAT"
    assert read_bars("510300.SH", "1m", tmp_path).is_empty()
