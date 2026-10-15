"""
Qlib 预测转 vnpy 信号的测试

这一步在全量训练（约4分钟）跑完之后才执行，写错了要白跑一遍，必须有测试兜住。

运行：
    pytest test_qlib_example.py -v
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from export_qlib_data import from_qlib_code, to_qlib_code           # noqa: E402
from qlib_example import to_vnpy_signal                             # noqa: E402


def make_pred() -> pd.Series:
    """造一份和 Qlib model.predict 输出同形状的预测"""
    index = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2026-10-13"), "SZ002892"),
            (pd.Timestamp("2026-10-13"), "SH600000"),
            (pd.Timestamp("2026-10-14"), "SH600000"),
        ],
        names=["datetime", "instrument"],
    )
    return pd.Series([0.3, -0.1, 0.2], index=index, name="score")


def test_code_round_trip() -> None:
    """vnpy 代码与 Qlib 代码互转"""
    for vt in ("600000.SSE", "002892.SZSE", "300777.SZSE"):
        assert from_qlib_code(to_qlib_code(vt)) == vt
    assert to_qlib_code("600000.SSE") == "SH600000"


def test_to_vnpy_signal_schema() -> None:
    """
    列名、类型与实验室的信号一致

    datetime 必须是微秒精度、不带时区：实验室的K线是这个类型，
    回测引擎按它对齐信号。原先用 to_pydatetime 得到 Object 列，cast 直接报错。
    """
    df = to_vnpy_signal(make_pred())

    assert df.columns == ["datetime", "vt_symbol", "signal"]
    assert df.schema["datetime"] == pl.Datetime("us")
    assert df.schema["vt_symbol"] == pl.Utf8
    assert df.schema["signal"] == pl.Float64


def test_to_vnpy_signal_values() -> None:
    """代码转换正确、按日期和代码排序"""
    df = to_vnpy_signal(make_pred())

    assert df.rows() == [
        (datetime(2026, 10, 13), "002892.SZSE", 0.3),
        (datetime(2026, 10, 13), "600000.SSE", -0.1),
        (datetime(2026, 10, 14), "600000.SSE", 0.2),
    ]


def test_to_vnpy_signal_drops_missing() -> None:
    """预测为空的行不进信号"""
    pred = make_pred()
    pred.iloc[0] = float("nan")

    df = to_vnpy_signal(pred)

    assert df.height == 2
