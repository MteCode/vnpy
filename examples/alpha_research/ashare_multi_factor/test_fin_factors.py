"""
财务因子时点测试：财务数据的未来函数不会报错，只会让回测好看，必须用测试兜住

运行：
    pytest test_fin_factors.py -q
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fin_factors import FLOW, STOCK, FinData, build_quarterly, lag_end   # noqa: E402

DATES = ["2024-04-25", "2024-04-26", "2024-04-29", "2024-04-30", "2024-05-06", "2024-08-30", "2024-09-02"]
SYMS = ["SH600000"]


def quarterly(rows: list[dict]) -> pl.DataFrame:
    df = pl.DataFrame(rows)
    return df.with_columns(pl.col("end").str.to_date("%Y%m%d"), pl.col("ann").cast(pl.Int64))


def test_not_usable_on_announcement_day() -> None:
    """4 月 26 日公告的一季报，26 日当天不可用，29 日（下一个交易日）起可用"""
    fd = FinData(quarterly([{"ts_code": "600000.SH", "end": "20240331", "ann": 20240426, "x": 1.0}]), DATES, SYMS)
    x = fd.get("x")[:, 0]
    assert np.isnan(x[0]) and np.isnan(x[1])
    assert x[2] == 1.0


def test_late_annual_does_not_override_newer_quarter() -> None:
    """年报 4 月 30 日才公告、一季报 4 月 26 日先出：5 月起仍用一季报（报告期更新），而不是退回年报"""
    q = quarterly([
        {"ts_code": "600000.SH", "end": "20240331", "ann": 20240426, "x": 1.0},
        {"ts_code": "600000.SH", "end": "20231231", "ann": 20240430, "x": 9.0},
    ])
    x = FinData(q, DATES, SYMS).get("x")[:, 0]
    assert x[DATES.index("2024-05-06")] == 1.0


def test_lag_end() -> None:
    assert lag_end(20240331, 1) == 20231231
    assert lag_end(20240630, 4) == 20230630
    assert lag_end(20240930, 1) == 20240630


def test_lag_q_needs_the_lagged_report() -> None:
    q = quarterly([
        {"ts_code": "600000.SH", "end": "20231231", "ann": 20240420, "x": 4.0},
        {"ts_code": "600000.SH", "end": "20240331", "ann": 20240426, "x": 5.0},
    ])
    fd = FinData(q, DATES, SYMS)
    lag = fd.lag_q("x", 1)[:, 0]
    assert lag[DATES.index("2024-04-29")] == 4.0          # 一季报的上一季是年报
    assert np.isnan(fd.lag_q("x", 4)[DATES.index("2024-04-29"), 0])   # 去年一季报没有


def write_table(base: Path, table: str, rows: list[dict]) -> None:
    (base / table).mkdir(parents=True, exist_ok=True)
    cols = {**FLOW, **STOCK}[table]
    full = [{**{v: None for v in cols.values()}, **r} for r in rows]
    pl.DataFrame(full).with_columns([pl.col(v).cast(pl.Float64) for v in cols.values()]).write_parquet(
        base / table / "600000.SH.parquet")


def test_single_quarter_and_ttm(tmp_path: Path) -> None:
    """累计值 -> 单季与 TTM；更正版不覆盖首次公告；派生值的可用日取最晚公告"""
    base = tmp_path
    inc = [
        {"ts_code": "600000.SH", "end_date": "20231231", "ann_date": "20240330", "update_flag": "0", "revenue": 400.0},
        {"ts_code": "600000.SH", "end_date": "20230630", "ann_date": "20230830", "update_flag": "0", "revenue": 180.0},
        {"ts_code": "600000.SH", "end_date": "20240331", "ann_date": "20240426", "update_flag": "0", "revenue": 110.0},
        {"ts_code": "600000.SH", "end_date": "20240630", "ann_date": "20240830", "update_flag": "0", "revenue": 230.0},
        # 一年后的更正版：不能用
        {"ts_code": "600000.SH", "end_date": "20240630", "ann_date": "20250830", "update_flag": "1", "revenue": 999.0},
    ]
    write_table(base, "income", inc)
    for t in ("cashflow", "fina_indicator", "balancesheet"):
        write_table(base, t, [{"ts_code": "600000.SH", "end_date": r["end_date"], "ann_date": r["ann_date"],
                               "update_flag": "0"} for r in inc[:4]])

    q = build_quarterly(base).filter(pl.col("end") == pl.date(2024, 6, 30)).row(0, named=True)
    assert q["rev"] == 230.0                         # 首次公告版
    assert q["rev_q"] == pytest.approx(120.0)        # 230 - 110
    assert q["rev_ttm"] == pytest.approx(230 + 400 - 180)
    assert q["rev_y"] == 400.0
    assert q["ann"] == 20240830


def test_registry_has_85_financial_factors() -> None:
    """成长 15、质量 59、价值 11"""
    from factor_library import FACTORS
    counts: dict[str, int] = {}
    for cat, _ in FACTORS.values():
        if cat in ("growth", "quality", "value"):
            counts[cat] = counts.get(cat, 0) + 1
    assert counts == {"growth": 15, "quality": 59, "value": 11}
