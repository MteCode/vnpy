"""
AlphaDataset.prepare_data 单进程路径与进程池路径结果一致

单进程（max_workers=1）在当前进程里直接算，不再把整张表 pickle 给子进程——
每日信号在内存紧张时靠它兜底（2026-10-19 进程池在 pickle 阶段 MemoryError/OSError）。

运行：
    pytest test_dataset_workers.py -q
"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from vnpy.alpha.dataset.template import AlphaDataset


def make_df() -> pl.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for s in ("600000.SSE", "000001.SZSE", "300750.SZSE"):
        price = 10.0
        for i in range(60):
            price *= 1 + rng.normal(0, 0.02)
            rows.append({"datetime": datetime(2024, 1, 1) + timedelta(days=i), "vt_symbol": s,
                         "open": price, "high": price * 1.01, "low": price * 0.99, "close": price,
                         "volume": 1e6, "turnover": 1e7, "open_interest": 0.0, "vwap": price})
    return pl.DataFrame(rows)


def build(workers: int) -> pl.DataFrame:
    ds = AlphaDataset(make_df(), ("2024-01-01", "2024-01-31"), ("2024-02-01", "2024-02-15"),
                      ("2024-02-16", "2024-03-01"))
    ds.add_feature("ma5", "ts_mean(close, 5) / close")
    ds.add_feature("std10", "ts_std(close, 10)")
    ds.set_label("ts_delay(close, -2) / close - 1")
    ds.prepare_data(max_workers=workers)
    return ds.result_df.sort(["datetime", "vt_symbol"])


def test_single_worker_matches_pool() -> None:
    single, pooled = build(1), build(2)
    assert single.columns == pooled.columns
    for col in ("ma5", "std10", "label"):
        a, b = single[col].to_numpy(), pooled[col].to_numpy()
        assert np.allclose(a, b, equal_nan=True), col
