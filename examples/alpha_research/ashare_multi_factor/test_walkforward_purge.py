"""
滚动训练的标签剔除：每年训练集末尾去掉标签还没走完的交易日

运行：
    pytest test_walkforward_purge.py -q
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

import run_walkforward   # noqa: E402


def fake_dataset(horizon: int) -> SimpleNamespace:
    """2018-12 与 2019-01 的工作日，两只股票"""
    days = [d for d in (datetime(2018, 12, 1) + timedelta(n) for n in range(62)) if d.weekday() < 5]
    rows = [{"datetime": d, "vt_symbol": s, "label": 0.0} for d in days for s in ("a", "b")]
    df = pl.DataFrame(rows)
    return SimpleNamespace(learn_df=df, infer_df=df, label_horizon=horizon)


def test_train_end_drops_unfinished_labels(monkeypatch) -> None:
    seen: list = []

    def fake_ic(df: pl.DataFrame, names: list[str]) -> pl.DataFrame:
        seen.append(df["datetime"].max())
        return pl.DataFrame({"factor": [names[0]], "ic": [0.1]})

    monkeypatch.setattr(run_walkforward, "calculate_ic_on_df", fake_ic)
    monkeypatch.setattr(run_walkforward, "compose_signal_on_df",
                        lambda df, w: df.select(["datetime", "vt_symbol"]).with_columns(pl.lit(0.0).alias("signal")))

    args = argparse.Namespace(end="2019-01-31", first_oos_year=2019, start="2018-01-01", window=0, min_abs_ic=0.0)
    run_walkforward.run_folds(fake_dataset(horizon=5), args)

    # 2018-12 最后一个交易日是 12-31（周一）；往前再剔 6 个交易日，训练集止于 12-21（周五）
    assert seen == [datetime(2018, 12, 21)]
