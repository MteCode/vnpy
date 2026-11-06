"""
update_lab_tushare.splice：tushare K线拼到实验室上的缩放与核对

运行：
    pytest test_update_lab_tushare.py -q
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from update_lab_tushare import splice   # noqa: E402

D0 = datetime(2026, 10, 12)


def bars(closes: list[float], start: int = 0, raw: float = 10.0, volume: float = 1e6) -> pl.DataFrame:
    """连续交易日的K线（周末不管，测试只看顺序）"""
    n = len(closes)
    return pl.DataFrame({
        "datetime": [D0 + timedelta(days=start + i) for i in range(n)],
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": [volume] * n, "turnover": [volume * raw] * n, "open_interest": [raw] * n,
    })


def test_scales_tushare_to_lab_and_appends() -> None:
    """接缝之后的 tushare K线按接缝前重叠日的比值缩放；接缝之前一根不动"""
    lab = bars([100.0, 101.0, 102.0, 103.0])
    ts = bars([50.0, 50.5, 51.0, 51.5, 52.0, 52.5])          # tushare 口径正好是实验室的一半
    merged, problem, corrected = splice(lab, ts, D0 + timedelta(days=3))
    assert problem == "" and corrected == 0
    assert merged["close"].to_list() == [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    assert merged.columns == lab.columns


def test_unadjusted_ex_date_bar_is_corrected() -> None:
    """miniQMT 增量写入的除权日没复权（实验室当天多涨了一截），换成 tushare 的"""
    lab = bars([100.0, 101.0, 102.0, 106.0])                  # 第 4 天应为 104，实验室没复权
    ts = bars([50.0, 50.5, 51.0, 52.0, 52.5])
    merged, problem, corrected = splice(lab, ts, D0 + timedelta(days=3))
    assert problem == "" and corrected == 1
    assert merged["close"].to_list() == [100.0, 101.0, 102.0, 104.0, 105.0]


def test_inconsistent_adjustment_before_seam_is_rejected() -> None:
    """接缝前的重叠日比值不稳（两边复权不一致）：不动"""
    lab = bars([100.0, 101.0, 102.0, 103.0])
    ts = bars([50.0, 50.5, 50.0, 51.5, 52.0])
    merged, problem, _ = splice(lab, ts, D0 + timedelta(days=4))
    assert merged is None and "比值离散" in problem


def test_bar_missing_in_tushare_is_rejected() -> None:
    """接缝之后实验室有、tushare 没有的K线：不知道该信谁，不动"""
    lab = bars([100.0, 101.0, 102.0, 103.0])
    ts = bars([50.0, 50.5, 51.0]).vstack(bars([52.0], start=4))
    merged, problem, _ = splice(lab, ts, D0 + timedelta(days=2))
    assert merged is None and "tushare 缺" in problem


def test_unit_mismatch_is_rejected() -> None:
    """成交量单位不一致（手 vs 股）"""
    lab = bars([100.0, 101.0, 102.0])
    ts = bars([50.0, 50.5, 51.0, 51.5], volume=1e4)
    merged, problem, _ = splice(lab, ts, D0 + timedelta(days=3))
    assert merged is None and "成交量" in problem


def test_listed_after_seam_is_not_scaled() -> None:
    """接缝之后才上市：两边上市首日复权因子都是 1，不缩放"""
    lab = bars([20.0, 21.0], start=5)
    ts = bars([20.0, 21.0, 22.0], start=5)
    merged, problem, _ = splice(lab, ts, D0 + timedelta(days=3))
    assert problem == "" and merged["close"].to_list() == [20.0, 21.0, 22.0]


def test_unchanged_returns_same_frame() -> None:
    """没有新K线、旧K线也一致：原样返回，不重写文件"""
    lab = bars([100.0, 101.0, 102.0])
    merged, problem, _ = splice(lab, bars([100.0, 101.0, 102.0]), D0 + timedelta(days=1))
    assert problem == "" and merged is lab


def test_index_bars_units() -> None:
    """tushare 指数：成交量是手、成交额是千元；实验室是股、元"""
    from update_lab_tushare import index_bars
    raw = pl.DataFrame({"trade_date": ["20261015"], "open": [4145.9], "high": [4180.0], "low": [4140.0],
                        "close": [4166.0], "vol": [2.13e8], "amount": [4.84e8]})
    out = index_bars(raw)
    assert out["datetime"][0] == datetime(2026, 10, 15)
    assert out["volume"][0] == 2.13e10 and out["turnover"][0] == 4.84e11
    assert out["open_interest"][0] == 4166.0


def test_seam_starts_after_last_bar_when_file_is_behind() -> None:
    """文件停在接缝之前很多天（指数 10-23，接缝 10-30）：从最后一天的次日接，10-26~10-29 不能丢"""
    from update_lab_tushare import seam
    lab = bars([100.0, 101.0, 102.0])                        # 10-12 ~ 10-14
    since = D0 + timedelta(days=10)
    cut = seam(lab, since)
    assert cut == D0 + timedelta(days=3)
    merged, problem, _ = splice(lab, bars([100.0, 101.0, 102.0, 103.0, 104.0, 105.0]), cut)
    assert problem == "" and merged["close"].to_list() == [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    assert seam(bars([100.0] * 20), since) == since
