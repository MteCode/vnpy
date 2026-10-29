"""
信号桥：QMT 送出的日线消息转实验室 K 线、与实验室重叠日比对、信号消息

运行：
    pytest qmt_builtin/test_qmt_signal_bridge.py -q
"""

import sys
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import ashare20w_qmt as q          # noqa: E402
import qmt_signal_bridge as b      # noqa: E402

from vnpy.alpha import AlphaLab    # noqa: E402


def qmt_message() -> dict:
    """用 QMT 侧的 build_bars_message 造一条消息，保证两边格式一致"""
    bars = {
        "600000.SH": {"dates": ["20261028", "20261029"], "open": [10.0, 11.0], "high": [10.5, 11.5],
                      "low": [9.5, 10.5], "close": [10.2, 11.2], "volume": [1000.0, 2000.0],
                      "amount": [1.0e6, 2.0e6]},
        "000001.SZ": {"dates": ["20261028", "20261029"], "open": [5.0, 5.0], "high": [5.0, 5.0],
                      "low": [5.0, 5.0], "close": [5.0, 5.0], "volume": [300.0, 0.0],
                      "amount": [1.5e5, 0.0]},
    }
    raw = {"600000.SH": {"20261028": 9.8, "20261029": 9.9}}
    index = {"000300.SH": {"dates": ["20261029"], "open": [4000.0], "high": [4010.0], "low": [3990.0],
                           "close": [4005.0], "volume": [1.0e7], "amount": [1.0e10]}}
    return q.build_bars_message("20261029", ["20261028", "20261029"], {"600000.SH": "浦发银行"}, bars, raw, index)


def test_message_to_bars_units_raw_close_and_suspended() -> None:
    bars = b.message_to_bars(qmt_message())
    assert sorted(bars) == ["000001.SZSE", "000300.SSE", "600000.SSE"]
    pf = bars["600000.SSE"]
    assert [x.datetime for x in pf] == [datetime(2026, 10, 28), datetime(2026, 10, 29)]
    assert pf[1].volume == 200000, "成交量 手 -> 股"
    assert pf[1].turnover == 2.0e6
    assert pf[1].open_interest == 9.9, "不复权收盘价放 open_interest"
    assert len(bars["000001.SZSE"]) == 1, "停牌日（量为 0）跳过"
    assert bars["000001.SZSE"][0].open_interest == 5.0, "没有不复权价时回退为复权收盘"
    assert bars["000300.SSE"][0].close_price == 4005.0


def test_message_format_checked() -> None:
    msg = qmt_message()
    msg["volume_unit"] = "share"
    with pytest.raises(ValueError):
        b.message_to_bars(msg)


def test_check_overlap_and_ingest(tmp_path: Path) -> None:
    lab = AlphaLab(str(tmp_path))
    old = b.message_to_bars(qmt_message())["600000.SSE"][:1]      # 实验室已有 10-28
    lab.save_bar_data(old)

    msg = qmt_message()
    checked, bad = b.check_overlap(lab, b.message_to_bars(msg))
    assert checked == 1 and bad == []

    msg["bars"]["600000.SH"][0][4] = 10.3                        # 10-28 收盘价对不上（复权基准不同）
    checked, bad = b.check_overlap(lab, b.message_to_bars(msg))
    assert len(bad) == 1 and "收盘" in bad[0]
    with pytest.raises(RuntimeError):
        b.ingest(lab, msg)
    assert pl.read_parquet(tmp_path / "daily" / "600000.SSE.parquet").height == 1, "不一致时整批不写"

    assert b.ingest(lab, qmt_message()) == 3
    df = pl.read_parquet(tmp_path / "daily" / "600000.SSE.parquet")
    assert df["datetime"].dt.strftime("%Y%m%d").to_list() == ["20261028", "20261029"]
    assert (tmp_path / "daily" / "000300.SSE.parquet").exists()


def test_signal_message(tmp_path: Path) -> None:
    (tmp_path / "signal").mkdir()
    pl.DataFrame({
        "datetime": [datetime(2026, 10, 28)] * 2 + [datetime(2026, 10, 29)] * 3,
        "vt_symbol": ["600000.SSE", "000001.SZSE", "600000.SSE", "000001.SZSE", "300001.SZSE"],
        "signal": [0.1, 0.2, 0.05, 0.3, -0.1],
    }).write_parquet(tmp_path / "signal" / "walkforward.parquet")
    msg = b.signal_message(tmp_path, "walkforward")
    assert msg["type"] == "signal" and msg["signal_day"] == "20261029"
    assert msg["scores"] == [["000001.SZ", 0.3], ["600000.SH", 0.05], ["300001.SZ", -0.1]]
    assert b.signal_message(tmp_path, "nothing") is None


def test_signal_message_accepted_by_qmt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """桥发出的信号能通过 QMT 侧的检查（格式两边一致）"""
    (tmp_path / "signal").mkdir()
    codes = [f"600{i:03d}.SSE" for i in range(40)]
    pl.DataFrame({
        "datetime": [datetime(2026, 10, 29)] * len(codes),
        "vt_symbol": codes,
        "signal": [-i / 100 for i in range(len(codes))],
    }).write_parquet(tmp_path / "signal" / "walkforward.parquet")
    msg = b.signal_message(tmp_path, "walkforward")
    own = [(b.to_qmt_code(c), 0.0) for c in codes]
    monkeypatch.setattr(q, "MIN_EXTERNAL_COUNT", 10)
    scores, note, block = q.check_external_signal(msg, "20261029", own, False)
    assert not block and scores[0] == ("600000.SH", 0.0) and "排名相关 1.0000" in note
