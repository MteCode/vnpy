"""
板块数据下载脚本的纯逻辑测试（不连网、不读 QMT）

运行：
    pytest examples/alpha_research/ashare_sector/test_sector_data.py -q
"""

import sys
from datetime import date, datetime
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))

from download_em_sector import call_unique, patient, pool_available, to_vt, unique_codes   # noqa: E402
from import_qmt_minute import kind_of, merge, missing_days             # noqa: E402
from snapshot_qmt_sector import parse_codes, read_sectors, same_members, vt_symbol   # noqa: E402


def bars(times: list[str], closes: list[float]) -> pl.DataFrame:
    return pl.DataFrame({
        "datetime": [datetime.strptime(t, "%Y-%m-%d %H:%M") for t in times],
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": [100] * len(times), "amount": [1000.0] * len(times),
    })


def test_em_code_mapping() -> None:
    assert to_vt("600000") == "600000.SSE" and to_vt("688981") == "688981.SSE"
    assert to_vt("1") == "000001.SZSE" and to_vt("300750") == "300750.SZSE"
    assert to_vt("920001") == "920001.BSE" and to_vt("830799") == "830799.BSE"
    assert to_vt("510300") == ""
    assert to_vt("SZ002086") == "002086.SZSE" and to_vt("SH603366") == "603366.SSE", "人气榜的代码带市场前缀"


def test_pool_available() -> None:
    empty = pl.DataFrame()
    some = pl.DataFrame({"a": [1]})
    assert not pool_available({"zt": empty, "strong": empty, "dt": some})
    assert pool_available({"zt": some, "strong": empty})


def test_garbled_em_table_is_refetched() -> None:
    """东财偶尔返回同一代码两行（错位）：重拉直到干净"""
    import pandas as pd
    replies = [pd.DataFrame({"代码": ["600261", "600261"], "x": [1, 2]}), pd.DataFrame({"代码": ["600261", "603131"], "x": [1, 2]})]
    df = call_unique(lambda **_: replies.pop(0), date="20261105")
    assert df["代码"].to_list() == ["600261", "603131"] and not replies
    assert unique_codes(pl.DataFrame()) and not unique_codes(pl.DataFrame({"代码": ["a", "a"]}))


def test_qmt_sector_files(tmp_path: Path) -> None:
    (tmp_path / "T概念").mkdir()
    (tmp_path / "T概念" / "CPO").write_text("300308.SZ,600487.SH,\n")
    (tmp_path / "T概念" / "sectorConfig.xml").write_text("<x/>")
    (tmp_path / "我的").mkdir()
    (tmp_path / "我的" / "自选").write_text("000001.SZ,")
    (tmp_path / "港股").mkdir()
    (tmp_path / "港股" / "科技").write_text("00700.HK,")
    df = read_sectors(tmp_path)
    assert df.filter(pl.col("category") == "T概念")["vt_symbol"].to_list() == ["300308.SZSE", "600487.SSE"]
    assert "我的" not in df["category"].to_list(), "用户自建板块不存"
    assert df.filter(pl.col("category") == "港股")["vt_symbol"].to_list() == [None]
    assert parse_codes("a,,b\r\nc") == ["a", "b", "c"]
    assert vt_symbol("830799.BJ") == "830799.BSE"
    assert same_members(df, df.reverse()), "顺序不同、成分相同算没变"
    assert not same_members(df, df.head(2))


def test_kind_of() -> None:
    assert kind_of("600000.SH") == "stock" and kind_of("300750.SZ") == "stock" and kind_of("688981.SH") == "stock"
    assert kind_of("000300.SH") == "index" and kind_of("000001.SH") == "index"
    assert kind_of("510300.SH") == "etf" and kind_of("159915.SZ") == "etf"
    assert kind_of("113052.SH") == "cb" and kind_of("123107.SZ") == "cb"
    assert kind_of("204001.SH") == "" and kind_of("000999.SH") == ""


def test_merge_appends_and_fills_gaps() -> None:
    old = bars(["2026-10-16 14:59", "2026-10-16 15:00", "2026-11-05 15:00"], [10.0, 10.1, 11.0])
    new = bars(["2026-10-16 15:00", "2026-10-19 09:31", "2026-11-05 15:00", "2026-11-11 15:00"], [10.1, 10.2, 11.0, 11.5])
    merged, msg = merge(old, new, cutoff=datetime(2026, 11, 11, 16, 0))
    assert merged is not None and "补进 2 根" in msg
    assert merged["datetime"].is_sorted() and merged.height == 5, "10-19 这根在原来最后一根之前也要补进来"


def test_merge_rejects_mismatch_and_respects_cutoff() -> None:
    old = bars(["2026-10-16 14:59", "2026-10-16 15:00"], [10.0, 10.1])
    bad = bars(["2026-10-16 14:59", "2026-10-16 15:00", "2026-10-19 09:31"], [9.0, 9.1, 10.2])
    merged, msg = merge(old, bad, cutoff=datetime(2026, 11, 11, 16, 0))
    assert merged is None and "对不上" in msg
    today = bars(["2026-11-11 10:00"], [10.0])
    merged, msg = merge(old, today, cutoff=datetime(2026, 11, 11))
    assert merged is None, "15:30 以前不导当天的 K 线"


def test_unfinished_last_day_is_not_imported_and_is_removed() -> None:
    """QMT 盘中下载的文件最后一天只到 14:15：这天不导；仓库里已经导进去的这种半天去掉"""
    old = bars(["2026-10-16 15:00", "2026-10-27 15:00", "2026-10-28 14:10", "2026-10-28 14:15"], [10.0, 10.5, 10.6, 10.7])
    partial = bars(["2026-10-27 15:00", "2026-10-28 14:10", "2026-10-28 14:15"], [10.5, 10.6, 10.7])
    merged, msg = merge(old, partial, cutoff=datetime(2026, 11, 11, 16, 0))
    assert merged is not None and "去掉" in msg
    assert merged["datetime"].max() == datetime(2026, 10, 27, 15, 0)

    full = bars(["2026-10-28 14:15", "2026-10-28 15:00", "2026-10-29 15:00"], [10.8, 10.9, 11.0])
    merged, _ = merge(merged, full, cutoff=datetime(2026, 11, 11, 16, 0))
    assert merged is not None
    assert merged.filter(pl.col("datetime") == datetime(2026, 10, 28, 14, 15))["close"].to_list() == [10.8], "重叠以 QMT 新文件为准"

    old_history = bars(["2025-11-03 14:00"], [5.0])
    merged, _ = merge(old_history, bars(["2025-11-03 14:00"], [5.0]), cutoff=datetime(2026, 11, 11))
    assert merged is None, "2026-10-16 以前的原有数据不动"


def test_missing_days() -> None:
    table = bars(["2026-10-16 15:00", "2026-10-21 15:00"], [1.0, 1.0])
    days = [date(2026, 10, d) for d in (16, 19, 20, 21, 22)]
    assert missing_days(table, date(2026, 10, 16), days) == [date(2026, 10, 19), date(2026, 10, 20)]


def test_patient_waits_only_on_rate_limit() -> None:
    class Push2RateLimitError(Exception):
        pass

    calls = []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise Push2RateLimitError("限流")
        return "ok"

    assert patient(flaky, waits=(0, 0, 0)) == "ok" and len(calls) == 3, "限流就等一会儿再试"

    def broken() -> None:
        calls.append(1)
        raise ValueError("别的错")

    calls.clear()
    try:
        patient(broken, waits=(0, 0))
    except ValueError:
        pass
    assert len(calls) == 1, "不是限流的错误不等，直接抛出"

    def always() -> None:
        raise Push2RateLimitError("限流")

    try:
        patient(always, waits=(0,))
    except Push2RateLimitError:
        return
    raise AssertionError("一直限流，等完了要抛出")
