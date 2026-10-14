"""
每日信号生产的校验与替换测试

这个任务是无人值守跑的，所以它的失败模式几乎全是"不报错但结果是错的"：
行情没更新到今天、股票池塌缩、信号文件写了一半。校验这一层挡住的就是
这些情况，必须有测试兜住——它本身出错的话，错误的信号会在第二天开盘
被策略拿去交易。

运行：
    pytest test_daily_signal.py -v
"""

import sys
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from run_daily_signal import (                            # noqa: E402
    MIN_COVERAGE_RATIO,
    MIN_SYMBOLS_LAST_DAY,
    describe_signal,
    find_calendar_gaps,
    promote,
    resolve_download_start,
    resolve_target_date,
    validate,
)


TODAY = "2026-10-14"

# 2026-10-14 是周三；10/10 周六、10/11 周日休市
CALENDAR = [
    "2026-10-08", "2026-10-09", "2026-10-12", "2026-10-13", "2026-10-14",
]


def write_signal(path: Path, dates: list[str], symbols_per_day: int) -> Path:
    """造一份信号文件"""
    rows: list[dict] = []

    for d in dates:
        for i in range(symbols_per_day):
            rows.append({
                "datetime": datetime.strptime(d, "%Y-%m-%d"),
                "vt_symbol": f"{600000 + i}.SSE",
                "signal": 0.5 - i / symbols_per_day,
            })

    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(path)

    return path


# ----------------------------------------------------------------------
# describe_signal
# ----------------------------------------------------------------------
def test_describe_signal(tmp_path: Path) -> None:
    """关键指标读取正确"""
    p = write_signal(tmp_path / "s.parquet", ["2026-10-13", TODAY], 50)

    m = describe_signal(p)

    assert m["rows"] == 100
    assert m["dates"] == 2
    assert m["last_date"] == TODAY
    assert m["symbols_last_day"] == 50


def test_describe_empty_signal(tmp_path: Path) -> None:
    """空文件不抛异常，交给validate去判定"""
    p = tmp_path / "empty.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"datetime": [], "vt_symbol": [], "signal": []}).write_parquet(p)

    assert describe_signal(p)["rows"] == 0


# ----------------------------------------------------------------------
# validate
# ----------------------------------------------------------------------
def test_validate_passes_on_good_signal(tmp_path: Path) -> None:
    """正常情况返回指标，并带上旧信号的对照"""
    live = write_signal(tmp_path / "live.parquet", ["2026-10-12", "2026-10-13"], 4000)
    staging = write_signal(
        tmp_path / "staging.parquet", ["2026-10-12", "2026-10-13", TODAY], 4000
    )

    m = validate(staging, live, TODAY, [])

    assert m["last_date"] == TODAY
    assert m["dates"] == 3
    assert m["prev_last_date"] == "2026-10-13"
    assert m["prev_dates"] == 2


def test_validate_rejects_missing_file(tmp_path: Path) -> None:
    """信号根本没生成"""
    with pytest.raises(RuntimeError, match="没生成"):
        validate(tmp_path / "nope.parquet", tmp_path / "live.parquet", TODAY, [])


def test_validate_rejects_empty_file(tmp_path: Path) -> None:
    """生成了但是空的"""
    staging = tmp_path / "staging.parquet"
    staging.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"datetime": [], "vt_symbol": [], "signal": []}).write_parquet(staging)

    with pytest.raises(RuntimeError, match="为空"):
        validate(staging, tmp_path / "live.parquet", TODAY, [])


def test_validate_rejects_stale_date(tmp_path: Path) -> None:
    """
    信号日期没前进到今天

    这是最常见的静默失败：miniQMT 当日数据还没落地，下载"成功"了但
    其实没拿到今天的K线，信号照样算出来、日期还是昨天。顶上去的话
    第二天开盘策略拿着过期排名交易，而且调仓周期永远不前进。
    """
    staging = write_signal(tmp_path / "staging.parquet", ["2026-10-12", "2026-10-13"], 4000)

    with pytest.raises(RuntimeError, match="不是目标日"):
        validate(staging, tmp_path / "live.parquet", TODAY, [])


def test_validate_rejects_collapsed_universe(tmp_path: Path) -> None:
    """
    最新交易日的股票数明显偏少

    行情出现大面积缺口时信号还是能算出来，只是覆盖的股票少了一大半。
    前10名可能全是数据有问题的票。
    """
    staging = write_signal(
        tmp_path / "staging.parquet", ["2026-10-13", TODAY], MIN_SYMBOLS_LAST_DAY - 1
    )

    with pytest.raises(RuntimeError, match="低于下限"):
        validate(staging, tmp_path / "live.parquet", TODAY, [])


def test_validate_rejects_truncated_history(tmp_path: Path) -> None:
    """
    新信号覆盖的交易日比现有的少

    说明行情被截断了。策略用信号里的交易日数计调仓周期，倒退会让
    周期计数错乱。
    """
    live = write_signal(
        tmp_path / "live.parquet",
        ["2026-10-09", "2026-10-12", "2026-10-13"], 4000
    )
    staging = write_signal(tmp_path / "staging.parquet", ["2026-10-13", TODAY], 4000)

    with pytest.raises(RuntimeError, match="行情可能被截断"):
        validate(staging, live, TODAY, [])


def test_validate_works_without_existing_live(tmp_path: Path) -> None:
    """首次运行时没有旧信号可对照，不该因此失败"""
    staging = write_signal(tmp_path / "staging.parquet", ["2026-10-13", TODAY], 4000)

    m = validate(staging, tmp_path / "live.parquet", TODAY, [])

    assert m["last_date"] == TODAY
    assert "prev_dates" not in m


# ----------------------------------------------------------------------
# promote
# ----------------------------------------------------------------------
def test_promote_replaces_and_backs_up(tmp_path: Path) -> None:
    """替换后旧信号留一份备份，出问题能手工回退"""
    live = write_signal(tmp_path / "walkforward.parquet", ["2026-10-13"], 10)
    staging = write_signal(tmp_path / "walkforward_staging.parquet", ["2026-10-13", TODAY], 10)

    promote(staging, live)

    assert not staging.exists(), "暂存文件应该被改名掉"
    assert describe_signal(live)["last_date"] == TODAY
    assert describe_signal(tmp_path / "walkforward.parquet.prev")["last_date"] == "2026-10-13"


def test_promote_without_existing_live(tmp_path: Path) -> None:
    """首次运行时没有旧文件可备份"""
    live = tmp_path / "walkforward.parquet"
    staging = write_signal(tmp_path / "walkforward_staging.parquet", [TODAY], 10)

    promote(staging, live)

    assert describe_signal(live)["last_date"] == TODAY
    assert not (tmp_path / "walkforward.parquet.prev").exists()


def test_live_signal_is_never_half_written(tmp_path: Path) -> None:
    """
    校验失败时实盘读的那份文件一点都不能动

    这是整个暂存+原子替换设计的目的：策略每个交易日9:31读这个文件，
    读到半截或读到坏数据都不会报错，会直接拿去交易。
    """
    live = write_signal(tmp_path / "walkforward.parquet", ["2026-10-12", "2026-10-13"], 4000)
    before = live.read_bytes()

    # 造一份日期没前进的坏信号
    staging = write_signal(
        tmp_path / "walkforward_staging.parquet", ["2026-10-12", "2026-10-13"], 4000
    )

    with pytest.raises(RuntimeError):
        validate(staging, live, TODAY, [])

    assert live.read_bytes() == before, "校验失败不该碰实盘信号"
    assert describe_signal(live)["last_date"] == "2026-10-13"


# ----------------------------------------------------------------------
# 目标交易日
# ----------------------------------------------------------------------
def at(stamp: str) -> datetime:
    """造一个本地时刻"""
    return datetime.strptime(stamp, "%Y-%m-%d %H:%M")


def test_target_is_today_after_close() -> None:
    """收盘后跑，目标就是今天"""
    assert resolve_target_date(CALENDAR, at("2026-10-14 17:00")) == "2026-10-14"


def test_target_is_previous_day_before_close() -> None:
    """
    盘前或盘中跑，目标是上一个交易日

    这是 StartWhenAvailable 补跑的关键一条：机器周三17:00没开、周四08:00
    开机补跑时，目标必须是周三——按"今天"算会瞄准还没收盘的周四然后被
    挡掉，周三那期永远补不上，而周三那期恰恰就是周四9:31要用的。
    """
    assert resolve_target_date(CALENDAR, at("2026-10-14 08:00")) == "2026-10-13"
    assert resolve_target_date(CALENDAR, at("2026-10-14 11:30")) == "2026-10-13"


def test_target_on_weekend_is_last_trading_day() -> None:
    """周末跑，目标是上周五，而不是「非交易日、跳过」"""
    weekend = CALENDAR[:2]                     # 10/08、10/09，之后是周末
    assert resolve_target_date(weekend, at("2026-10-10 17:00")) == "2026-10-09"
    assert resolve_target_date(weekend, at("2026-10-11 09:00")) == "2026-10-09"


def test_force_treats_today_as_closed() -> None:
    """--force 把今天当成已收盘"""
    assert resolve_target_date(CALENDAR, at("2026-10-14 10:00"), force=True) == "2026-10-14"


def test_target_empty_without_calendar() -> None:
    """查不到日历就定不出目标日，调用方按失败处理"""
    assert resolve_target_date([], at("2026-10-14 17:00")) == ""


# ----------------------------------------------------------------------
# 交易日缺口
# ----------------------------------------------------------------------
def test_no_gap_when_every_trading_day_present(tmp_path: Path) -> None:
    """信号覆盖了窗口内每个交易日"""
    p = write_signal(tmp_path / "s.parquet", CALENDAR, 10)

    assert find_calendar_gaps(p, CALENDAR, TODAY) == []


def test_interior_gap_is_detected(tmp_path: Path) -> None:
    """
    中间缺的交易日必须被发现

    交易日总数这个指标结构上看不见中间的洞：任务停了几周再跑，新信号比
    旧的多了几周、总数反而上升，`new["dates"] < old["dates"]` 永远不会
    触发。而缺口会让跨缺口的收益率、动量、波动率全部算错。
    """
    holed = [d for d in CALENDAR if d not in ("2026-10-09", "2026-10-12")]
    p = write_signal(tmp_path / "s.parquet", holed, 10)

    assert find_calendar_gaps(p, CALENDAR, TODAY) == ["2026-10-09", "2026-10-12"]


def test_gap_check_ignores_dates_before_signal_start(tmp_path: Path) -> None:
    """信号起点之前的交易日不算缺口，否则每次运行都会被陈年老洞挡住"""
    p = write_signal(tmp_path / "s.parquet", CALENDAR[-2:], 10)

    assert find_calendar_gaps(p, CALENDAR, TODAY) == []


def test_gap_check_ignores_dates_after_target(tmp_path: Path) -> None:
    """目标日之后的交易日不算缺口"""
    p = write_signal(tmp_path / "s.parquet", CALENDAR[:-1], 10)

    assert find_calendar_gaps(p, CALENDAR, "2026-10-13") == []


def test_validate_rejects_a_holed_signal(tmp_path: Path) -> None:
    """缺口要能一路挡住替换"""
    holed = [d for d in CALENDAR if d != "2026-10-12"]
    staging = write_signal(tmp_path / "staging.parquet", holed, 4000)

    with pytest.raises(RuntimeError, match="缺了"):
        validate(staging, tmp_path / "live.parquet", TODAY, CALENDAR)


# ----------------------------------------------------------------------
# 覆盖率日环比
# ----------------------------------------------------------------------
def test_validate_rejects_coverage_drop_vs_previous(tmp_path: Path) -> None:
    """
    绝对下限挡不住的覆盖率下滑

    实际约4600只，3000的绝对下限等于容忍35%的股票凭空消失。
    """
    live = write_signal(tmp_path / "live.parquet", ["2026-10-13"], 4600)
    staging = write_signal(tmp_path / "staging.parquet", ["2026-10-13", TODAY], 4000)

    assert 4000 > MIN_SYMBOLS_LAST_DAY, "这一条必须是绝对下限放过、日环比拦住"
    assert 4000 < 4600 * MIN_COVERAGE_RATIO

    with pytest.raises(RuntimeError, match="不足上一期"):
        validate(staging, live, TODAY, [])


def test_validate_allows_mild_coverage_change(tmp_path: Path) -> None:
    """正常的停牌波动不该拦"""
    live = write_signal(tmp_path / "live.parquet", ["2026-10-13"], 4600)
    staging = write_signal(tmp_path / "staging.parquet", ["2026-10-13", TODAY], 4550)

    assert validate(staging, live, TODAY, [])["symbols_last_day"] == 4550


# ----------------------------------------------------------------------
# 下载起始日
# ----------------------------------------------------------------------
def test_download_start_widens_when_signal_is_far_behind(tmp_path: Path) -> None:
    """
    信号落后很多时窗口自动张开

    固定取「今天往前30个自然日」的话，任务停了超过30天再跑，更早漏掉的
    交易日就永远不在请求范围内，实验室里留下一个永久的洞。
    """
    live = write_signal(tmp_path / "live.parquet", ["2026-08-20"], 10)

    start = resolve_download_start(live, 30, at("2026-10-14 17:00"))

    assert start == "2026-08-15", f"应锚在信号日期前5天，实际{start}"


def test_download_start_keeps_minimum_window(tmp_path: Path) -> None:
    """信号是最新的时候也要保留最小回看窗口"""
    live = write_signal(tmp_path / "live.parquet", ["2026-10-13"], 10)

    start = resolve_download_start(live, 30, at("2026-10-14 17:00"))

    assert start == "2026-09-14", f"不该窄于30个自然日，实际{start}"


def test_download_start_without_existing_signal(tmp_path: Path) -> None:
    """首次运行没有锚点，退回固定窗口"""
    start = resolve_download_start(tmp_path / "nope.parquet", 30, at("2026-10-14 17:00"))

    assert start == "2026-09-14"
