"""
外部信号桥：经共享内存收 QMT 内置策略收盘后送来的日线，更新实验室、重算信号，再把信号送回 QMT

miniQMT 停用后（2026-10-28）本地拿不到行情，17:00 的每日信号任务失效。现在由 QMT 内置策略
ashare20w_qmt.py 在 15:40 把最近 10 个交易日的全市场日线、交易日历、证券简称写进共享内存，
本程序收到后做原来那个任务做的事，信号写回共享内存，QMT 次日 09:20 读取、交叉核对后下单。

前台运行（Ctrl+C 退出），屏幕和 <lab>/log/qmt_bridge_<日期>.log 各写一份：
    python qmt_builtin/qmt_signal_bridge.py

流程
----
1. 启动时把实验室里最新一期信号送到 SHM_SIGNAL
2. 每 2 秒看一次 SHM_BARS。收到第 T 天的日线：
   - 实验室信号已经是 T 的：重新送一次，不重算
   - 先和实验室已有的重叠日比对收盘价、成交量（复权基准或单位不对就停，不写入）
   - 写进实验室日线：等比后复权，成交量 手→股，不复权收盘价放 open_interest（与 download_data_qmt.py 相同）；
     基准指数、全市场股票池、合约参数同样更新
   - 交易日历、证券简称存成 JSON，调用 run_daily_signal.py --skip-download 重算
     （ST 名单刷新并与 QMT 简称交叉核对、校验、原子替换都在里面，约 80 分钟）
   - 成功后把 T 的信号送到 SHM_SIGNAL
3. 失败只记日志，程序继续运行；修好后重启本程序，会重新读取 QMT 最近一次送来的日线

一个通道一个写者：SHM_BARS 只有 QMT 写，SHM_SIGNAL 只有本程序写，所以本程序同一时间只能开一个（启动时检查）。
共享内存只要有一方开着就在：本程序重启不影响 QMT 已送来的日线，QMT 重启也不影响已送出的信号。
"""

import argparse
import ctypes
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import polars as pl

HERE: Path = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from shm_channel import SHM_BARS, SHM_SIGNAL, ShmChannel      # noqa: E402

from vnpy.trader.constant import Exchange, Interval            # noqa: E402
from vnpy.trader.object import BarData                         # noqa: E402
from vnpy.alpha import AlphaLab                                # noqa: E402

from download_common import (                                   # noqa: E402
    build_universe_components,
    lab_stock_symbols,
    save_contract_settings,
    to_market_suffix,
    to_vt_symbol,
)

DEFAULT_LAB: str = r"D:\WorkSpace\alpha_lab\ashare10y_v2"
DEFAULT_SIGNAL: str = "walkforward"
MARKET_UNIVERSE_KEY: str = "ASHARE"

# 与 QMT 侧 build_bars_message 的列顺序一致
FIELDS: list[str] = ["date", "open", "high", "low", "close", "volume", "amount", "raw_close"]
# QMT 日线成交量单位是手（download_data_qmt.py 的 QMT_EXPECTED_UNITS 同样标定为 100）
LOT: int = 100

# 与实验室重叠日比对的门槛：抽样只数、允许的相对误差
OVERLAP_SAMPLE: int = 200
OVERLAP_TOLERANCE: float = 1e-6

POLL_SECONDS: float = 2.0
MUTEX_NAME: str = "Local\\ashare20w_signal_bridge"

LOG_FILE = None


def log(message: str) -> None:
    """带时间戳，屏幕和日志文件各写一份"""
    line: str = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {message}"
    print(line, flush=True)
    if LOG_FILE:
        LOG_FILE.write(line + "\n")
        LOG_FILE.flush()


def single_instance() -> bool:
    """命名互斥量：已经有一个桥在运行时返回 False（SHM_SIGNAL 只能有一个写者）"""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    single_instance.handle = handle                            # 进程退出前一直持有
    return bool(handle) and ctypes.get_last_error() != 183     # ERROR_ALREADY_EXISTS


def to_qmt_code(vt_symbol: str) -> str:
    """600000.SSE -> 600000.SH"""
    return f"{vt_symbol.split('.')[0]}.{to_market_suffix(vt_symbol)}"


def rows_to_bars(code: str, rows: list[list]) -> list[BarData]:
    """QMT 送来的一只股票的行（[日期, 开, 高, 低, 收, 量(手), 额, 不复权收盘]）转成 BarData，停牌日（量为 0）跳过"""
    symbol, exchange_str = to_vt_symbol(code).split(".")
    exchange: Exchange = Exchange(exchange_str)

    bars: list[BarData] = []
    for date, open_, high, low, close, volume, amount, raw_close in rows:
        if not close or not volume:
            continue
        bars.append(BarData(
            symbol=symbol,
            exchange=exchange,
            datetime=datetime.strptime(str(date), "%Y%m%d"),
            interval=Interval.DAILY,
            open_price=float(open_),
            high_price=float(high),
            low_price=float(low),
            close_price=float(close),
            volume=float(volume) * LOT,
            turnover=float(amount),
            open_interest=float(raw_close) if raw_close else float(close),   # 不复权真实收盘价，拿不到回退为复权价
            gateway_name="QMT",
        ))
    return bars


def message_to_bars(msg: dict) -> dict[str, list[BarData]]:
    """整条日线消息转成 {vt_symbol: [BarData]}（个股和基准指数）"""
    if msg.get("fields") != FIELDS or msg.get("volume_unit") != "lot":
        raise ValueError(f"日线消息格式不对：fields={msg.get('fields')} volume_unit={msg.get('volume_unit')}")

    out: dict[str, list[BarData]] = {}
    for code, rows in {**msg["bars"], **msg.get("index", {})}.items():
        bars: list[BarData] = rows_to_bars(code, rows)
        if bars:
            out[bars[0].vt_symbol] = bars
    return out


def check_overlap(lab: AlphaLab, bars: dict[str, list[BarData]], sample: int = OVERLAP_SAMPLE) -> tuple[int, list[str]]:
    """
    与实验室已有的重叠日比对收盘价（等比后复权）和成交量：(比对的K线数, 不一致的描述)

    save_bar_data 旧值恒胜，重叠日本身不会被改写；但复权基准或单位一旦不同，新追加的K线和历史就接不上，
    因子会静默失效。所以先比，不一致就整批不写
    """
    checked: int = 0
    bad: list[str] = []
    for vt_symbol in sorted(bars)[:: max(1, len(bars) // sample)]:
        path: Path = lab.daily_path / f"{vt_symbol}.parquet"
        if not path.exists():
            continue
        old: pl.DataFrame = pl.read_parquet(path, columns=["datetime", "close", "volume"])
        old_rows: dict = {d: (c, v) for d, c, v in old.iter_rows()}
        for bar in bars[vt_symbol]:
            row = old_rows.get(bar.datetime)
            if row is None:
                continue
            checked += 1
            for name, new_value, old_value in (("收盘", bar.close_price, row[0]), ("成交量", bar.volume, row[1])):
                if abs(new_value - old_value) > OVERLAP_TOLERANCE * max(abs(old_value), 1.0):
                    bad.append(f"{vt_symbol} {bar.datetime:%Y-%m-%d} {name} 实验室 {old_value} / QMT {new_value}")
    return checked, bad


def ingest(lab: AlphaLab, msg: dict) -> int:
    """把日线消息写进实验室，返回写入的标的数"""
    bars: dict[str, list[BarData]] = message_to_bars(msg)

    checked, bad = check_overlap(lab, bars)
    if bad:
        raise RuntimeError(f"与实验室重叠日不一致 {len(bad)} 处（共比对 {checked} 根），不写入：{bad[:5]}")
    log(f"与实验室重叠日比对 {checked} 根K线，一致")

    for symbol_bars in bars.values():
        lab.save_bar_data(symbol_bars)

    stocks: list[str] = [to_vt_symbol(c) for c in msg["bars"]]
    universe: list[str] = sorted(set(stocks) | set(lab_stock_symbols(lab)))
    components: dict[str, list[str]] = build_universe_components(lab, universe, MARKET_UNIVERSE_KEY)
    if components:
        lab.save_component_data(MARKET_UNIVERSE_KEY, components)
    save_contract_settings(lab, sorted(bars))

    return len(bars)


def signal_message(lab: Path, name: str) -> dict | None:
    """实验室最新一期信号：{"type": "signal", "signal_day", "scores": [[QMT代码, 得分], ...]}（得分从高到低）"""
    path: Path = lab / "signal" / f"{name}.parquet"
    if not path.exists():
        return None
    df: pl.DataFrame = pl.read_parquet(path)
    if df.is_empty():
        return None
    last = df["datetime"].max()
    day: pl.DataFrame = df.filter(pl.col("datetime") == last).sort("signal", descending=True)
    return {
        "type": "signal",
        "signal_day": last.strftime("%Y%m%d"),
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": name,
        "scores": [[to_qmt_code(s), round(float(v), 8)] for s, v in zip(day["vt_symbol"], day["signal"], strict=True)],
    }


def publish(channel: ShmChannel, lab: Path, name: str) -> str:
    """把最新一期信号写进 SHM_SIGNAL，返回信号日"""
    msg: dict | None = signal_message(lab, name)
    if msg is None:
        log(f"实验室没有信号 {name}，暂不发送")
        return ""
    seq: int = channel.write(msg)
    log(f"已发送信号 {msg['signal_day']}：{len(msg['scores'])} 只，第 {seq} 条。前 5：{msg['scores'][:5]}")
    return msg["signal_day"]


def run_signal(lab: Path, name: str, day: str, msg: dict) -> None:
    """日历、简称存成 JSON，前台调用 run_daily_signal.py 重算信号（输出直接显示在本窗口）"""
    folder: Path = lab / "log" / "qmt_bridge"
    folder.mkdir(parents=True, exist_ok=True)
    calendar_path: Path = folder / f"calendar_{day}.json"
    names_path: Path = folder / f"names_{day}.json"
    calendar_path.write_text(json.dumps(msg["calendar"]), encoding="utf-8")
    names_path.write_text(json.dumps(msg["names"], ensure_ascii=False), encoding="utf-8")

    cmd: list[str] = [
        sys.executable, "run_daily_signal.py",
        "--lab", str(lab),
        "--signal-name", name,
        "--skip-download",
        "--skip-concepts",
        "--calendar-json", str(calendar_path),
        "--qmt-names-json", str(names_path),
    ]
    log(f"开始重算信号（约 80 分钟）：{' '.join(cmd[1:])}")
    result = subprocess.run(cmd, cwd=HERE.parent)
    if result.returncode != 0:
        raise RuntimeError(f"run_daily_signal.py 失败，退出码 {result.returncode}，详见 {lab / 'log'}")


def handle_bars(msg: dict, lab_path: Path, name: str, channel: ShmChannel) -> None:
    """处理一条日线消息"""
    day: str = str(msg.get("day", ""))
    log(f"收到 QMT 日线 {day}：{len(msg.get('bars', {}))} 只")

    current: dict | None = signal_message(lab_path, name)
    if current and current["signal_day"] == day:
        log(f"实验室信号已经是 {day} 的，不重算")
        publish(channel, lab_path, name)
        return

    count: int = ingest(AlphaLab(str(lab_path)), msg)
    log(f"已写入实验室 {count} 个标的")

    run_signal(lab_path, name, day, msg)

    if publish(channel, lab_path, name) != day:
        raise RuntimeError(f"重算完成但最新信号不是 {day}")


def main() -> int:
    global LOG_FILE

    parser = argparse.ArgumentParser(description="QMT 共享内存信号桥")
    parser.add_argument("--lab", default=DEFAULT_LAB)
    parser.add_argument("--signal-name", default=DEFAULT_SIGNAL)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    lab_path: Path = Path(args.lab)
    (lab_path / "log").mkdir(parents=True, exist_ok=True)
    LOG_FILE = (lab_path / "log" / f"qmt_bridge_{datetime.now():%Y%m%d}.log").open("a", encoding="utf-8")

    if not single_instance():
        log("已经有一个信号桥在运行，本窗口退出（信号通道只能有一个写者）")
        return 1

    signal_ch = ShmChannel(SHM_SIGNAL)
    bars_ch = ShmChannel(SHM_BARS)
    log(f"信号桥启动：收 {SHM_BARS}，发 {SHM_SIGNAL}，实验室 {lab_path}。前台运行，Ctrl+C 退出")
    publish(signal_ch, lab_path, args.signal_name)

    try:
        while True:
            msg = bars_ch.read_new()
            if msg:
                seq, ts, obj = msg
                log(f"QMT 第 {seq} 条消息（{datetime.fromtimestamp(ts):%Y-%m-%d %H:%M:%S} 写入）")
                if obj.get("type") != "bars":
                    log(f"不是日线消息：{obj.get('type')}，忽略")
                else:
                    try:
                        handle_bars(obj, lab_path, args.signal_name, signal_ch)
                    except Exception as e:                       # noqa: BLE001
                        log(f"失败：{e}。QMT 拿到的仍是上一期信号（信号日不对时 QMT 用自己算的）。修好后重启本程序")
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        log("信号桥退出")
    finally:
        bars_ch.close()
        signal_ch.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
