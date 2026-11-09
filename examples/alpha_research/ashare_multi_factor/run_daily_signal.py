"""
每日信号生产

收盘后跑一遍：更新行情 -> 重算因子与信号 -> 校验 -> 原子替换实盘读的信号文件
-> 两段式信号（<name>_twostage，QMT 实盘 TWO_STAGE 的选股方式，用来与 QMT 日志核对）。
由 run_daily_signal.bat 挂在 Windows 计划任务 AShareDailySignal 上，交易日 20:30 执行。

为什么要原子替换
----------------
实盘策略每个交易日 9:31 读 signal/<name>.parquet。直接往这个文件上写，
中途崩了就留下一个半截文件，第二天开盘策略拿着它交易而且不会报错。
所以先写到 <name>_staging，校验通过后才改名顶上去：实盘读到的永远是
上一份完好的或者新的完好的，不存在中间状态。

为什么整体重算而不做增量
------------------------
实测全量只要几分钟——因子计算是唯一的大头，滚动训练只是在已算好的因子上
求IC均值。整体重算换来两个好处：因子权重在跨年时自动刷新，不需要额外维护
一份权重文件；每天的信号都由同一条代码路径产生，不会出现"增量路径和全量
路径结果不一致"这种只在月底才暴露的问题。

行情来源：tushare（2026-11-06 起）
---------------------------------
miniQMT 2026-10-26 起不能用了，行情改由 update_lab_tushare.py 从 tushare 续接：
下载窗口锚在实验室最后一根K线上（任务停了几周再跑也不会留洞），每次重写最后
5 个交易日（当晚复权因子晚到也能自愈），接缝按重叠日缩放到实验室的 QMT 后复权口径。
细节见该脚本的说明。miniQMT 时期的增量写入在除权日留下了没复权的K线（"旧值恒胜"，
重新下载盖不掉），2026-11-06 已用 tushare 重写 09-21 以后的部分。

tushare 当天的日线、复权因子傍晚才齐，下载脚本 20 点前不拉当天，所以已收盘的
判定是 20:30（EARLIEST_HOUR/MINUTE），计划任务要排在这之后。校验会查最近 120 个
交易日有没有洞（见 find_calendar_gaps）——总量型的指标看不见中间的缺口。

剔除 ST 是硬性条件
------------------
重算信号之前先刷新 ST 区间（download_st_data.py）。每天都可能有新戴帽，
用前一天的名单训练，新戴帽的股票当晚就会排进信号头部。刷新失败整个任务
就失败，不拿过期名单凑合；run_walkforward.py 在没有 ST 数据时也会直接报错。
实盘策略另有一道按证券简称的买入拦截，两层互为兜底。

调仓周期依赖这个任务
--------------------
策略用信号文件里的交易日数来计调仓周期。这个任务不跑，信号日期不前进，
策略就永远不到调仓周期——是个安全方向的失败（不调仓，而不是乱调仓），
但组合会一直不换股。所以任务的成败要能被看见：结果写进
signal/.daily_status.json，失败时退出码非0，计划任务历史里能看到。

用法：
    python run_daily_signal.py                      # 跑今天
    python run_daily_signal.py --skip-download      # 只重算信号，不碰行情
    python run_daily_signal.py --force              # 跳过交易日和收盘时间检查

--force 把今天当成已收盘。盘中用它更新行情会把半截K线永久写进实验室，
只在确认当天行情已经收完（或配合 --skip-download）时才用。

目标日是"最后一个已收盘的交易日"，不是"今天"
----------------------------------------------
计划任务设了 StartWhenAvailable：机器周三17:00没开、周四08:00开机补跑时，
按"今天"算就会瞄准还没收盘的周四、被收盘时间闸门挡掉，周三那期永远补不上，
周四9:31只能用周二的信号。而周三那期恰恰就是周四开盘要用的。
所以补跑瞄准周三，周末跑则瞄准周五。

目标日的信号已经存在就直接退出，所以周末和重复补跑都是秒级空转，
不会白跑一遍几十分钟的全量重算。

退出码：
    0  成功，或今天不是交易日（正常空转）
    1  失败，详情看日志和 signal/.daily_status.json
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl


HERE: Path = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "qmt_builtin"))

import ashare20w_qmt as qmt     # noqa: E402  两段式选股参数以 QMT 实盘脚本为准

DEFAULT_LAB: str = r"D:\WorkSpace\alpha_lab\ashare10y_v2"
DEFAULT_SIGNAL: str = "walkforward"

# 校验门槛。全市场排除科创板和北交所后约4600只，最后一个交易日的信号
# 行数应该接近这个量级。明显偏少说明行情数据缺口很大，不能顶上去。
MIN_SYMBOLS_LAST_DAY: int = 3000

# 最新交易日的股票数相对上一期不能跌破这个比例。绝对下限只能挡住塌缩到
# 零头的情况：实际约4600只，3000的下限等于容忍35%的股票凭空消失。
MIN_COVERAGE_RATIO: float = 0.90

# 检查交易日缺口的回看长度（交易日数）。因子最长回看120个交易日，
# 缺口落在这个窗口内就会污染当期信号。
GAP_CHECK_DAYS: int = 120

# 交易日历的查询跨度（自然日）。要够长以支撑上面的缺口检查。
CALENDAR_SPAN_DAYS: int = 300

# 几点以后才把今天当成"已收盘、数据已齐"。tushare 当天的日线、复权因子傍晚才齐，
# download_tushare_all.py 20 点前不拉当天；早于这个时刻跑，目标日取上一个交易日
EARLIEST_HOUR: int = 20
EARLIEST_MINUTE: int = 30

TUSHARE_DIR: Path = Path(r"D:\WorkSpace\alpha_lab\tushare")

# 新信号的交易日数不能比现有的少。少了说明行情被截断或股票池出了问题。
STATUS_FILENAME: str = ".daily_status.json"


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="每日信号生产")

    parser.add_argument("--lab", default=DEFAULT_LAB, help="研究实验室目录")
    parser.add_argument("--signal-name", default=DEFAULT_SIGNAL, help="实盘读取的信号名")
    parser.add_argument(
        "--force", action="store_true",
        help="把今天当成已收盘，目标日取今天而不是上一个交易日"
    )
    parser.add_argument("--skip-download", action="store_true", help="跳过行情更新")
    parser.add_argument("--exclude-boards", default="star,bse", help="排除的板块")
    parser.add_argument(
        "--calendar-json", default="",
        help="交易日历 JSON（YYYYMMDD 列表），代替 tushare 交易日历。由 qmt_builtin/qmt_signal_bridge.py "
             "从 QMT 内置策略经共享内存送来的数据生成"
    )
    parser.add_argument(
        "--with-concepts", action="store_true",
        help="做概念板块快照（snapshot_concepts.py 要连 miniQMT，miniQMT 停用后默认不做）"
    )
    parser.add_argument(
        "--qmt-names-json", default="",
        help="证券简称 JSON（{QMT代码: 简称}），转给 download_st_data.py 做 ST 交叉核对；"
             "不给就用 tushare 股票列表里的当前简称"
    )

    return parser.parse_args()


# 日志文件句柄，main 里打开。屏幕和文件各写一份：前台运行时能实时看到
# 进度，事后复盘有完整记录，两者不依赖 bat 的重定向
LOG_FILE = None

ANSI: re.Pattern = re.compile(r"\x1b\[[0-9;]*m")


def open_log(lab: Path) -> Path:
    """打开当天的日志文件（追加）"""
    global LOG_FILE

    folder: Path = lab / "log"
    folder.mkdir(parents=True, exist_ok=True)

    path: Path = folder / f"daily_signal_{datetime.now():%Y%m%d}.log"
    LOG_FILE = path.open("a", encoding="utf-8")

    return path


def emit(line: str) -> None:
    """一行同时写屏幕和日志文件"""
    print(line, flush=True)

    if LOG_FILE:
        LOG_FILE.write(ANSI.sub("", line) + "\n")
        LOG_FILE.flush()


def log(message: str) -> None:
    """带时间戳的日志"""
    emit(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {message}")


def load_calendar(span_days: int = CALENDAR_SPAN_DAYS, tushare_dir: Path = TUSHARE_DIR,
                  now: datetime | None = None) -> list[str]:
    """
    取最近一段交易日历（截至今天），升序。来自 tushare 交易日历（上交所，is_open=1）

    tushare 的交易日历含到明年年底，本地这份由每次下载刷新。返回空列表表示查不出来：
    300 个自然日里必然有交易日（A 股最长假期约 8 天），空就只能是文件坏了，按失败处理。
    """
    now = now or datetime.now()
    path: Path = tushare_dir / "trade_cal" / "trade_cal.parquet"
    try:
        cal: pl.DataFrame = pl.read_parquet(path)
    except Exception as e:                             # noqa: BLE001
        log(f"读取交易日历失败：{e}")
        return []

    start: str = (now - timedelta(days=span_days)).strftime("%Y%m%d")
    end: str = now.strftime("%Y%m%d")
    days: list[str] = (
        cal.filter((pl.col("exchange") == "SSE") & (pl.col("is_open").cast(pl.Int32) == 1)
                   & (pl.col("cal_date") >= start) & (pl.col("cal_date") <= end))["cal_date"].to_list()
    )
    return sorted({f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in days})


def write_tushare_names(lab: Path, tushare_dir: Path = TUSHARE_DIR) -> Path:
    """tushare 股票列表里在市股票的当前简称 {代码: 简称}，给 ST 交叉核对用"""
    sb: pl.DataFrame = pl.read_parquet(tushare_dir / "stock_basic" / "stock_basic.parquet").filter(
        pl.col("list_status") == "L")
    path: Path = lab / "log" / f"names_{datetime.now():%Y%m%d}.json"
    path.write_text(json.dumps(dict(zip(sb["ts_code"].to_list(), sb["name"].to_list(), strict=True)),
                               ensure_ascii=False), encoding="utf-8")
    return path


def load_calendar_json(path: str) -> list[str]:
    """QMT 内置策略送出的交易日历（YYYYMMDD）转成与 load_calendar 相同的 YYYY-MM-DD 升序列表"""
    days: list = json.loads(Path(path).read_text(encoding="utf-8"))
    return sorted({f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in map(str, days)})


def resolve_target_date(calendar: list[str], now: datetime, force: bool = False) -> str:
    """
    要生产哪一天的信号：最后一个已收盘的交易日

    不能用"今天"。计划任务设了 StartWhenAvailable，机器周三17:00没开、
    周四08:00开机补跑时 today 是周四，而周四还没收盘：按"今天"算会被
    收盘时间闸门挡掉，周三那期永远补不上，周四9:31只能用周二的信号。
    而周三那期恰恰就是周四开盘要用的——所以补跑应该瞄准周三。

    周末同理：周六跑的时候目标是周五，不是"非交易日、跳过"。
    """
    if not calendar:
        return ""

    today: str = now.strftime("%Y-%m-%d")
    closed: bool = force or (now.hour, now.minute) >= (EARLIEST_HOUR, EARLIEST_MINUTE)

    if calendar[-1] == today and closed:
        return today

    earlier: list[str] = [d for d in calendar if d < today]

    return earlier[-1] if earlier else ""


def run_step(name: str, cmd: list[str]) -> float:
    """
    执行一个子步骤

    用子进程而不是 import 调用，是因为这两个脚本都是 argparse 风格的
    命令行入口，而且各自会占用大量内存（全市场因子表接近10GB），
    跑完让进程退出比留在同一个进程里更干净。
    """
    log(f"开始 {name}：{' '.join(cmd[1:])}")

    t0: float = time.time()

    # 子进程的输出逐段转发到屏幕和日志文件，每行带上本步骤已用时间。
    # 按块读而不是按行读：tqdm 的进度条用 \r 原地刷新、不换行，按行读会
    # 一直卡在管道里，几十分钟看不到进度（实测）。
    env: dict = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(
        cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )

    buffer: str = ""
    last: str = ""
    while True:
        chunk: bytes = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
        if not chunk:
            break

        buffer += chunk.decode("utf-8", errors="replace")
        parts: list[str] = re.split(r"[\r\n]", buffer)
        buffer = parts.pop()

        for part in parts:
            text: str = ANSI.sub("", part).strip()
            # tqdm 同一进度会重复刷新好几次，只留变化的
            if not text or text == last:
                continue
            last = text
            emit(f"    [{name} +{time.time() - t0:6.0f}s] {text}")

    if buffer.strip():
        emit(f"    [{name} +{time.time() - t0:6.0f}s] {ANSI.sub('', buffer).strip()}")

    returncode: int = proc.wait()
    elapsed: float = time.time() - t0

    if returncode != 0:
        raise RuntimeError(f"{name}失败，退出码 {returncode}")

    log(f"{name}完成，耗时 {elapsed:.1f}秒")

    return elapsed


def describe_signal(path: Path) -> dict:
    """读出信号文件的关键指标"""
    df: pl.DataFrame = pl.read_parquet(path)

    if df.is_empty():
        return {"rows": 0, "dates": 0, "last_date": "", "symbols_last_day": 0}

    last = df["datetime"].max()

    return {
        "rows": df.height,
        "dates": df["datetime"].n_unique(),
        "last_date": str(last)[:10],
        "symbols_last_day": df.filter(pl.col("datetime") == last).height,
    }


def find_calendar_gaps(path: Path, calendar: list[str], target: str) -> list[str]:
    """
    信号里缺哪些交易日

    交易日数这个总量指标看不见中间的洞：任务停了五周再跑，新信号比旧的
    多了几周、总数反而上升，`new["dates"] < old["dates"]` 永远不会触发，
    而中间那十几个交易日是真的没有。缺口落在因子的120日回看窗口内就会
    让跨缺口的收益率、动量、波动率全部算错。

    只查最近 GAP_CHECK_DAYS 个交易日：更早的缺口对当期信号已经不起作用，
    而且会让每次运行都因为陈年老洞而失败。
    """
    if not calendar:
        return []

    window: list[str] = [d for d in calendar if d <= target][-GAP_CHECK_DAYS:]
    if not window:
        return []

    df: pl.DataFrame = pl.read_parquet(path, columns=["datetime"])
    have: set[str] = {str(d)[:10] for d in df["datetime"].unique()}

    # 信号从 first_oos_year 才开始，窗口早于信号起点的部分不算缺口
    first: str = min(have) if have else target

    return [d for d in window if d >= first and d not in have]


def validate(staging: Path, live: Path, target: str, calendar: list[str]) -> dict:
    """
    校验新信号，不通过就不替换

    这里挡的都是"不报错但结果是错的"情况：行情没更新导致信号日期没前进、
    股票池塌缩、交易日数倒退、中间缺交易日。任何一条不过都保留旧信号——
    策略拿着旧信号会在日志里告警，比拿着一份坏信号交易安全。
    """
    if not staging.exists():
        raise RuntimeError(f"信号文件没生成：{staging}")

    new: dict = describe_signal(staging)

    if not new["rows"]:
        raise RuntimeError("新信号为空")

    if new["last_date"] != target:
        raise RuntimeError(
            f"新信号最新日期是 {new['last_date']}，不是目标日 {target}。"
            f"通常是行情没更新到目标日（tushare 当日数据还没发布，或下载失败）"
        )

    if new["symbols_last_day"] < MIN_SYMBOLS_LAST_DAY:
        raise RuntimeError(
            f"最新交易日只有 {new['symbols_last_day']} 只股票有信号，"
            f"低于下限 {MIN_SYMBOLS_LAST_DAY}，行情数据可能有大面积缺口"
        )

    gaps: list[str] = find_calendar_gaps(staging, calendar, target)
    if gaps:
        raise RuntimeError(
            f"新信号在最近{GAP_CHECK_DAYS}个交易日里缺了{len(gaps)}天："
            f"{'、'.join(gaps[:10])}{'...' if len(gaps) > 10 else ''}。"
            f"跨缺口的收益率、动量、波动率都是错的。用 update_lab_tushare.py --resplice-from "
            f"缺口之前的日子把行情补回来再跑"
        )
    new["gaps"] = 0

    if live.exists():
        old: dict = describe_signal(live)

        if new["dates"] < old["dates"]:
            raise RuntimeError(
                f"新信号只覆盖 {new['dates']} 个交易日，少于现有的 {old['dates']} 个，"
                f"行情可能被截断"
            )

        floor: float = old["symbols_last_day"] * MIN_COVERAGE_RATIO
        if old["symbols_last_day"] and new["symbols_last_day"] < floor:
            raise RuntimeError(
                f"最新交易日有信号的股票 {new['symbols_last_day']} 只，"
                f"不足上一期 {old['symbols_last_day']} 只的 {MIN_COVERAGE_RATIO:.0%}。"
                f"绝对下限挡不住这种情况，但凭空少掉上千只股票一定是数据问题"
            )

        new["prev_last_date"] = old["last_date"]
        new["prev_dates"] = old["dates"]
        new["prev_symbols_last_day"] = old["symbols_last_day"]

    return new


def promote(staging: Path, live: Path) -> None:
    """
    用新信号替换实盘读的那份

    Path.replace 在同一个卷上是原子的：实盘读到的要么是旧的那份完整文件，
    要么是新的那份完整文件，不会读到半截。
    """
    backup: Path = live.with_suffix(".parquet.prev")

    if live.exists():
        live.replace(backup)

    staging.replace(live)


def two_stage_cmd(lab: Path, signal_name: str) -> list[str]:
    """
    两段式信号（QMT 实盘 TWO_STAGE 的选股方式）的命令：在刚替换的信号上排雷、池内按非流动性选

    参数取自 ashare20w_qmt.py（POOL_KEEP、POOL_MIN_AMOUNT、POOL_FACTORS），本地与 QMT 不会各改各的。
    结果 <signal_name>_twostage 用来与 QMT 日志里的前 20 名核对，实盘不读它
    """
    return [
        sys.executable, "two_stage_signal.py",
        "--lab", str(lab),
        "--source", "lab",
        "--signal", signal_name,
        "--keep", repr(qmt.POOL_KEEP),
        "--min-amount", repr(qmt.POOL_MIN_AMOUNT),
        "--factors", *[f"{name}:{sign:+g}" for name, sign in qmt.POOL_FACTORS],
        "--name", f"{signal_name}_twostage",
    ]


def write_status(lab: Path, status: dict) -> None:
    """写状态文件，便于事后一眼看出任务有没有正常跑"""
    path: Path = lab / "signal" / STATUS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=4, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    """主函数"""
    args: argparse.Namespace = parse_args()

    lab: Path = Path(args.lab)
    now: datetime = datetime.now()

    status: dict = {"run_at": f"{now:%Y-%m-%d %H:%M:%S}"}

    log_path: Path = open_log(lab)
    log("=" * 60)
    log(f"每日信号生产开始，实验室 {lab}")
    log(f"日志同时写入 {log_path}")
    log("步骤：行情更新(tushare，约2分钟) -> ST名单刷新(数秒) -> 信号重算(约75分钟) -> 校验 -> 替换 -> 两段式信号(约1分钟)")

    staging_name: str = f"{args.signal_name}_staging"
    staging: Path = lab / "signal" / f"{staging_name}.parquet"
    live: Path = lab / "signal" / f"{args.signal_name}.parquet"

    # 1. 确定目标交易日
    calendar: list[str] = load_calendar_json(args.calendar_json) if args.calendar_json else load_calendar()

    if not calendar:
        status.update(ok=False, error="查不到交易日历（tushare trade_cal 文件缺失或损坏）")
        write_status(lab, status)
        log(
            f"{CALENDAR_SPAN_DAYS}个自然日里查不到任何交易日，判定为失败而不是非交易日"
            f"——A股最长假期约8天，查不出来只能是交易日历文件坏了"
        )
        return 1

    target: str = resolve_target_date(calendar, now, args.force)
    status["target"] = target

    if not target:
        status.update(ok=False, error="定不出目标交易日")
        write_status(lab, status)
        log("定不出目标交易日")
        return 1

    log(f"目标交易日 {target}（最后一个已收盘的交易日）")

    # 2. 已经是最新就不白跑一遍。周末和补跑都会落到这里
    twostage: Path = lab / "signal" / f"{args.signal_name}_twostage.parquet"
    if live.exists() and describe_signal(live)["last_date"] == target:
        if qmt.TWO_STAGE and not (twostage.exists() and describe_signal(twostage)["last_date"] == target):
            log(f"信号已覆盖 {target}，只补两段式信号")
            try:
                status["twostage_sec"] = run_step("两段式信号", two_stage_cmd(lab, args.signal_name))
            except Exception as e:                     # noqa: BLE001
                status.update(ok=False, error=f"两段式信号：{e}")
                write_status(lab, status)
                log(f"失败：{e}")
                return 1
        status.update(ok=True, skipped=f"信号已覆盖 {target}")
        write_status(lab, status)
        log(f"信号已覆盖 {target}，无需重算")
        return 0

    try:
        # 3. 行情：tushare 续接（重写最后 5 个交易日，续到目标日）
        if not args.skip_download:
            status["download_sec"] = run_step("行情更新", [
                sys.executable, "update_lab_tushare.py",
                "--lab", str(lab),
                "--end", target,
            ])

        # 4. 刷新 ST 区间。硬性条件：失败即整个任务失败
        names_json: str = args.qmt_names_json or str(write_tushare_names(lab))
        status["st_sec"] = run_step("ST名单刷新", [
            sys.executable, "download_st_data.py",
            "--lab", str(lab),
            "--names-json", names_json,
        ])

        # 概念板块成分快照，给情绪龙头研究攒时点数据（QMT 只有当天名单）。
        # 不是信号生产的必要条件，失败只记一笔，不影响后面
        if not args.with_concepts:
            log("跳过概念快照（要连 miniQMT；需要时加 --with-concepts）")
        else:
            try:
                status["concept_sec"] = run_step("概念快照", [
                    sys.executable, "snapshot_concepts.py",
                    "--lab", str(lab),
                    "--date", target.replace("-", ""),
                ])
            except RuntimeError as e:
                status["concept_error"] = str(e)
                log(f"概念快照失败，不影响信号生产：{e}")

        # 5. 重算信号到暂存名。失败就改单进程再试一次：多进程要把整份数据复制给
        # 每个子进程，机器上开的程序一多就 MemoryError（2026-10-19 实测，已提交
        # 内存 38/45 GB 时双进程在 pickle 阶段失败），单进程只占一份
        walkforward_cmd: list[str] = [
            sys.executable, "run_walkforward.py",
            "--lab", str(lab),
            "--end", target,
            "--exclude-boards", args.exclude_boards,
            "--signal-name", staging_name,
        ]
        try:
            status["signal_sec"] = run_step("信号重算", walkforward_cmd)
        except RuntimeError as e:
            log(f"信号重算失败（{e}），改用单进程重试一次")
            status["signal_retry"] = str(e)
            status["signal_sec"] = run_step("信号重算(单进程)", [*walkforward_cmd, "--workers", "1"])

        # 6. 校验
        metrics: dict = validate(staging, live, target, calendar)
        status.update(metrics)
        log(
            f"校验通过：{metrics['rows']:,}行，{metrics['dates']}个交易日，"
            f"最新 {metrics['last_date']}，当日 {metrics['symbols_last_day']}只"
        )

        # 7. 原子替换
        promote(staging, live)
        log(f"已替换 {live.name}，上一份备份为 {live.name}.prev")

        # 8. 两段式信号（QMT 实盘用 TWO_STAGE 时）：供与 QMT 日志核对
        if qmt.TWO_STAGE:
            status["twostage_sec"] = run_step("两段式信号", two_stage_cmd(lab, args.signal_name))
            log(f"两段式信号已写入 {twostage.name}")
        status.update(ok=True)

    except Exception as e:                             # noqa: BLE001
        status.update(ok=False, error=str(e))
        write_status(lab, status)
        log(f"失败：{e}")
        log(f"实盘信号保持不动：{live}")
        return 1

    write_status(lab, status)
    log("每日信号生产完成")

    return 0


if __name__ == "__main__":
    sys.exit(main())
