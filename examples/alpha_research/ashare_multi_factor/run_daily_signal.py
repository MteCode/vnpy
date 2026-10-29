"""
每日信号生产

收盘后跑一遍：更新行情 -> 重算因子与信号 -> 校验 -> 原子替换实盘读的信号文件。
由 run_daily_signal.bat 挂在 Windows 计划任务上，每天执行。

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

为什么增量下载行情是安全的
--------------------------
AlphaLab.save_bar_data 是合并写入（读旧的 concat 新的再按 datetime 去重），
历史不会被截断。而后复权的基准是绝对的（以上市日为准，不随请求区间变化）
——实测 600519/601398/000001/002572/603359 在长短窗口的重叠日上相对偏差
为 0，所以新追加的K线和历史在同一个价格基准上，拼接处不会产生假跳空。

一条必须知道的写入语义：旧值恒胜
--------------------------------
save_bar_data 去重用的是 unique(subset=["datetime"])，polars 的默认
keep="any" 实测等同 keep="first"，而 concat 把旧数据放在前面。
也就是说**已经存在的K线永远不会被重新下载的数据覆盖**。两个后果：

1. 盘中跑这个脚本会把当天的半截K线永久写进实验室，之后再怎么重新下载
   都救不回来，只能手工删掉那只股票的 parquet 重下。所以目标日只取
   已收盘的交易日，除非显式 --force。
2. 回看窗口只能补齐缺失的交易日（任务漏跑、机器没开），交易所事后修正
   已有数据的情况落不进来。真要修正就得删文件重下。

缺失的交易日则必须真的补上，所以下载区间不是固定的N个自然日，而是锚在
现有信号的最新日期上自动张开（见 resolve_download_start），并且校验会
查最近120个交易日有没有洞（见 find_calendar_gaps）——总量型的指标看不见
中间的缺口：任务停了五周再跑，交易日总数反而上升。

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

DEFAULT_LAB: str = r"D:\WorkSpace\alpha_lab\ashare10y_v2"
DEFAULT_SIGNAL: str = "walkforward"

# 校验门槛。全市场排除科创板和北交所后约4600只，最后一个交易日的信号
# 行数应该接近这个量级。明显偏少说明行情数据缺口很大，不能顶上去。
MIN_SYMBOLS_LAST_DAY: int = 3000

# 下载窗口在锚点之外多留的自然日数，覆盖边界日
BOUNDARY_BUFFER_DAYS: int = 5

# 最新交易日的股票数相对上一期不能跌破这个比例。绝对下限只能挡住塌缩到
# 零头的情况：实际约4600只，3000的下限等于容忍35%的股票凭空消失。
MIN_COVERAGE_RATIO: float = 0.90

# 检查交易日缺口的回看长度（交易日数）。因子最长回看120个交易日，
# 缺口落在这个窗口内就会污染当期信号。
GAP_CHECK_DAYS: int = 120

# 交易日历的查询跨度（自然日）。要够长以支撑上面的缺口检查。
CALENDAR_SPAN_DAYS: int = 300

# 收盘后多久才允许更新行情。A股15:00收盘，但QMT的日K要等客户端把当日
# 数据落地，所以留一段余量。计划任务定在17:00，这个闸门只用来挡住
# 人手在盘中误跑——一旦写入半截K线就是永久的（见模块文档）。
EARLIEST_HOUR: int = 15
EARLIEST_MINUTE: int = 30

# 新信号的交易日数不能比现有的少。少了说明行情被截断或股票池出了问题。
STATUS_FILENAME: str = ".daily_status.json"


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="每日信号生产")

    parser.add_argument("--lab", default=DEFAULT_LAB, help="研究实验室目录")
    parser.add_argument("--signal-name", default=DEFAULT_SIGNAL, help="实盘读取的信号名")
    parser.add_argument(
        "--lookback-days", type=int, default=30,
        help="行情增量下载回看的自然日数。要能覆盖任务漏跑的天数（节假日、"
             "机器没开），30天留足余量，代价很小"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="把今天当成已收盘，目标日取今天而不是上一个交易日"
    )
    parser.add_argument("--skip-download", action="store_true", help="跳过行情更新")
    parser.add_argument("--exclude-boards", default="star,bse", help="排除的板块")
    parser.add_argument(
        "--calendar-json", default="",
        help="交易日历 JSON（YYYYMMDD 列表），代替 miniQMT 查询。由 qmt_builtin/qmt_signal_bridge.py "
             "从 QMT 内置策略经共享内存送来的数据生成"
    )
    parser.add_argument(
        "--skip-concepts", action="store_true",
        help="跳过概念板块快照（它要连 miniQMT；miniQMT 停用后由共享内存桥接调用时跳过）"
    )
    parser.add_argument(
        "--qmt-names-json", default="",
        help="证券简称 JSON（{QMT代码: 简称}），转给 download_st_data.py 做 ST 交叉核对"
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


def load_calendar(span_days: int = CALENDAR_SPAN_DAYS) -> list[str]:
    """
    取最近一段交易日历，升序

    返回空列表表示查不出来。注意不能用"查询结果为空"来判断非交易日：
    客户端没启动时 get_trading_dates 也可能返回空，那样 miniQMT 没开的
    那天就会被静默记成"正常空转"。所以这里查的是一段足够长的区间——
    A股最长假期约8天，300个自然日里必然有交易日，空就只能是查询坏了。
    """
    try:
        from xtquant import xtdata                     # type: ignore

        # 关掉启动横幅，否则每次运行都往日志里灌7行连接信息
        xtdata.enable_hello = False

        end: datetime = datetime.now()
        start: datetime = end - timedelta(days=span_days)

        raw = xtdata.get_trading_dates(
            "SH", start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
        )
        if not raw:
            return []

        return sorted({
            datetime.fromtimestamp(int(t) / 1000).strftime("%Y-%m-%d") for t in raw
        })
    except Exception as e:                             # noqa: BLE001
        log(f"查询交易日历失败：{e}")
        return []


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
            f"通常是行情没更新到目标日（miniQMT 当日数据还没落地，或下载失败）"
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
            f"跨缺口的收益率、动量、波动率都是错的。加大 --lookback-days "
            f"把缺的行情补回来再跑"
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


def write_status(lab: Path, status: dict) -> None:
    """写状态文件，便于事后一眼看出任务有没有正常跑"""
    path: Path = lab / "signal" / STATUS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=4, ensure_ascii=False), encoding="utf-8")


def resolve_download_start(live: Path, lookback_days: int, now: datetime) -> str:
    """
    行情增量下载的起始日

    不能固定取"今天往前N个自然日"。任务停了超过N天（机器关着、长假、
    一直用 --skip-download）再跑的话，更早那些漏掉的交易日就永远不在
    请求范围内，实验室里留下一个洞，而总量型的校验看不见它。

    改成锚在现有信号的最新日期上：信号是从行情算出来的，信号停在哪天
    就说明行情大致停在哪天，窗口会自动张开到需要的宽度。再往前留几天
    余量，并且不窄于 lookback_days。
    """
    floor: datetime = now - timedelta(days=lookback_days)

    if live.exists():
        anchor: str = describe_signal(live)["last_date"]

        if anchor:
            start: datetime = (
                datetime.strptime(anchor, "%Y-%m-%d") - timedelta(days=BOUNDARY_BUFFER_DAYS)
            )
            return min(start, floor).strftime("%Y-%m-%d")

    return floor.strftime("%Y-%m-%d")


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
    log("步骤：行情更新(约11分钟) -> ST名单刷新(数秒) -> 信号重算(约75分钟) -> 校验 -> 替换")

    staging_name: str = f"{args.signal_name}_staging"
    staging: Path = lab / "signal" / f"{staging_name}.parquet"
    live: Path = lab / "signal" / f"{args.signal_name}.parquet"

    # 1. 确定目标交易日
    calendar: list[str] = load_calendar_json(args.calendar_json) if args.calendar_json else load_calendar()

    if not calendar:
        status.update(ok=False, error="查不到交易日历，miniQMT 可能没启动")
        write_status(lab, status)
        log(
            f"{CALENDAR_SPAN_DAYS}个自然日里查不到任何交易日，判定为失败而不是非交易日"
            f"——A股最长假期约8天，查不出来只能是 miniQMT 没启动"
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
    if live.exists() and describe_signal(live)["last_date"] == target:
        status.update(ok=True, skipped=f"信号已覆盖 {target}")
        write_status(lab, status)
        log(f"信号已覆盖 {target}，无需重算")
        return 0

    try:
        # 3. 行情增量更新
        if not args.skip_download:
            start: str = resolve_download_start(live, args.lookback_days, now)
            log(f"行情下载区间 {start} ~ {target}")

            status["download_from"] = start
            status["download_sec"] = run_step("行情更新", [
                sys.executable, "download_data_qmt.py",
                "--lab", str(lab),
                "--universe", "all",
                "--start", start,
                "--end", target,
            ])

        # 4. 刷新 ST 区间。硬性条件：失败即整个任务失败
        status["st_sec"] = run_step("ST名单刷新", [
            sys.executable, "download_st_data.py",
            "--lab", str(lab),
            *(["--names-json", args.qmt_names_json] if args.qmt_names_json else []),
        ])

        # 概念板块成分快照，给情绪龙头研究攒时点数据（QMT 只有当天名单）。
        # 不是信号生产的必要条件，失败只记一笔，不影响后面
        if args.skip_concepts:
            log("跳过概念快照（--skip-concepts）")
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
        status.update(ok=True)
        log(f"已替换 {live.name}，上一份备份为 {live.name}.prev")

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
