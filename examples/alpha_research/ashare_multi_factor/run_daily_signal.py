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
   都救不回来，只能手工删掉那只股票的 parquet 重下。所以下面有个时间
   闸门，收盘前拒绝执行，除非显式 --force。
2. 回看窗口只能补齐缺失的交易日（任务漏跑、机器没开），交易所事后修正
   已有数据的情况落不进来。真要修正就得删文件重下。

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

--force 会绕过收盘时间检查。盘中用它更新行情会把半截K线永久写进实验室，
只在确认当天行情已经收完（或配合 --skip-download）时才用。

退出码：
    0  成功，或今天不是交易日（正常空转）
    1  失败，详情看日志和 signal/.daily_status.json
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl


HERE: Path = Path(__file__).resolve().parent

DEFAULT_LAB: str = r"D:\WorkSpace\alpha_lab\ashare10y"
DEFAULT_SIGNAL: str = "walkforward"

# 校验门槛。全市场排除科创板和北交所后约4600只，最后一个交易日的信号
# 行数应该接近这个量级。明显偏少说明行情数据缺口很大，不能顶上去。
MIN_SYMBOLS_LAST_DAY: int = 3000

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
    parser.add_argument("--force", action="store_true", help="非交易日也执行")
    parser.add_argument("--skip-download", action="store_true", help="跳过行情更新")
    parser.add_argument("--exclude-boards", default="star,bse", help="排除的板块")

    return parser.parse_args()


def log(message: str) -> None:
    """带时间戳的日志，计划任务的输出会被重定向到文件"""
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {message}", flush=True)


def is_trading_day(date: str) -> bool | None:
    """
    今天是不是交易日

    Returns
    -------
    bool | None
        None 表示查不出来（miniQMT 没启动），调用方应当作失败而不是非交易日，
        否则客户端没开的那天会被静默记成"正常空转"。
    """
    try:
        from xtquant import xtdata                     # type: ignore

        # 关掉启动横幅，否则每次运行都往日志里灌7行连接信息
        xtdata.enable_hello = False

        compact: str = date.replace("-", "")
        dates = xtdata.get_trading_dates("SH", compact, compact)

        return bool(dates)
    except Exception as e:                             # noqa: BLE001
        log(f"查询交易日历失败：{e}")
        return None


def run_step(name: str, cmd: list[str]) -> float:
    """
    执行一个子步骤

    用子进程而不是 import 调用，是因为这两个脚本都是 argparse 风格的
    命令行入口，而且各自会占用大量内存（全市场因子表接近10GB），
    跑完让进程退出比留在同一个进程里更干净。
    """
    log(f"开始 {name}：{' '.join(cmd[1:])}")

    t0: float = time.time()

    result = subprocess.run(
        cmd, cwd=HERE, text=True, encoding="utf-8", errors="replace"
    )

    elapsed: float = time.time() - t0

    if result.returncode != 0:
        raise RuntimeError(f"{name}失败，退出码 {result.returncode}")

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


def validate(staging: Path, live: Path, today: str) -> dict:
    """
    校验新信号，不通过就不替换

    这里挡的都是"不报错但结果是错的"情况：行情没更新导致信号日期没前进、
    股票池塌缩、交易日数倒退。任何一条不过都保留旧信号——策略拿着旧信号
    会在日志里告警，比拿着一份坏信号交易安全。
    """
    if not staging.exists():
        raise RuntimeError(f"信号文件没生成：{staging}")

    new: dict = describe_signal(staging)

    if not new["rows"]:
        raise RuntimeError("新信号为空")

    if new["last_date"] != today:
        raise RuntimeError(
            f"新信号最新日期是 {new['last_date']}，不是今天 {today}。"
            f"通常是行情没更新到今天（miniQMT 当日数据还没落地，或下载失败）"
        )

    if new["symbols_last_day"] < MIN_SYMBOLS_LAST_DAY:
        raise RuntimeError(
            f"最新交易日只有 {new['symbols_last_day']} 只股票有信号，"
            f"低于下限 {MIN_SYMBOLS_LAST_DAY}，行情数据可能有大面积缺口"
        )

    if live.exists():
        old: dict = describe_signal(live)

        if new["dates"] < old["dates"]:
            raise RuntimeError(
                f"新信号只覆盖 {new['dates']} 个交易日，少于现有的 {old['dates']} 个，"
                f"行情可能被截断"
            )

        new["prev_last_date"] = old["last_date"]
        new["prev_dates"] = old["dates"]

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


def main() -> int:
    """主函数"""
    args: argparse.Namespace = parse_args()

    lab: Path = Path(args.lab)
    today: str = datetime.now().strftime("%Y-%m-%d")

    status: dict = {"run_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "date": today}

    log(f"每日信号生产开始，日期 {today}，实验室 {lab}")

    # 1. 交易日检查
    if not args.force:
        trading: bool | None = is_trading_day(today)

        if trading is None:
            status.update(ok=False, error="查不到交易日历，miniQMT 可能没启动")
            write_status(lab, status)
            log("查不到交易日历，判定为失败而不是非交易日——客户端没开那天不能静默跳过")
            return 1

        if not trading:
            status.update(ok=True, skipped="非交易日")
            write_status(lab, status)
            log("今天不是交易日，正常退出")
            return 0

        # 收盘时间闸门。只挡行情更新：只重算信号不碰行情是任何时候都安全的
        now: datetime = datetime.now()
        if not args.skip_download and (now.hour, now.minute) < (EARLIEST_HOUR, EARLIEST_MINUTE):
            status.update(ok=False, error=f"未到 {EARLIEST_HOUR}:{EARLIEST_MINUTE:02d}，拒绝更新行情")
            write_status(lab, status)
            log(
                f"现在 {now:%H:%M}，早于 {EARLIEST_HOUR}:{EARLIEST_MINUTE:02d}。"
                f"盘中更新行情会把半截K线永久写进实验室（旧值恒胜，重下也改不回来）。"
                f"确实要跑就加 --force，只重算信号则加 --skip-download"
            )
            return 1

    staging_name: str = f"{args.signal_name}_staging"
    staging: Path = lab / "signal" / f"{staging_name}.parquet"
    live: Path = lab / "signal" / f"{args.signal_name}.parquet"

    try:
        # 2. 行情增量更新
        if not args.skip_download:
            start: str = (datetime.now() - timedelta(days=args.lookback_days)).strftime("%Y-%m-%d")

            status["download_sec"] = run_step("行情更新", [
                sys.executable, "download_data_qmt.py",
                "--lab", str(lab),
                "--universe", "all",
                "--start", start,
                "--end", today,
            ])

        # 3. 重算信号到暂存名
        status["signal_sec"] = run_step("信号重算", [
            sys.executable, "run_walkforward.py",
            "--lab", str(lab),
            "--end", today,
            "--exclude-boards", args.exclude_boards,
            "--signal-name", staging_name,
        ])

        # 4. 校验
        metrics: dict = validate(staging, live, today)
        status.update(metrics)
        log(
            f"校验通过：{metrics['rows']:,}行，{metrics['dates']}个交易日，"
            f"最新 {metrics['last_date']}，当日 {metrics['symbols_last_day']}只"
        )

        # 5. 原子替换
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
