"""
行情数据下载的公共工具

各数据源的量纲差异很大（成交量有的是股、有的是手，成交额有的是元、有的是千元），
量纲搞错会让Amihud非流动性、成交额、vwap相关的因子全部失效，而且不会报错。

关键：单位标定必须用**不复权**数据。
后复权会把价格按复权因子放大（例如600000在2024-01-02的真实价6.60元、后复权价97.55元，
因子达14.8倍），而成交额始终是真实金额，用后复权价去校验必然误判。实测：

    数据源      不复权 ratio   后复权 ratio   真实单位
    baostock       1.00          0.08        股 / 元
    miniQMT      100.29          6.79        手 / 元
"""

import math
from datetime import date, datetime, timedelta
from enum import Enum

from vnpy.trader.constant import Exchange
from vnpy.trader.object import BarData

from vnpy.alpha import AlphaLab, logger


# 交易所后缀映射
EXCHANGE_MAP: dict[str, Exchange] = {
    "SH": Exchange.SSE,
    "SS": Exchange.SSE,
    "SSE": Exchange.SSE,
    "SZ": Exchange.SZSE,
    "SZSE": Exchange.SZSE,
    "BJ": Exchange.BSE,
    "BSE": Exchange.BSE,
}

# 候选单位组合：(成交量换算成股的倍数, 成交额换算成元的倍数) -> 说明
UNIT_CANDIDATES: dict[tuple[int, int], str] = {
    (1, 1): "成交量=股，成交额=元",
    (100, 1): "成交量=手，成交额=元",
    (1, 1000): "成交量=股，成交额=千元",
    (100, 1000): "成交量=手，成交额=千元",
}


class Board(Enum):
    """A股板块"""

    SSE_MAIN = "沪市主板"
    SZSE_MAIN = "深市主板"
    CHINEXT = "创业板"
    STAR = "科创板"
    BSE = "北交所"


# 各板块的涨跌幅限制。这里用略小于真实值的阈值判断是否涨跌停，
# 留出取整和浮点误差的余量。ST股票为5%，仅凭行情数据无法识别。
# 创业板注册制改革：自这一天起涨跌幅从10%调为20%
CHINEXT_20PCT_FROM: date = date(2020, 8, 24)
# 主板风险警示（ST、*ST）股票：自这一天起涨跌幅从5%调为10%，与普通主板股相同。
# 由 tushare 涨跌停价反推得到：2026-07-03 主板 ST 全部为5%，07-06 起全部为10%
MAIN_ST_10PCT_FROM: date = date(2026, 7, 6)


BOARD_LIMIT_PCT: dict[Board, float] = {
    Board.SSE_MAIN: 0.098,
    Board.SZSE_MAIN: 0.098,
    Board.CHINEXT: 0.195,
    Board.STAR: 0.195,
    Board.BSE: 0.295,
}

# 各板块的开户资金门槛。10万本金开不了科创板和北交所权限，
# 回测里买了也是幻觉，因此小资金应当把这两个板块排除出股票池。
BOARD_CAPITAL_THRESHOLD: dict[Board, int] = {
    Board.SSE_MAIN: 0,
    Board.SZSE_MAIN: 0,
    Board.CHINEXT: 100_000,
    Board.STAR: 500_000,
    Board.BSE: 500_000,
}

# 命令行使用的板块简称
BOARD_ALIASES: dict[str, Board] = {
    "sse": Board.SSE_MAIN,
    "szse": Board.SZSE_MAIN,
    "chinext": Board.CHINEXT,
    "star": Board.STAR,
    "bse": Board.BSE,
}


def get_board(vt_symbol: str) -> Board:
    """
    判断股票所属板块

    用交易所后缀而不是代码前缀来识别北交所：北交所的新代码以920开头，
    只按43/83/87/92做前缀匹配会漏掉一部分。
    """
    symbol, exchange_str = vt_symbol.split(".")

    if exchange_str == Exchange.BSE.value:
        return Board.BSE

    if exchange_str == Exchange.SSE.value:
        return Board.STAR if symbol.startswith(("688", "689")) else Board.SSE_MAIN

    # 创业板按"30"前缀识别，不能只列 300/301：302 号段（如 302132 中航成飞）
    # 也是创业板。只列两段时它被当成深市主板，涨跌停按10%算（实际20%），
    # 实盘会把涨10%当成涨停而不去买、把跌10%当成跌停而不去卖。
    # 与交易所给出的当日涨跌停价逐只核对过：4423 只里只剩新股和 S 股不同。
    return Board.CHINEXT if symbol.startswith("30") else Board.SZSE_MAIN


def filter_boards(vt_symbols: list[str], exclude: set[Board]) -> list[str]:
    """剔除指定板块的股票"""
    if not exclude:
        return vt_symbols

    return [s for s in vt_symbols if get_board(s) not in exclude]


def parse_boards(text: str) -> set[Board]:
    """把命令行的板块简称解析成板块集合"""
    if not text:
        return set()

    boards: set[Board] = set()

    for name in text.split(","):
        name = name.strip().lower()
        if not name:
            continue

        board: Board | None = BOARD_ALIASES.get(name)
        if board is None:
            raise ValueError(f"无法识别的板块：{name}，可选：{', '.join(BOARD_ALIASES)}")

        boards.add(board)

    return boards


def to_vt_symbol(code: str) -> str:
    """
    把各数据源的代码统一转换成vnpy的vt_symbol

    支持的输入格式：
        600000.SH   （tushare / 迅投）
        sh.600000   （baostock）
        600000.SSE  （已经是vt_symbol）
    """
    code = code.strip()

    if "." not in code:
        raise ValueError(f"无法识别的代码格式：{code}")

    left, right = code.split(".", 1)

    # baostock格式：交易所在前
    if left.upper() in EXCHANGE_MAP and not left.isdigit():
        symbol, market = right, left
    else:
        symbol, market = left, right

    exchange: Exchange | None = EXCHANGE_MAP.get(market.upper())
    if exchange is None:
        raise ValueError(f"无法识别的交易所：{code}")

    return f"{symbol}.{exchange.value}"


def to_market_suffix(vt_symbol: str) -> str:
    """把vt_symbol转换成tushare / 迅投使用的市场后缀"""
    exchange_str: str = vt_symbol.split(".")[1]
    return {"SSE": "SH", "SZSE": "SZ", "BSE": "BJ"}[exchange_str]


def calibrate_units(
    raw_closes: list[float],
    raw_volumes: list[float],
    raw_amounts: list[float],
    expected: tuple[int, int] | None = None
) -> tuple[int, int]:
    """
    用不复权数据标定成交量与成交额的单位

    原理：成交额 / 成交量 应当等于当日均价，与收盘价同一量级。
    因此 ratio = (amount / volume) / close 就等于 成交量倍数 / 成交额倍数，
    在候选组合中取最接近的那一个。

    Parameters
    ----------
    raw_closes / raw_volumes / raw_amounts
        **不复权**的收盘价、成交量、成交额序列
    expected
        数据源文档声明的单位组合，用于交叉核对，不一致时告警

    Returns
    -------
    tuple[int, int]
        (成交量换算成股的倍数, 成交额换算成元的倍数)
    """
    ratios: list[float] = [
        (a / v) / c
        for c, v, a in zip(raw_closes, raw_volumes, raw_amounts, strict=True)
        if c > 0 and v > 0 and a > 0
    ]

    if not ratios:
        logger.warning("没有可用于单位标定的样本，退回使用数据源声明的单位")
        return expected or (1, 1)

    ratios.sort()
    ratio: float = ratios[len(ratios) // 2]

    if ratio <= 0:
        logger.warning("标定样本的比值非正，退回使用数据源声明的单位")
        return expected or (1, 1)

    # 在候选组合中取比值最接近的一个。
    # 必须用对数距离：候选值之间是成倍数关系（0.001 / 0.1 / 1 / 100），
    # 相对偏差 |ratio / cand - 1| 不对称（候选值偏大时上界只有1，偏小时无上界），
    # 会系统性地偏向大候选，把错误输入蒙对成正确答案，掩盖问题。
    best: tuple[int, int] = min(
        UNIT_CANDIDATES,
        key=lambda vt: abs(math.log(ratio) - math.log(vt[0] / vt[1]))
    )

    deviation: float = abs(ratio / (best[0] / best[1]) - 1)

    logger.info(f"单位标定：实测比值={ratio:.4f}，判定为 {UNIT_CANDIDATES[best]}（偏差{deviation:.1%}）")

    if deviation > 0.2:
        logger.warning(
            f"实测比值{ratio:.4f}与任何候选单位组合都相差较大，"
            f"请确认传入的是不复权数据，以及成交量/成交额字段是否取错"
        )

    if expected and best != expected:
        logger.warning(
            f"标定结果 {UNIT_CANDIDATES[best]} 与数据源文档声明的 "
            f"{UNIT_CANDIDATES[expected]} 不一致，请人工确认。本次按标定结果处理"
        )

    return best


def check_adjusted_bars(bars: list[BarData], sample: int = 200) -> str | None:
    """
    对已完成单位换算的K线做最后一道合理性检查

    注意这里**不能**用 turnover / volume 与 high / low 比较：
    后复权价格与真实成交额不同量纲，必然不匹配。
    这里只检查能在复权数据上成立的关系。
    """
    problems: list[str] = []

    for bar in bars[:sample]:
        if bar.high_price < bar.low_price:
            problems.append("最高价低于最低价")
            break

        if not (bar.low_price <= bar.close_price <= bar.high_price):
            problems.append("收盘价超出当日最高最低价区间")
            break

        if bar.volume < 0 or bar.turnover < 0:
            problems.append("成交量或成交额为负")
            break

    if problems:
        return f"{bars[0].vt_symbol}的K线数据异常：{problems[0]}"

    return None


def save_contract_settings(
    lab: AlphaLab,
    vt_symbols: list[str],
    long_rate: float = 5 / 10000,
    short_rate: float = 15 / 10000,
    pricetick: float = 0.01
) -> None:
    """
    写入回测所需的合约参数

    long_rate  买入费率，默认万分之五佣金
    short_rate 卖出费率，默认万分之五佣金 + 千分之一印花税
    """
    for vt_symbol in vt_symbols:
        lab.add_contract_setting(
            vt_symbol,
            long_rate=long_rate,
            short_rate=short_rate,
            size=1,
            pricetick=pricetick,
        )

    logger.info(f"已写入{len(vt_symbols)}个合约的交易参数")


def is_stock_symbol(vt_symbol: str) -> bool:
    """是不是个股（排除指数）：沪市 6 开头，深市 00/30 开头，北交所全部"""
    symbol, exchange_str = vt_symbol.split(".")
    if exchange_str == Exchange.SSE.value:
        return symbol.startswith("6")
    if exchange_str == Exchange.SZSE.value:
        return symbol.startswith(("00", "30"))
    return exchange_str == Exchange.BSE.value


def lab_stock_symbols(lab: AlphaLab) -> list[str]:
    """实验室里有日线文件的全部个股，含已退市的"""
    return sorted(s for s in (p.stem for p in lab.daily_path.glob("*.parquet")) if is_stock_symbol(s))


def build_universe_components(
    lab: AlphaLab,
    vt_symbols: list[str],
    index_symbol: str
) -> dict[str, list[str]]:
    """
    为全市场股票池构造"成分股"记录

    全市场没有指数成分的概念，但回测仍需要知道每只股票在哪段时间可交易。
    这里直接用每只股票实际的K线起止日期来界定：上市前和退市后都不在股票池中，
    这样既不会凭空捏造成分，也能正确处理次新股和退市股。
    """
    import polars as pl

    ranges: dict[str, tuple[str, str]] = {}

    for vt_symbol in vt_symbols:
        file_path = lab.daily_path.joinpath(f"{vt_symbol}.parquet")
        if not file_path.exists():
            continue

        df: pl.DataFrame = pl.read_parquet(file_path, columns=["datetime"])
        if df.is_empty():
            continue

        ranges[vt_symbol] = (
            str(df["datetime"].min())[:10],
            str(df["datetime"].max())[:10],
        )

    if not ranges:
        return {}

    # 按月生成成分记录
    all_starts: list[str] = sorted(v[0] for v in ranges.values())
    all_ends: list[str] = sorted(v[1] for v in ranges.values())

    start_year, start_month = int(all_starts[0][:4]), int(all_starts[0][5:7])
    end_year, end_month = int(all_ends[-1][:4]), int(all_ends[-1][5:7])

    components: dict[str, list[str]] = {}

    # 当月有K线就算当月成员。原先要求上市日 ≤ 当月1日，月中上市的新股要到
    # 下个月才进池：实盘当晚算信号时没有它，事后重算的历史信号里却有，
    # 截断测试（只给数据到某日 vs 给更多数据）在新股上市的月份对不上
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        date_key: str = f"{year}-{month:02d}-01"
        next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
        next_key: str = f"{next_year}-{next_month:02d}-01"

        members: list[str] = [
            vt_symbol
            for vt_symbol, (first, last) in ranges.items()
            if first < next_key and last >= date_key
        ]

        if members:
            components[date_key] = members

        year, month = next_year, next_month

    logger.info(f"全市场股票池：{len(components)}个月份，合计{len(ranges)}只股票")

    return components


def report_result(lab: AlphaLab, vt_symbols: list[str], failed: list[str]) -> None:
    """输出下载结果汇总"""
    logger.info("-" * 40)
    logger.info(f"数据目录：{lab.lab_path}")
    logger.info(f"成功：{len(vt_symbols) - len(failed)}只，失败：{len(failed)}只")

    if failed:
        logger.warning(f"失败列表（前20个）：{failed[:20]}")


def qmt_deadline(deadline: str, force: bool = False, now: datetime | None = None) -> datetime:
    """
    QMT 批量下载的截止时刻：下一个 deadline（HH:MM）

    下载与实盘共用一个 miniQMT 客户端，交易时段跑批量下载会拖慢行情和下单。
    工作日 deadline ~ 15:30 之间启动的直接拒绝——否则"下一个 08:30"是明天，
    会一路跑穿整个交易日。force=True 时放行（节假日补数据用）。
    """
    now = now or datetime.now()
    hh, mm = (int(x) for x in deadline.split(":"))
    stop: datetime = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    close: datetime = now.replace(hour=15, minute=30, second=0, microsecond=0)

    if not force and now.weekday() < 5 and stop <= now < close:
        raise SystemExit(f"现在是交易时段（{deadline}~15:30），不启动 QMT 批量下载，以免影响实盘。"
                         f"收盘后再运行，或加 --force")
    if stop <= now:
        stop += timedelta(days=1)
    return stop
