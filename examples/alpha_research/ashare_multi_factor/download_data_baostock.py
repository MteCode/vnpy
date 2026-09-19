"""
用baostock下载A股真实行情数据

baostock是免费且无需注册的数据源，作为没有QMT或tushare账号时的备选方案，
也可以用来交叉验证其他数据源的数据质量。

下载内容：
1. 指数成分股的历史变动（按月采样，用于规避幸存者偏差）
2. 成分股的后复权日线（剔除停牌日）
3. 基准指数日线
4. 回测所需的合约参数

用法：
    python download_data_baostock.py --lab ./lab/csi300 --start 2018-01-01 --end 2026-09-18
"""

import argparse
from datetime import datetime

import baostock as bs           # type: ignore

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData

from vnpy.alpha import AlphaLab, logger

from download_common import (
    to_vt_symbol,
    calibrate_units,
    check_adjusted_bars,
    save_contract_settings,
    report_result,
)


# baostock文档声明：成交量单位是股、成交额单位是元
BAOSTOCK_EXPECTED_UNITS: tuple[int, int] = (1, 1)


# baostock的指数成分股查询接口
INDEX_QUERY: dict[str, str] = {
    "000300.SSE": "query_hs300_stocks",
    "000905.SSE": "query_zz500_stocks",
    "000016.SSE": "query_sz50_stocks",
}

# baostock的指数代码
INDEX_CODE: dict[str, str] = {
    "000300.SSE": "sh.000300",
    "000905.SSE": "sh.000905",
    "000016.SSE": "sh.000016",
}

BAR_FIELDS: str = "date,open,high,low,close,volume,amount,tradestatus"


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="用baostock下载A股行情数据")
    parser.add_argument("--lab", default="./lab/csi300", help="研究实验室目录")
    parser.add_argument("--index", default="000300.SSE", choices=list(INDEX_QUERY), help="股票池指数")
    parser.add_argument("--start", default="2018-01-01", help="起始日期")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"), help="结束日期")
    return parser.parse_args()


def query_month_starts(start: str, end: str) -> list[str]:
    """生成按月采样的日期列表"""
    start_dt: datetime = datetime.strptime(start, "%Y-%m-%d")
    end_dt: datetime = datetime.strptime(end, "%Y-%m-%d")

    dates: list[str] = []

    year, month = start_dt.year, start_dt.month
    while datetime(year, month, 1) <= end_dt:
        dates.append(f"{year}-{month:02d}-01")

        month += 1
        if month > 12:
            year, month = year + 1, 1

    return dates


def download_components(index_symbol: str, start: str, end: str) -> dict[str, list[str]]:
    """
    下载指数成分股的历史变动

    按月采样而非逐日采样：成分股调整一年只有两次，按月采样足以还原调整时点，
    而查询次数能减少20倍以上。
    """
    query = getattr(bs, INDEX_QUERY[index_symbol])

    index_components: dict[str, list[str]] = {}

    for date in query_month_starts(start, end):
        rs = query(date=date)

        vt_symbols: list[str] = []
        while rs.next():
            row: list[str] = rs.get_row_data()
            vt_symbols.append(to_vt_symbol(row[1]))

        if vt_symbols:
            index_components[date] = vt_symbols

    logger.info(f"成分股数据：{len(index_components)}个采样日期")

    return index_components


def download_bars(
    code: str,
    start: str,
    end: str,
    volume_scale: int = 1,
    turnover_scale: int = 1,
    adjust: str = "1"
) -> list[BarData]:
    """
    下载单只股票或指数的日线数据

    adjust : 1后复权 / 2前复权 / 3不复权
    因子研究使用后复权，避免除权日产生虚假的暴跌信号
    """
    is_index: bool = code.startswith(("sh.000", "sz.399"))

    fields: str = "date,open,high,low,close,volume,amount" if is_index else BAR_FIELDS

    rs = bs.query_history_k_data_plus(
        code,
        fields,
        start_date=start,
        end_date=end,
        frequency="d",
        adjustflag="3" if is_index else adjust
    )

    vt_symbol: str = to_vt_symbol(code)
    symbol, exchange_str = vt_symbol.split(".")
    exchange: Exchange = Exchange(exchange_str)

    bars: list[BarData] = []

    while rs.next():
        row: list[str] = rs.get_row_data()

        # 剔除停牌日：不写入K线，回测时策略即可通过"当日无K线推送"识别停牌
        if not is_index and row[7] != "1":
            continue

        try:
            close_price: float = float(row[4])
            volume: float = float(row[5])
        except ValueError:
            continue

        if not close_price or not volume:
            continue

        bars.append(BarData(
            symbol=symbol,
            exchange=exchange,
            datetime=datetime.strptime(row[0], "%Y-%m-%d"),
            interval=Interval.DAILY,
            open_price=float(row[1]),
            high_price=float(row[2]),
            low_price=float(row[3]),
            close_price=close_price,
            volume=volume * volume_scale,
            turnover=float(row[6]) * turnover_scale,
            open_interest=0,
            gateway_name="BAOSTOCK"
        ))

    return bars


def calibrate() -> tuple[int, int]:
    """
    标定成交量与成交额的单位

    必须用不复权数据（adjustflag="3"）：后复权会把价格按复权因子放大，
    而成交额始终是真实金额，用后复权价校验必然误判
    （实测600000后复权后比值只有0.08，真实应为1）。
    """
    rs = bs.query_history_k_data_plus(
        "sh.600000",
        "date,close,volume,amount",
        start_date="2024-01-02",
        end_date="2024-01-31",
        frequency="d",
        adjustflag="3"
    )

    closes: list[float] = []
    volumes: list[float] = []
    amounts: list[float] = []

    while rs.next():
        row: list[str] = rs.get_row_data()
        try:
            closes.append(float(row[1]))
            volumes.append(float(row[2]))
            amounts.append(float(row[3]))
        except ValueError:
            continue

    if not closes:
        logger.warning("无法获取不复权数据用于标定，按baostock文档声明的单位处理")
        return BAOSTOCK_EXPECTED_UNITS

    return calibrate_units(closes, volumes, amounts, expected=BAOSTOCK_EXPECTED_UNITS)


def main() -> None:
    """主函数"""
    args: argparse.Namespace = parse_args()

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"baostock登录失败：{login.error_msg}")

    try:
        lab: AlphaLab = AlphaLab(args.lab)

        # 1. 成分股历史
        index_components: dict[str, list[str]] = download_components(args.index, args.start, args.end)
        if not index_components:
            raise RuntimeError("没有查询到任何成分股数据")

        lab.save_component_data(args.index, index_components)

        vt_symbols: list[str] = sorted({s for symbols in index_components.values() for s in symbols})
        logger.info(f"成分股合计{len(vt_symbols)}只")

        # 标定单位
        volume_scale, turnover_scale = calibrate()

        logger.info("开始下载日线数据")

        # 2. 成分股日线
        failed: list[str] = []

        for i, vt_symbol in enumerate(vt_symbols, 1):
            symbol, exchange_str = vt_symbol.split(".")
            prefix: str = {"SSE": "sh", "SZSE": "sz", "BSE": "bj"}[exchange_str]

            bars: list[BarData] = download_bars(
                f"{prefix}.{symbol}", args.start, args.end, volume_scale, turnover_scale
            )

            if not bars:
                failed.append(vt_symbol)
                continue

            warning: str | None = check_adjusted_bars(bars)
            if warning:
                logger.warning(warning)

            lab.save_bar_data(bars)

            if i % 50 == 0:
                logger.info(f"进度：{i}/{len(vt_symbols)}")

        # 3. 基准指数日线
        index_bars: list[BarData] = download_bars(
            INDEX_CODE[args.index], args.start, args.end, volume_scale, turnover_scale
        )
        if index_bars:
            lab.save_bar_data(index_bars)
            logger.info(f"基准指数{args.index}共{len(index_bars)}根K线")
        else:
            failed.append(args.index)

        # 4. 合约参数
        save_contract_settings(lab, vt_symbols + [args.index])

        report_result(lab, vt_symbols, failed)
    finally:
        bs.logout()


if __name__ == "__main__":
    main()
