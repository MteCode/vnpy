"""
用miniQMT（迅投xtquant）下载A股真实行情数据

需要本机已安装并登录miniQMT客户端。xtdata连接的是本机运行的客户端，
不需要任何账号密码，脚本也只使用xtdata（行情），完全不涉及xttrader（交易）。

与仓库中的download_data_xt.ipynb相比，这里直接调用xtdata而不是vnpy的datafeed，
目的是能显式指定复权方式（dividend_type="back"），这对因子计算至关重要：
不复权的数据在除权日会出现虚假暴跌，反转类和波动率类因子会被严重污染。

支持两种股票池：
    --universe all      全市场（默认，沪深A股约5200只，加--include-bse则含北交所）
    --universe index     指数成分股（需要先用tushare下载历史成分股，原因见下）

关于历史成分股的重要限制
------------------------
标准版miniQMT客户端**拿不到历史成分股**，实测：
    * xtdata.download_history_data("", "stocklistchange", ...) 报错 function not realize
    * xtdata.get_stock_list_in_sector("沪深300", date) 无视date参数，
      2020-01-02 与今天返回的300只完全相同（真实沪深300每年调整约10%）
用当前成分回测历史会产生严重的幸存者偏差，因此本脚本拒绝这么做：
选择 --universe index 时，必须先运行

    python download_data_tushare.py --components-only --lab ./lab/csi300

由tushare的index_weight接口提供真正的历史成分，本脚本只负责下载日线。

用法：
    # 全市场
    python download_data_qmt.py --lab ./lab/ashare --universe all --start 2018-01-01

    # 沪深300（需先用tushare下好成分股）
    python download_data_qmt.py --lab ./lab/csi300 --universe index --start 2018-01-01

    # 本地已有数据时跳过下载环节，只做转换入库
    python download_data_qmt.py --lab ./lab/ashare --skip-download
"""

import argparse
from datetime import datetime

import pandas as pd
from tqdm import tqdm
from xtquant import xtdata              # type: ignore

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData

from vnpy.alpha import AlphaLab, logger

from download_common import (
    to_vt_symbol,
    to_market_suffix,
    calibrate_units,
    check_adjusted_bars,
    save_contract_settings,
    build_universe_components,
    lab_stock_symbols,
    report_result,
)


# 迅投文档声明：股票日线成交量单位是手、成交额单位是元
QMT_EXPECTED_UNITS: tuple[int, int] = (100, 1)

# 全市场板块名
MARKET_SECTOR: str = "沪深A股"
MARKET_SECTOR_WITH_BSE: str = "沪深京A股"

# 全市场股票池在研究实验室中的存储键名
MARKET_UNIVERSE_KEY: str = "ASHARE"

# 常用指数代码（迅投格式）
INDEX_CODES: dict[str, str] = {
    "000300.SSE": "000300.SH",      # 沪深300
    "000905.SSE": "000905.SH",      # 中证500
    "000852.SSE": "000852.SH",      # 中证1000
    "000016.SSE": "000016.SH",      # 上证50
}

BAR_FIELDS: list[str] = ["open", "high", "low", "close", "volume", "amount"]

# 单只股票的批量读取数量，避免一次性读入全市场数据把内存撑爆
BATCH_SIZE: int = 200


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="用miniQMT下载A股行情数据")
    parser.add_argument("--lab", default="./lab/ashare", help="研究实验室目录")
    parser.add_argument("--universe", choices=["all", "index"], default="all", help="股票池范围")
    parser.add_argument("--index", default="000300.SSE", choices=list(INDEX_CODES), help="基准指数，也是index模式下的股票池")
    parser.add_argument("--include-bse", action="store_true", help="全市场模式下包含北交所")
    parser.add_argument("--start", default="2018-01-01", help="起始日期")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"), help="结束日期")
    parser.add_argument("--skip-download", action="store_true", help="跳过下载，直接读取本地已有数据")
    parser.add_argument(
        "--dividend", choices=["front", "back", "front_ratio", "back_ratio"], default="back_ratio",
        help="K线序列的复权方式。研究用 back_ratio（等比后复权）："
             "QMT 的 back 是等差后复权（送转按比例、现金分红按金额累加），"
             "分红越多的股票收益率被压得越扁——实测平安银行的日收益只剩真实值的77%%，"
             "茅台约80%%；back_ratio 的日收益与真实价格完全一致。"
             "不要用前复权做长周期回测：向前扣减累计分红会让高分红股被扣穿出现负价。"
             "同一个实验室里不能混用两种复权：save_bar_data 旧值恒胜，增量更新会把"
             "新口径接到旧口径的历史后面。换口径必须新建实验室"
    )
    return parser.parse_args()


def to_xt_date(date: str) -> str:
    """把YYYY-MM-DD转换成迅投使用的YYYYMMDD"""
    return date.replace("-", "")


def to_xt_symbol(vt_symbol: str) -> str:
    """把vt_symbol转换成迅投格式的代码"""
    return f"{vt_symbol.split('.')[0]}.{to_market_suffix(vt_symbol)}"


DIVIDEND_NAMES: dict[str, str] = {
    "front": "前复权（等差）",
    "back": "后复权（等差）",
    "front_ratio": "前复权（等比）",
    "back_ratio": "后复权（等比）",
}


def load_market_data(
    xt_symbols: list[str],
    start: str,
    end: str,
    *,
    dividend_type: str
) -> dict[str, pd.DataFrame]:
    """
    读取本地行情数据

    dividend_type 强制用关键字传入：写错复权方式不会报错，只会让因子静默失效，
    位置参数太容易看漏（标定必须用none，因子计算必须用back）。
    """
    return xtdata.get_market_data_ex(
        field_list=BAR_FIELDS,
        stock_list=xt_symbols,
        period="1d",
        start_time=start,
        end_time=end,
        dividend_type=dividend_type,
        fill_data=False
    )


def calibrate(xt_symbol: str, start: str, end: str) -> tuple[int, int]:
    """
    标定成交量与成交额的单位

    必须用不复权数据：后复权会把价格按复权因子放大，而成交额始终是真实金额，
    用后复权价校验必然误判（实测600000后复权后比值只有6.79，真实应为100）。
    """
    xtdata.download_history_data(xt_symbol, period="1d", start_time=start, end_time=end)

    data: dict[str, pd.DataFrame] = load_market_data([xt_symbol], start, end, dividend_type="none")
    df: pd.DataFrame | None = data.get(xt_symbol)

    if df is None or df.empty:
        logger.warning(f"无法获取{xt_symbol}的不复权数据用于标定，按迅投文档声明的单位处理")
        return QMT_EXPECTED_UNITS

    return calibrate_units(
        df["close"].tolist(),
        df["volume"].tolist(),
        df["amount"].tolist(),
        expected=QMT_EXPECTED_UNITS
    )


def get_universe(args: argparse.Namespace, lab: AlphaLab) -> tuple[list[str], str]:
    """
    确定股票池

    Returns
    -------
    tuple[list[str], str]
        (股票代码列表, 股票池在研究实验室中的存储键名)
    """
    if args.universe == "all":
        sector: str = MARKET_SECTOR_WITH_BSE if args.include_bse else MARKET_SECTOR

        xt_symbols: list[str] = xtdata.get_stock_list_in_sector(sector)
        if not xt_symbols:
            raise RuntimeError(f"板块{sector}为空，请确认miniQMT客户端已登录并完成板块数据下载")

        vt_symbols: list[str] = sorted(to_vt_symbol(s) for s in xt_symbols)

        logger.warning(
            f"全市场股票池取自板块[{sector}]，只包含当前仍在上市的{len(vt_symbols)}只股票，"
            f"已退市股票不在其中，回测结果存在幸存者偏差。"
            f"如需完整股票池，用 download_data_tushare.py --universe all 获取含退市股的列表"
        )

        return vt_symbols, MARKET_UNIVERSE_KEY

    # 指数成分股模式：必须使用外部提供的历史成分，不能用QMT当前成分冒充
    components: dict = lab.load_component_data(args.index, args.start, args.end)

    if not components:
        raise RuntimeError(
            f"{args.lab}中没有{args.index}的历史成分股数据。\n"
            f"标准版miniQMT客户端拿不到历史成分股（get_stock_list_in_sector无视日期参数，\n"
            f"只会返回当前成分），用当前成分回测历史会产生严重的幸存者偏差。\n"
            f"请先运行：python download_data_tushare.py --components-only "
            f"--lab {args.lab} --index {args.index}"
        )

    vt_symbols = sorted({s for symbols in components.values() for s in symbols})
    logger.info(f"从本地读取到{args.index}的历史成分股：{len(components)}个采样日期，合计{len(vt_symbols)}只")

    return vt_symbols, args.index


def convert_bars(
    df: pd.DataFrame,
    vt_symbol: str,
    volume_scale: int,
    turnover_scale: int,
    raw_df: pd.DataFrame | None = None
) -> list[BarData]:
    """
    把迅投返回的DataFrame转换成BarData列表

    raw_df 是同一只股票的不复权数据，其收盘价会被存进 open_interest 字段
    供策略计算一手金额和下单股数，原因见模块文档。
    """
    symbol, exchange_str = vt_symbol.split(".")
    exchange: Exchange = Exchange(exchange_str)

    raw_closes: dict = {}
    if raw_df is not None and not raw_df.empty:
        raw_closes = {str(k): float(v) for k, v in raw_df["close"].items()}

    bars: list[BarData] = []

    for date_str, row in df.iterrows():
        close_price: float = float(row["close"])
        volume: float = float(row["volume"])

        # 停牌日的成交量为零，直接跳过，回测时策略通过"当日无K线推送"识别停牌
        if not close_price or not volume:
            continue

        # 真实收盘价放进 open_interest；拿不到时回退为复权价，
        # 策略侧会据此退化为旧行为而不是崩掉
        real_close: float = raw_closes.get(str(date_str), close_price)

        bars.append(BarData(
            symbol=symbol,
            exchange=exchange,
            datetime=datetime.strptime(str(date_str), "%Y%m%d"),
            interval=Interval.DAILY,
            open_price=float(row["open"]),
            high_price=float(row["high"]),
            low_price=float(row["low"]),
            close_price=close_price,
            volume=volume * volume_scale,
            turnover=float(row["amount"]) * turnover_scale,
            open_interest=real_close,       # 不复权真实收盘价，见模块文档
            gateway_name="QMT"
        ))

    bars.sort(key=lambda bar: bar.datetime)

    return bars


def main() -> None:
    """主函数"""
    args: argparse.Namespace = parse_args()

    lab: AlphaLab = AlphaLab(args.lab)

    start: str = to_xt_date(args.start)
    end: str = to_xt_date(args.end)

    # 拉取板块分类（全市场模式需要）
    xtdata.download_sector_data()

    # 1. 确定股票池
    vt_symbols, universe_key = get_universe(args, lab)
    xt_symbols: list[str] = [to_xt_symbol(s) for s in vt_symbols]

    xt_index: str = INDEX_CODES[args.index]
    task_symbols: list[str] = xt_symbols + [xt_index]

    # 2. 标定单位（用一只流动性好的主板股票，且必须是不复权数据）
    volume_scale, turnover_scale = calibrate("600000.SH", "20240101", "20240131")

    logger.info(f"复权方式：{DIVIDEND_NAMES[args.dividend]}")

    # 3. 下载历史数据到本地
    if not args.skip_download:
        logger.info(f"开始下载{len(task_symbols)}只标的的历史数据，首次下载耗时较长")

        for xt_symbol in tqdm(task_symbols):
            xtdata.download_history_data(xt_symbol, period="1d", start_time=start, end_time=end)
    else:
        logger.info("跳过下载，直接读取本地已有数据")

    # 4. 分批读取并写入研究实验室
    logger.info("开始读取并转换数据")

    failed: list[str] = []

    for i in tqdm(range(0, len(vt_symbols), BATCH_SIZE)):
        batch_vt: list[str] = vt_symbols[i:i + BATCH_SIZE]
        batch_xt: list[str] = xt_symbols[i:i + BATCH_SIZE]

        data: dict[str, pd.DataFrame] = load_market_data(batch_xt, start, end, dividend_type=args.dividend)
        raw_data: dict[str, pd.DataFrame] = load_market_data(batch_xt, start, end, dividend_type="none")

        for vt_symbol, xt_symbol in zip(batch_vt, batch_xt, strict=True):
            df: pd.DataFrame | None = data.get(xt_symbol)

            if df is None or df.empty:
                failed.append(vt_symbol)
                continue

            bars: list[BarData] = convert_bars(
                df, vt_symbol, volume_scale, turnover_scale, raw_data.get(xt_symbol)
            )
            if not bars:
                failed.append(vt_symbol)
                continue

            warning: str | None = check_adjusted_bars(bars)
            if warning:
                logger.warning(warning)

            lab.save_bar_data(bars)

    # 5. 基准指数日线（指数不需要复权）
    index_data: dict[str, pd.DataFrame] = load_market_data([xt_index], start, end, dividend_type="none")
    index_df: pd.DataFrame | None = index_data.get(xt_index)

    if index_df is not None and not index_df.empty:
        index_bars: list[BarData] = convert_bars(index_df, args.index, volume_scale, turnover_scale)
        lab.save_bar_data(index_bars)
        logger.info(f"基准指数{args.index}共{len(index_bars)}根K线")
    else:
        failed.append(args.index)

    # 6. 全市场模式下，用每只股票实际的K线起止日期界定股票池
    #    板块只列当前上市的股票。只用它重建，已退市的会从历史月份里消失，
    #    回测就只剩活下来的股票（幸存者偏差）。所以并上实验室里已有日线的全部个股
    if args.universe == "all":
        universe: list[str] = sorted(set(vt_symbols) | set(lab_stock_symbols(lab)))
        components: dict[str, list[str]] = build_universe_components(lab, universe, universe_key)
        if components:
            lab.save_component_data(universe_key, components)

    # 7. 合约参数
    save_contract_settings(lab, vt_symbols + [args.index])

    report_result(lab, vt_symbols, failed)

    logger.info(f"回测时使用：python run_backtesting.py --lab {args.lab} --universe {universe_key} --index {args.index}")


if __name__ == "__main__":
    main()
