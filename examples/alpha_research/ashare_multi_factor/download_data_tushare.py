"""
用tushare pro下载A股真实行情数据

需要tushare账号的token，通过环境变量或命令行传入，不要写死在代码里：

    set TUSHARE_TOKEN=你的token          # Windows
    export TUSHARE_TOKEN=你的token       # Linux / macOS

三种典型用法
------------
1. 只下载历史成分股，日线交给miniQMT（推荐，最省tushare积分）

       python download_data_tushare.py --components-only --lab ./lab/csi300
       python download_data_qmt.py --universe index --lab ./lab/csi300

   标准版miniQMT拿不到历史成分股，而tushare的index_weight接口有真正的历史，
   两边配合既能规避幸存者偏差，又能用上QMT的本地高速行情。

2. 全部用tushare下载指数成分股池

       python download_data_tushare.py --lab ./lab/csi300 --universe index

3. 全市场（含已退市股票，股票池最完整）

       python download_data_tushare.py --lab ./lab/ashare --universe all

注意tushare有每分钟调用次数限制，积分不同限制不同。频繁报错时调大 --sleep。
全市场约5000只股票，按默认间隔需要较长时间。
"""

import argparse
import os
import time
from collections.abc import Callable
from datetime import datetime

import pandas as pd
import tushare as ts             # type: ignore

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
    report_result,
)


# tushare文档声明：成交量单位是手、成交额单位是千元
TUSHARE_EXPECTED_UNITS: tuple[int, int] = (100, 1000)

# 全市场股票池在研究实验室中的存储键名
MARKET_UNIVERSE_KEY: str = "ASHARE"

# 常用指数代码
INDEX_CODES: dict[str, str] = {
    "000300.SSE": "000300.SH",      # 沪深300
    "000905.SSE": "000905.SH",      # 中证500
    "000852.SSE": "000852.SH",      # 中证1000
    "000016.SSE": "000016.SH",      # 上证50
}


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="用tushare下载A股行情数据")
    parser.add_argument("--lab", default="./lab/csi300", help="研究实验室目录")
    parser.add_argument("--universe", choices=["all", "index"], default="index", help="股票池范围")
    parser.add_argument("--index", default="000300.SSE", choices=list(INDEX_CODES), help="基准指数，也是index模式下的股票池")
    parser.add_argument("--components-only", action="store_true", help="只下载历史成分股，不下载日线")
    parser.add_argument("--fill-missing", action="store_true", help="只补下研究目录中尚未存在的股票，用于给QMT数据补退市股")
    parser.add_argument("--start", default="2018-01-01", help="起始日期")
    parser.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"), help="结束日期")
    parser.add_argument("--token", default=os.environ.get("TUSHARE_TOKEN", ""), help="tushare token")
    parser.add_argument("--sleep", type=float, default=0.35, help="每次接口调用之间的间隔秒数")
    parser.add_argument("--retry", type=int, default=3, help="接口调用失败时的重试次数")
    return parser.parse_args()


def to_ts_date(date: str) -> str:
    """把YYYY-MM-DD转换成tushare使用的YYYYMMDD"""
    return date.replace("-", "")


def call_with_retry(func: Callable, retry: int, sleep: float, **kwargs) -> pd.DataFrame | None:
    """带重试和限速的接口调用"""
    for i in range(retry):
        try:
            df: pd.DataFrame | None = func(**kwargs)
            time.sleep(sleep)
            return df
        except Exception as ex:                                     # noqa: BLE001
            wait: float = sleep * (2 ** i) + 1
            logger.warning(f"接口调用失败（第{i + 1}次）：{ex}，{wait:.1f}秒后重试")
            time.sleep(wait)

    return None


def download_components(
    pro,
    index_symbol: str,
    start: str,
    end: str,
    retry: int,
    sleep: float
) -> dict[str, list[str]]:
    """
    下载指数成分股的历史变动

    index_weight接口按月发布权重数据，单次调用上限1000行，
    沪深300每月300行，因此按月查询最稳妥。
    """
    ts_index: str = INDEX_CODES[index_symbol]

    start_dt: datetime = datetime.strptime(start, "%Y-%m-%d")
    end_dt: datetime = datetime.strptime(end, "%Y-%m-%d")

    index_components: dict[str, list[str]] = {}

    year, month = start_dt.year, start_dt.month
    while datetime(year, month, 1) <= end_dt:
        month_end: int = 28 if month == 2 else 30 if month in (4, 6, 9, 11) else 31

        df: pd.DataFrame | None = call_with_retry(
            pro.index_weight,
            retry,
            sleep,
            index_code=ts_index,
            start_date=f"{year}{month:02d}01",
            end_date=f"{year}{month:02d}{month_end}"
        )

        if df is not None and not df.empty:
            # 同一个月可能有多个发布日期，取最后一个
            trade_date: str = str(df["trade_date"].max())
            symbols: list[str] = [
                to_vt_symbol(code)
                for code in df[df["trade_date"] == trade_date]["con_code"]
            ]

            date_key: str = f"{trade_date[:4]}-{trade_date[4:6]}-{trade_date[6:]}"
            index_components[date_key] = symbols

        month += 1
        if month > 12:
            year, month = year + 1, 1

    logger.info(f"成分股数据：{len(index_components)}个采样日期")

    return index_components


def download_all_symbols(pro, retry: int, sleep: float) -> list[str]:
    """
    下载全市场股票列表

    同时取上市、退市、暂停上市三种状态，退市股票必须包含在内，
    否则回测只会在"活到今天"的股票里选股，产生严重的幸存者偏差。
    """
    vt_symbols: set[str] = set()

    for status, desc in [("L", "上市"), ("D", "退市"), ("P", "暂停上市")]:
        df: pd.DataFrame | None = call_with_retry(
            pro.stock_basic,
            retry,
            sleep,
            list_status=status,
            fields="ts_code,name,list_date,delist_date"
        )

        if df is None or df.empty:
            logger.warning(f"没有查询到{desc}状态的股票")
            continue

        logger.info(f"{desc}股票：{len(df)}只")
        vt_symbols.update(to_vt_symbol(code) for code in df["ts_code"])

    return sorted(vt_symbols)


def calibrate(pro, retry: int, sleep: float) -> tuple[int, int]:
    """
    标定成交量与成交额的单位

    用daily接口（不复权）而不是pro_bar(adj="hfq")：后复权会把价格按复权因子放大，
    而成交额始终是真实金额，用后复权价校验必然误判。
    """
    df: pd.DataFrame | None = call_with_retry(
        pro.daily,
        retry,
        sleep,
        ts_code="600000.SH",
        start_date="20240102",
        end_date="20240131"
    )

    if df is None or df.empty:
        logger.warning("无法获取不复权数据用于标定，按tushare文档声明的单位处理")
        return TUSHARE_EXPECTED_UNITS

    return calibrate_units(
        df["close"].tolist(),
        df["vol"].tolist(),
        df["amount"].tolist(),
        expected=TUSHARE_EXPECTED_UNITS
    )


def convert_bars(df: pd.DataFrame, vt_symbol: str, volume_scale: int, turnover_scale: int) -> list[BarData]:
    """把tushare返回的DataFrame转换成BarData列表"""
    symbol, exchange_str = vt_symbol.split(".")
    exchange: Exchange = Exchange(exchange_str)

    bars: list[BarData] = []

    for row in df.itertuples():
        close_price: float = float(row.close)
        volume: float = float(row.vol)

        # tushare不返回停牌日的数据，这里只需过滤异常值
        if not close_price or not volume:
            continue

        bars.append(BarData(
            symbol=symbol,
            exchange=exchange,
            datetime=datetime.strptime(str(row.trade_date), "%Y%m%d"),
            interval=Interval.DAILY,
            open_price=float(row.open),
            high_price=float(row.high),
            low_price=float(row.low),
            close_price=close_price,
            volume=volume * volume_scale,
            turnover=float(row.amount) * turnover_scale,
            open_interest=0,
            gateway_name="TUSHARE"
        ))

    bars.sort(key=lambda bar: bar.datetime)

    return bars


def main() -> None:
    """主函数"""
    args: argparse.Namespace = parse_args()

    # token优先级：命令行 > 环境变量 > tushare自身持久化的 ~/tk.csv
    # 用ts.set_token()存过一次之后就不用再传，脚本也不会接触到token的明文
    if args.token:
        ts.set_token(args.token)

    if not ts.get_token():
        raise RuntimeError(
            "找不到tushare token。三选一：""\n"
            "  1. 在自己的终端执行一次 ts.set_token('你的token')，之后无需再传""\n"
            "  2. 设置环境变量 TUSHARE_TOKEN""\n"
            "  3. 使用 --token 参数"
        )

    pro = ts.pro_api()

    lab: AlphaLab = AlphaLab(args.lab)

    start: str = to_ts_date(args.start)
    end: str = to_ts_date(args.end)

    # 1. 确定股票池
    if args.universe == "index":
        index_components: dict[str, list[str]] = download_components(
            pro, args.index, args.start, args.end, args.retry, args.sleep
        )
        if not index_components:
            raise RuntimeError("没有查询到任何成分股数据，请检查token权限和日期区间")

        lab.save_component_data(args.index, index_components)

        vt_symbols: list[str] = sorted({s for symbols in index_components.values() for s in symbols})
        universe_key: str = args.index
    else:
        vt_symbols = download_all_symbols(pro, args.retry, args.sleep)
        universe_key = MARKET_UNIVERSE_KEY

    logger.info(f"股票池合计{len(vt_symbols)}只")

    # 只补研究目录中缺失的股票。
    # 典型场景：日线用miniQMT下载（本地快），但QMT的板块只含当前在市股票，
    # 已退市的拿不到。退市股对反转类策略尤其关键——跌到退市的股票
    # 正是反转因子最想买的那一批，缺了它们回测会系统性偏乐观。
    if args.fill_missing:
        existing: set[str] = {f.stem for f in lab.daily_path.glob("*.parquet")}
        missing: list[str] = [s for s in vt_symbols if s not in existing]

        logger.info(f"研究目录已有{len(existing)}只，需要补下{len(missing)}只")

        if not missing:
            logger.info("没有缺失的股票，无需补下")
            return

        vt_symbols = missing

    if args.components_only:
        logger.info("已完成成分股下载。日线数据可以用miniQMT下载：")
        logger.info(f"  python download_data_qmt.py --lab {args.lab} --universe index --index {args.index}")
        return

    # 2. 标定单位
    volume_scale, turnover_scale = calibrate(pro, args.retry, args.sleep)

    # 3. 成分股后复权日线
    failed: list[str] = []

    for i, vt_symbol in enumerate(vt_symbols, 1):
        df: pd.DataFrame | None = call_with_retry(
            ts.pro_bar,
            args.retry,
            args.sleep,
            ts_code=f"{vt_symbol.split('.')[0]}.{to_market_suffix(vt_symbol)}",
            adj="hfq",                      # 后复权，避免除权日产生虚假的暴跌信号
            freq="D",
            asset="E",
            start_date=start,
            end_date=end
        )

        if df is None or df.empty:
            failed.append(vt_symbol)
            continue

        bars: list[BarData] = convert_bars(df, vt_symbol, volume_scale, turnover_scale)
        if not bars:
            failed.append(vt_symbol)
            continue

        warning: str | None = check_adjusted_bars(bars)
        if warning:
            logger.warning(warning)

        lab.save_bar_data(bars)

        if i % 100 == 0:
            logger.info(f"进度：{i}/{len(vt_symbols)}")

    # 4. 基准指数日线（指数不需要复权）
    index_df: pd.DataFrame | None = call_with_retry(
        pro.index_daily,
        args.retry,
        args.sleep,
        ts_code=INDEX_CODES[args.index],
        start_date=start,
        end_date=end
    )

    if index_df is not None and not index_df.empty:
        index_bars: list[BarData] = convert_bars(index_df, args.index, volume_scale, turnover_scale)
        lab.save_bar_data(index_bars)
        logger.info(f"基准指数{args.index}共{len(index_bars)}根K线")
    else:
        failed.append(args.index)

    # 5. 全市场模式下，用每只股票实际的K线起止日期界定股票池
    # 补下模式要把研究目录里所有股票都算进去，而不只是本次新增的那批
    if args.universe == "all":
        all_symbols: list[str] = sorted({f.stem for f in lab.daily_path.glob("*.parquet")})
        components: dict[str, list[str]] = build_universe_components(lab, all_symbols, universe_key)
        if components:
            lab.save_component_data(universe_key, components)

    # 6. 合约参数
    save_contract_settings(lab, vt_symbols + [args.index])

    report_result(lab, vt_symbols, failed)

    logger.info(f"回测时使用：python run_backtesting.py --lab {args.lab} --universe {universe_key} --index {args.index}")


if __name__ == "__main__":
    main()
