"""
生成A股风格的模拟行情数据

用于在没有接入行情数据服务（迅投QMT、米筐RQData等）的情况下，
完整跑通"因子计算 -> 信号合成 -> 策略回测"的流程，验证代码是否可用。

模拟数据中刻意植入了两类A股市场上被反复验证的规律：
* 短期反转：过去5日涨幅越高，未来收益越低
* 低波动异象：波动率越低的股票，长期收益越高

因此回测应当能跑出正向的超额收益。请注意这只是用于验证流程的模拟数据，
不能用于评估策略在真实市场上的表现。
"""

from datetime import datetime, timedelta

import numpy as np

from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData

from vnpy.alpha import AlphaLab


# 模拟参数
STOCK_COUNT: int = 120              # 股票数量
START_DATE: datetime = datetime(2018, 1, 1)
END_DATE: datetime = datetime(2026, 9, 18)
INDEX_SYMBOL: str = "000300.SSE"    # 基准指数代码

REVERSAL_STRENGTH: float = 0.06     # 短期反转效应强度
LOWVOL_PREMIUM: float = 0.0005      # 低波动溢价（日度）


def create_symbols(count: int, rng: np.random.Generator) -> list[str]:
    """生成A股风格的合约代码，覆盖沪市主板、深市主板和创业板"""
    vt_symbols: list[str] = []

    for i in range(count):
        group: int = i % 3

        if group == 0:
            vt_symbols.append(f"60{i:04d}.SSE")         # 沪市主板
        elif group == 1:
            vt_symbols.append(f"00{i:04d}.SZSE")        # 深市主板
        else:
            vt_symbols.append(f"30{i:04d}.SZSE")        # 创业板

    return vt_symbols


def create_trading_days(start: datetime, end: datetime) -> list[datetime]:
    """生成交易日列表（用工作日近似，不考虑法定节假日）"""
    days: list[datetime] = []

    current: datetime = start
    while current <= end:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)

    return days


def simulate_returns(
    day_count: int,
    stock_count: int,
    rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """
    模拟股票日收益率序列

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (收益率矩阵[day, stock], 个股波动率向量)
    """
    # 个股特质波动率，在0.8%到3.5%之间
    sigmas: np.ndarray = rng.uniform(0.008, 0.035, stock_count)

    # 市场Beta
    betas: np.ndarray = rng.uniform(0.6, 1.4, stock_count)

    # 低波动溢价：波动率越低，长期漂移越高
    alphas: np.ndarray = LOWVOL_PREMIUM * (sigmas.mean() - sigmas) / sigmas.std()

    returns: np.ndarray = np.zeros((day_count, stock_count))

    for t in range(day_count):
        # 市场收益
        market_return: float = rng.normal(0.0002, 0.013)

        # 特质收益
        idio: np.ndarray = rng.normal(0, sigmas, stock_count)

        # 短期反转：过去5日的累计收益越高，当日收益越低
        if t >= 5:
            past: np.ndarray = returns[t - 5:t].sum(axis=0)
            reversal: np.ndarray = -REVERSAL_STRENGTH * (past - past.mean())
        else:
            reversal = np.zeros(stock_count)

        returns[t] = alphas + betas * market_return + idio + reversal

    # 限制在涨跌停范围内
    returns = np.clip(returns, -0.098, 0.098)

    return returns, sigmas


def build_bars(
    vt_symbol: str,
    days: list[datetime],
    stock_returns: np.ndarray,
    rng: np.random.Generator
) -> list[BarData]:
    """根据收益率序列构造K线数据"""
    symbol, exchange_str = vt_symbol.split(".")
    exchange: Exchange = Exchange(exchange_str)

    base_price: float = float(rng.uniform(5, 60))
    closes: np.ndarray = base_price * np.cumprod(1 + stock_returns)

    base_volume: float = float(rng.uniform(5e6, 1e8))

    bars: list[BarData] = []
    pre_close: float = base_price

    for i, dt in enumerate(days):
        close_price: float = float(closes[i])

        # 开盘跳空
        open_price: float = pre_close * (1 + float(rng.normal(0, 0.006)))

        # 日内最高最低价
        amplitude: float = abs(float(rng.normal(0, 0.012)))
        high_price: float = max(open_price, close_price) * (1 + amplitude)
        low_price: float = min(open_price, close_price) * (1 - amplitude)

        # 成交量与当日涨跌幅的绝对值正相关
        change: float = abs(close_price / pre_close - 1)
        volume: float = base_volume * (1 + 8 * change) * float(rng.uniform(0.5, 1.5))

        turnover: float = volume * (high_price + low_price + close_price) / 3

        bar: BarData = BarData(
            symbol=symbol,
            exchange=exchange,
            datetime=dt,
            interval=Interval.DAILY,
            open_price=round(open_price, 2),
            high_price=round(high_price, 2),
            low_price=round(low_price, 2),
            close_price=round(close_price, 2),
            volume=round(volume, 0),
            turnover=round(turnover, 2),
            open_interest=0,
            gateway_name="DEMO"
        )
        bars.append(bar)

        pre_close = close_price

    return bars


def build_index_bars(days: list[datetime], returns: np.ndarray) -> list[BarData]:
    """构造等权指数K线，作为回测的业绩基准"""
    symbol, exchange_str = INDEX_SYMBOL.split(".")
    exchange: Exchange = Exchange(exchange_str)

    index_returns: np.ndarray = returns.mean(axis=1)
    closes: np.ndarray = 3000 * np.cumprod(1 + index_returns)

    bars: list[BarData] = []
    pre_close: float = 3000.0

    for i, dt in enumerate(days):
        close_price: float = float(closes[i])

        bar: BarData = BarData(
            symbol=symbol,
            exchange=exchange,
            datetime=dt,
            interval=Interval.DAILY,
            open_price=round(pre_close, 2),
            high_price=round(max(pre_close, close_price), 2),
            low_price=round(min(pre_close, close_price), 2),
            close_price=round(close_price, 2),
            volume=0,
            turnover=0,
            open_interest=0,
            gateway_name="DEMO"
        )
        bars.append(bar)

        pre_close = close_price

    return bars


def generate(lab_path: str, seed: int = 20240101) -> AlphaLab:
    """生成模拟数据并写入研究实验室目录"""
    rng: np.random.Generator = np.random.default_rng(seed)

    lab: AlphaLab = AlphaLab(lab_path)

    vt_symbols: list[str] = create_symbols(STOCK_COUNT, rng)
    days: list[datetime] = create_trading_days(START_DATE, END_DATE)

    print(f"生成{len(vt_symbols)}只股票、{len(days)}个交易日的模拟数据")

    returns, _sigmas = simulate_returns(len(days), len(vt_symbols), rng)

    # 保存个股K线
    for i, vt_symbol in enumerate(vt_symbols):
        bars: list[BarData] = build_bars(vt_symbol, days, returns[:, i], rng)
        lab.save_bar_data(bars)

    # 保存指数K线
    lab.save_bar_data(build_index_bars(days, returns))

    # 保存指数成分股信息（模拟数据中成分固定不变）
    index_components: dict[str, list[str]] = {
        dt.strftime("%Y-%m-%d"): vt_symbols for dt in days
    }
    lab.save_component_data(INDEX_SYMBOL, index_components)

    # 保存回测所需的合约参数
    # long_rate：买入佣金万分之五；short_rate：卖出佣金万分之五 + 印花税千分之一
    for vt_symbol in vt_symbols + [INDEX_SYMBOL]:
        lab.add_contract_setting(
            vt_symbol,
            long_rate=5 / 10000,
            short_rate=15 / 10000,
            size=1,
            pricetick=0.01,
        )

    print(f"模拟数据已保存至：{lab.lab_path}")

    return lab


if __name__ == "__main__":
    generate("./lab/ashare_demo")
