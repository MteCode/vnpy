"""
启动实盘/模拟盘版 VeighNa Trader

挂载三样东西：
    QmtGateway          连接本机 miniQMT，行情与交易都走它
    PortfolioStrategyApp 多合约策略引擎，承载 AShareLiveStrategy
    AlphaBacktesterApp   回测界面，方便随时对照回测结果

启动后：
    1. 菜单「系统」->「连接QMT」，填交易账号与 mini路径
    2. 菜单「功能」->「组合策略」，添加 AShareLiveStrategy
    3. 委托、成交、持仓、资金在主界面的监控表里实时可见

为什么用 vnpy_qmt 而不是 vnpy_xt
--------------------------------
vnpy_xt 面向迅投研付费数据服务，行情端会启动 xtdc 服务并要求 token，
实测在券商版 miniQMT 上空 token 启动直接段错误崩溃。
vnpy_qmt 的行情走 xtdata 本地客户端、交易走 xttrader，不需要 token，
实测可以正常连接（7664个合约、账户资金正常推送）。

策略的股票池
------------
实盘要订阅行情的合约由 vt_symbols 决定。全市场5000多只全订阅没有必要，
这里只订阅信号排名靠前的一批，数量由 UNIVERSE_SIZE 控制。
排名之外的股票不会被买入，但已持仓的会被带上以便正常卖出。
"""

import shutil
import sys
from pathlib import Path

from vnpy.event import EventEngine
from vnpy.trader.engine import MainEngine
from vnpy.trader.ui import MainWindow, create_qapp
from vnpy.trader.utility import TRADER_DIR

from vnpy_portfoliostrategy import PortfolioStrategyApp
from vnpy_qmt import QmtGateway

sys.path.insert(0, str(Path(__file__).parent))

from vnpy_alphabacktester import AlphaBacktesterApp     # noqa: E402


# 订阅行情的股票数量，取信号排名靠前的这些
UNIVERSE_SIZE: int = 100

LAB_PATH: str = r"D:\WorkSpace\alpha_lab\ashare10y"
SIGNAL_NAME: str = "ashare_multi_factor_score"


# 策略引擎只从 <TRADER_DIR>/strategies 加载策略类，而本项目的策略文件
# 放在示例目录里。每次改完手工拷贝太容易忘，启动时自动同步一次。
STRATEGY_FILES: list[str] = [
    "live_strategy.py",
    "risk_manager.py",
    "download_common.py",
]


def install_strategies() -> None:
    """把策略文件同步到vnpy的策略目录"""
    src_dir: Path = Path(__file__).parent
    dst_dir: Path = Path(TRADER_DIR) / "strategies"
    dst_dir.mkdir(parents=True, exist_ok=True)

    for name in STRATEGY_FILES:
        src: Path = src_dir / name
        if not src.exists():
            print(f"缺少策略文件：{src}")
            continue

        shutil.copy2(src, dst_dir / name)

    print(f"策略文件已同步到 {dst_dir}")


def load_universe() -> list[str]:
    """
    从最新一期信号里取排名靠前的股票作为订阅池

    读不到信号时返回空列表，策略添加时再手工指定合约。
    """
    import polars as pl

    file_path: Path = Path(LAB_PATH) / "signal" / f"{SIGNAL_NAME}.parquet"
    if not file_path.exists():
        print(f"信号文件不存在：{file_path}")
        return []

    df: pl.DataFrame = pl.read_parquet(file_path)
    if df.is_empty():
        return []

    last_dt = df["datetime"].max()
    latest: pl.DataFrame = (
        df.filter(pl.col("datetime") == last_dt)
        .sort("signal", descending=True)
        .head(UNIVERSE_SIZE)
    )

    symbols: list[str] = list(latest["vt_symbol"])
    print(f"信号日期 {str(last_dt)[:10]}，取排名前 {len(symbols)} 只作为订阅池")
    print(f"前5名：{symbols[:5]}")

    return symbols


def main() -> None:
    """主函数"""
    install_strategies()

    universe: list[str] = load_universe()

    qapp = create_qapp()

    event_engine: EventEngine = EventEngine()
    main_engine: MainEngine = MainEngine(event_engine)

    main_engine.add_gateway(QmtGateway)
    main_engine.add_app(PortfolioStrategyApp)
    main_engine.add_app(AlphaBacktesterApp)

    main_window: MainWindow = MainWindow(main_engine, event_engine)
    main_window.showMaximized()

    if universe:
        print()
        print("添加策略时，合约列表可直接粘贴：")
        print(",".join(universe))

    qapp.exec()


if __name__ == "__main__":
    main()
