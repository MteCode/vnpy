"""
启动带Alpha回测界面的VeighNa Trader

用法：
    python run_trader.py

启动后在菜单栏「功能」里选择「Alpha回测」打开界面。

另外挂了「CTA回测」，用来回测单标的择时策略（如 etf_double_ma.py 里的
沪深300 ETF 双均线）。CTA 回测从 vnpy 数据库读K线，先用
run_etf_double_ma.py 把 510300 日线写进去；策略文件启动时自动同步到
<TRADER_DIR>/strategies，界面的策略下拉框里选 EtfDoubleMaStrategy。

界面只负责回测，因子计算仍然用命令行完成：

    python run_backtesting.py --lab ./lab/ashare --universe ASHARE

跑完信号会存进研究实验室，界面里选中它就能反复调参数、看结果。
之所以这样分工，是因为全市场的因子计算要跑一个多小时，
放进界面既会卡住操作，也没必要每次调个持仓数就重算一遍。
"""

import shutil
import sys
from pathlib import Path

from vnpy.event import EventEngine
from vnpy.trader.engine import MainEngine
from vnpy.trader.ui import MainWindow, create_qapp
from vnpy.trader.utility import TRADER_DIR
from vnpy_ctabacktester import CtaBacktesterApp

sys.path.insert(0, str(Path(__file__).parent))

from vnpy_alphabacktester import AlphaBacktesterApp     # noqa: E402


# CTA 回测界面只从 <TRADER_DIR>/strategies 加载用户策略
CTA_STRATEGY_FILES: list[str] = ["etf_double_ma.py"]


def install_cta_strategies() -> None:
    """把 CTA 策略文件同步到 vnpy 的策略目录"""
    dst: Path = Path(TRADER_DIR) / "strategies"
    dst.mkdir(parents=True, exist_ok=True)

    for name in CTA_STRATEGY_FILES:
        shutil.copy2(Path(__file__).parent / name, dst / name)


def main() -> None:
    """主函数"""
    install_cta_strategies()

    qapp = create_qapp()

    event_engine: EventEngine = EventEngine()
    main_engine: MainEngine = MainEngine(event_engine)

    main_engine.add_app(AlphaBacktesterApp)
    main_engine.add_app(CtaBacktesterApp)

    main_window: MainWindow = MainWindow(main_engine, event_engine)
    main_window.showMaximized()

    qapp.exec()


if __name__ == "__main__":
    main()
