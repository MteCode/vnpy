"""
启动带Alpha回测界面的VeighNa Trader

用法：
    python run_trader.py

启动后在菜单栏「功能」里选择「Alpha回测」打开界面。

界面只负责回测，因子计算仍然用命令行完成：

    python run_backtesting.py --lab ./lab/ashare --universe ASHARE

跑完信号会存进研究实验室，界面里选中它就能反复调参数、看结果。
之所以这样分工，是因为全市场的因子计算要跑一个多小时，
放进界面既会卡住操作，也没必要每次调个持仓数就重算一遍。
"""

import sys
from pathlib import Path

from vnpy.event import EventEngine
from vnpy.trader.engine import MainEngine
from vnpy.trader.ui import MainWindow, create_qapp

sys.path.insert(0, str(Path(__file__).parent))

from vnpy_alphabacktester import AlphaBacktesterApp     # noqa: E402


def main() -> None:
    """主函数"""
    qapp = create_qapp()

    event_engine: EventEngine = EventEngine()
    main_engine: MainEngine = MainEngine(event_engine)

    main_engine.add_app(AlphaBacktesterApp)

    main_window: MainWindow = MainWindow(main_engine, event_engine)
    main_window.showMaximized()

    qapp.exec()


if __name__ == "__main__":
    main()
