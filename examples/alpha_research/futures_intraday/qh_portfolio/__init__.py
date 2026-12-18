"""Backtest-only vn.py application. No order gateway."""

from pathlib import Path

from vnpy.trader.app import BaseApp
from vnpy.trader.engine import BaseEngine
from vnpy_portfoliostrategy import PortfolioStrategyApp

APP_NAME = "QHPortfolio"


class ResearchEngine(BaseEngine):
    def __init__(self, main_engine, event_engine):
        super().__init__(main_engine, event_engine, APP_NAME)
        self.worker = None

    def close(self):
        if self.worker:
            self.worker.wait()


class QHPortfolioApp(BaseApp):
    app_name = APP_NAME
    app_module = __name__
    app_path = Path(__file__).parent
    display_name = "期货组合回测"
    engine_class = ResearchEngine
    widget_name = "PortfolioWidget"
    icon_name = PortfolioStrategyApp.icon_name
