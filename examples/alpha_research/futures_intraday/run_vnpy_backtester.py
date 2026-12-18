"""Open the vn.py CTA backtester with installed local strategies and data."""
import os
from collections import defaultdict

from vnpy.event import EventEngine
from vnpy.trader.engine import MainEngine
from vnpy.trader.constant import Offset
from vnpy.trader.ui import MainWindow, create_qapp
from vnpy.trader.utility import TRADER_DIR
from vnpy_ctabacktester import CtaBacktesterApp
from vnpy_ctabacktester.engine import BacktesterEngine
from vnpy_ctastrategy.backtesting import BacktestingEngine


class FixedFeeEngine(BacktestingEngine):
    def calculate_result(self):
        frame = super().calculate_result()
        if frame is None or self.strategy.__class__.__name__ != "IntradayChannelStrategy":
            return frame
        fees = defaultdict(float)
        for trade in self.trades.values():
            fee = self.strategy.open_fee if trade.offset == Offset.OPEN else self.strategy.close_today_fee
            fees[trade.datetime.date()] += fee * trade.volume
        frame["commission"] = [fees[day] for day in frame.index]
        frame["net_pnl"] = frame.total_pnl - frame.commission - frame.slippage
        return frame


class FixedFeeBacktester(BacktesterEngine):
    def init_engine(self):
        self.backtesting_engine = FixedFeeEngine()
        self.backtesting_engine.output = self.write_log
        self.load_strategy_class()
        self.init_datafeed()
        self.write_log("Fixed-fee intraday CTA backtester initialized")


class FuturesBacktesterApp(CtaBacktesterApp):
    engine_class = FixedFeeBacktester


def main(portfolio=False):
    from qh_portfolio import QHPortfolioApp

    # The installed CTA backtester discovers custom classes in cwd/strategies.
    os.chdir(TRADER_DIR)
    application = create_qapp()
    engine = MainEngine(EventEngine())
    engine.add_app(FuturesBacktesterApp)
    engine.add_app(QHPortfolioApp)
    window = MainWindow(engine, engine.event_engine)
    window.showMaximized()
    if portfolio:
        from qh_portfolio.ui import PortfolioWidget

        window.open_widget(PortfolioWidget, QHPortfolioApp.app_name)
        widget = window.widgets[QHPortfolioApp.app_name]
        widget.showMaximized()
        widget.run()
    application.exec()


if __name__ == "__main__":
    main()
