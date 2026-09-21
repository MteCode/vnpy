"""
Alpha多因子回测 VeighNa Trader 应用

vnpy自带的图形回测器 vnpy_ctabacktester 只接受单个合约、且只收录
CtaTemplate 的子类，装不下多因子截面选股策略；vnpy_portfoliostrategy
虽然支持多合约，但它的界面只有实盘策略管理，没有回测界面。
所以这里按 BaseApp 的规范自己做一个。

在启动脚本里注册即可：

    from vnpy_alphabacktester import AlphaBacktesterApp
    main_engine.add_app(AlphaBacktesterApp)
"""

from pathlib import Path

from vnpy.trader.app import BaseApp

from .engine import APP_NAME, AlphaBacktesterEngine


__all__ = [
    "APP_NAME",
    "AlphaBacktesterApp",
    "AlphaBacktesterEngine",
]


class AlphaBacktesterApp(BaseApp):
    """Alpha多因子回测应用"""

    app_name: str = APP_NAME
    app_module: str = __module__
    app_path: Path = Path(__file__).parent
    display_name: str = "Alpha回测"
    engine_class: type[AlphaBacktesterEngine] = AlphaBacktesterEngine
    widget_name: str = "AlphaBacktesterManager"
    icon_name: str = ""
