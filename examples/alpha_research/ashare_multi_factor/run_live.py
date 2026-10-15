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

策略日志会写进 .vntrader/log/vt_<日期>.log，便于事后复盘。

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

账户里已有的持仓会一并加进来。策略只能对订阅了行情的合约报单，
持仓不在订阅池里就卖不掉——会一直挂在账上，既不止损也不调仓，
占用的资金还不受策略的 max_capital 约束。
"""

import shutil
import sys
from pathlib import Path

from vnpy.event import EventEngine
from vnpy.trader.engine import MainEngine
from vnpy.trader.ui import MainWindow, create_qapp
from vnpy.trader.utility import TRADER_DIR

from vnpy_portfoliostrategy import PortfolioStrategyApp
from vnpy_portfoliostrategy.base import EVENT_PORTFOLIO_LOG
from vnpy_qmt import QmtGateway

sys.path.insert(0, str(Path(__file__).parent))

from download_common import to_vt_symbol                # noqa: E402
from vnpy_alphabacktester import AlphaBacktesterApp     # noqa: E402


# 订阅行情的股票数量，取信号排名靠前的这些
UNIVERSE_SIZE: int = 100

# 要刷新订阅池的策略类名
STRATEGY_CLASS: str = "AShareLiveStrategy"

LAB_PATH: str = r"D:\WorkSpace\alpha_lab\ashare10y_v2"

# 必须和策略参数里的 signal_name 一致。订阅池取自A信号、策略交易B信号时，
# 策略看中的股票可能根本没订阅行情，买不进去。
SIGNAL_NAME: str = "walkforward"


# 策略引擎只从 <TRADER_DIR>/strategies 加载策略类，而本项目的策略文件
# 放在示例目录里。每次改完手工拷贝太容易忘，启动时自动同步一次。
STRATEGY_FILES: list[str] = [
    "live_strategy.py",
    "risk_manager.py",
    "download_common.py",
    "st_filter.py",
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


def load_holdings() -> list[str] | None:
    """
    查询账户当前持仓，用于并入订阅池

    走的是 xttrader 的只读查询，和 test_qmt_link.py 同一条路：连的是本机
    已登录的 miniQMT 客户端，不需要账号密码。

    Returns
    -------
    list[str] | None
        None 表示查询失败，和"确实一只都没持仓"必须区分开：刷新订阅池时
        要是把失败当成空仓，就会把正持有的票从池里删掉，策略报不出卖单。
        任何一步失败都返回 None 而不是抛异常，不能因为查持仓失败就起不来界面。
    """
    setting_path: Path = Path.home() / ".vntrader" / "qmt_link_setting.json"
    if not setting_path.exists():
        print("没有 qmt_link_setting.json，跳过持仓查询")
        return None

    try:
        import json
        import time

        from xtquant import xttrader                    # type: ignore
        from xtquant.xttype import StockAccount         # type: ignore

        setting: dict = json.loads(setting_path.read_text(encoding="utf-8"))
        account_id: str = setting.get("account_id", "")
        if not account_id:
            print("配置里没有资金账号，跳过持仓查询")
            return None

        trader = xttrader.XtQuantTrader(setting["qmt_userdata_path"], int(time.time()))
        trader.start()
        if trader.connect() != 0:
            print("连不上 miniQMT，跳过持仓查询")
            return None

        account = StockAccount(account_id, setting.get("account_type", "STOCK"))
        trader.subscribe(account)

        positions = trader.query_stock_positions(account) or []
        symbols: list[str] = [
            to_vt_symbol(p.stock_code) for p in positions if p.volume
        ]

        trader.stop()

        if symbols:
            print(f"账户当前持仓 {len(symbols)} 只，一并加入订阅池：{symbols}")

        return symbols
    except Exception as e:                              # noqa: BLE001
        print(f"查询持仓失败，跳过：{e}")
        return None


def refresh_strategy_universe(universe: list[str]) -> None:
    """
    把已保存的策略配置里的订阅池刷新为最新信号的头部

    为什么必须做
    ------------
    订阅池在添加策略时被固化进 portfolio_strategy_setting.json，之后
    没有任何代码路径会更新它，而信号每天重算、排名churn很快。实测订阅池
    冻结在 2026-09-01 的 top-100：第5个交易日（正好是第一个调仓日）新
    top-10 只剩7只在池内，第24个交易日只剩2只——策略会去买第27/46/50/
    65/78名，而界面上稳定显示10只满仓、日志一行告警都没有。

    为什么在这里改而不在定时任务里改
    --------------------------------
    组合策略引擎在界面打开"组合策略"窗口时才读这个文件，而界面在增删改
    策略时又会整体重写它。17:00 的定时任务去写就可能和界面互相覆盖。
    这里是界面起来之前，引擎还没读、也还没有人改，不存在竞争。
    """
    from vnpy.trader.utility import load_json, save_json

    filename: str = "portfolio_strategy_setting.json"

    setting: dict = load_json(filename)
    if not setting:
        return

    changed: bool = False

    for name, cfg in setting.items():
        if cfg.get("class_name") != STRATEGY_CLASS:
            continue

        old: list[str] = cfg.get("vt_symbols", [])
        if old == universe:
            continue

        dropped: list[str] = [s for s in old if s not in universe]
        added: list[str] = [s for s in universe if s not in old]

        cfg["vt_symbols"] = universe
        changed = True

        print(
            f"策略 {name} 订阅池刷新：{len(old)} -> {len(universe)} 只"
            f"（新增{len(added)}、移出{len(dropped)}）"
        )

    if changed:
        save_json(filename, setting)


def restore_file_log() -> None:
    """
    把被 vnpy.alpha 删掉的日志文件输出加回来

    loguru 的 logger 是全局共享的。vnpy.trader.logger 导入时加了文件输出，
    随后导入的 vnpy.alpha.logger（回测界面要用）第一行就是 logger.remove()，
    把所有输出连同日志文件一起删了。结果界面进程从来没写过日志文件：
    策略日志、连接日志都只在界面窗口里，事后无从复盘。
    不改 vnpy 库本身，在这里补回来。
    """
    from vnpy.trader import logger as trader_logger
    from vnpy.trader.setting import SETTINGS

    if not SETTINGS["log.file"]:
        return

    trader_logger.logger.add(
        sink=trader_logger.file_path,
        level=trader_logger.level,
        format=trader_logger.format,
    )


def main() -> None:
    """主函数"""
    install_strategies()
    restore_file_log()

    universe: list[str] = load_universe()

    # 持仓必须订阅，否则策略报不出卖单
    holdings: list[str] | None = load_holdings()

    if holdings is None:
        print("查不到持仓，订阅池保持原样——把查询失败当成空仓会把持有的票移出池子，")
        print("策略就报不出卖单了。启动 miniQMT 后重跑即可刷新。")
    else:
        for vt_symbol in holdings:
            if vt_symbol not in universe:
                universe.append(vt_symbol)

        if universe:
            refresh_strategy_universe(universe)

    qapp = create_qapp()

    event_engine: EventEngine = EventEngine()
    main_engine: MainEngine = MainEngine(event_engine)

    main_engine.add_gateway(QmtGateway)
    main_engine.add_app(PortfolioStrategyApp)
    main_engine.add_app(AlphaBacktesterApp)

    # 策略的 write_log 发的是 EVENT_PORTFOLIO_LOG，而 LogEngine 默认只注册
    # EVENT_LOG——策略日志只进界面的日志窗口，不落盘。事后复盘时
    # .vntrader/log/vt_*.log 里一条策略日志都没有，只能去券商端反查。
    log_engine = main_engine.get_engine("log")
    if log_engine:
        log_engine.register_log(EVENT_PORTFOLIO_LOG)

    main_window: MainWindow = MainWindow(main_engine, event_engine)
    main_window.showMaximized()

    if universe:
        print()
        print("添加策略时，合约列表可直接粘贴：")
        print(",".join(universe))

    qapp.exec()


if __name__ == "__main__":
    main()
