"""
Alpha回测引擎

包装vnpy.alpha的回测流程，让它能在VeighNa Trader的图形界面里运行。

设计上只负责"回测"这一步，因子计算仍然交给命令行脚本：
全市场900万行的因子计算要跑一个小时，放进界面既卡又没必要。
脚本算完把信号存进研究实验室，界面直接读已保存的信号，
这样调策略参数和风控参数能在几秒内看到结果。
"""

import gc
import sys
import traceback
from datetime import datetime
from pathlib import Path
from threading import Thread
from typing import Any

from vnpy.event import Event, EventEngine
from vnpy.trader.engine import BaseEngine, MainEngine
from vnpy.trader.constant import Interval
from vnpy.trader.object import TradeData
from vnpy.trader.utility import load_json, save_json

# 复用同目录下的策略与工具模块
sys.path.insert(0, str(Path(__file__).parent.parent))

from ashare_strategy import AShareMultiFactorStrategy     # noqa: E402
from download_common import Board, filter_boards          # noqa: E402
from st_filter import filter_st_next_day, require_st_periods    # noqa: E402
from ashare_backtesting import AShareBacktestingEngine          # noqa: E402


APP_NAME = "AlphaBacktester"

# vnpy的MainEngine在初始化时会执行 os.chdir(TRADER_DIR)（见 vnpy/trader/engine.py），
# 把工作目录切到.vntrader所在目录，没有的话就切到用户主目录。
# 所以界面里填的相对路径不能按当时的工作目录解析，否则会指到用户主目录去。
# 这里在模块导入时记下启动目录——app模块的导入发生在MainEngine构造之前。
LAUNCH_DIR: Path = Path.cwd()

EVENT_ALPHA_LOG = "eAlphaLog"
EVENT_ALPHA_FINISHED = "eAlphaFinished"

# 界面配置的保存文件，落在vnpy的.vntrader目录下
SETTING_FILENAME = "alpha_backtester_setting.json"


def resolve_path(path_str: str) -> Path:
    """
    解析用户输入的路径

    相对路径按启动目录解析，而不是按当前工作目录：
    MainEngine启动时会切换工作目录，直接用相对路径会指到用户主目录。
    """
    path: Path = Path(path_str)

    if path.is_absolute():
        return path

    return (LAUNCH_DIR / path).resolve()


class AlphaBacktesterEngine(BaseEngine):
    """Alpha策略回测引擎"""

    def __init__(self, main_engine: MainEngine, event_engine: EventEngine) -> None:
        """构造函数"""
        super().__init__(main_engine, event_engine, APP_NAME)

        self.lab: Any = None
        self.lab_path: str = ""

        self.backtesting_engine: Any = None
        self.last_setting: dict = {}
        self.thread: Thread | None = None

        self.statistics: dict = {}

    # ------------------------------------------------------------------
    # 界面配置持久化
    # ------------------------------------------------------------------
    def load_setting(self) -> dict:
        """
        读取上次保存的界面配置

        数据目录、样本区间、策略与风控参数每次重填一遍太折腾，
        而且数据目录往往是个很长的绝对路径。
        """
        return load_json(SETTING_FILENAME)

    def save_setting(self, setting: dict) -> None:
        """保存界面配置"""
        save_json(SETTING_FILENAME, setting)

    # ------------------------------------------------------------------
    # 研究实验室
    # ------------------------------------------------------------------
    def load_lab(self, lab_path: str) -> bool:
        """加载研究实验室目录"""
        path: Path = resolve_path(lab_path)

        if not path.exists():
            self.write_log(f"目录不存在：{path}")
            return False

        from vnpy.alpha import AlphaLab

        self.lab = AlphaLab(str(path))
        self.lab_path = str(path)

        self.write_log(f"已加载研究实验室：{path}")
        return True

    def get_signal_range(self, signal_name: str) -> tuple[str, str, int]:
        """
        获取信号覆盖的日期范围

        回测区间超出信号范围时，超出的那些交易日策略拿不到信号、
        直接空转，但回测照样会把它们算进总交易日和年化收益里，
        得到一个被严重稀释、看不出问题的结果。
        """
        if not self.lab:
            return "", "", 0

        signal = self.lab.load_signal(signal_name)
        if signal is None or signal.is_empty():
            return "", "", 0

        return (
            str(signal["datetime"].min())[:10],
            str(signal["datetime"].max())[:10],
            signal["datetime"].n_unique(),
        )

    def get_signal_names(self) -> list[str]:
        """获取已保存的信号列表"""
        if not self.lab:
            return []

        return sorted(self.lab.list_all_signals())

    def get_universe_names(self) -> list[str]:
        """
        获取已保存的股票池列表

        成分股数据用shelve保存，不同平台落盘的文件后缀不同
        （.dat/.dir/.bak 或者无后缀），这里统一按主名去重。
        """
        if not self.lab:
            return []

        names: set[str] = set()

        for file_path in self.lab.component_path.iterdir():
            if file_path.is_dir():
                continue

            name: str = file_path.name
            for suffix in (".dat", ".dir", ".bak", ".db"):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
                    break

            names.add(name)

        return sorted(names)

    # ------------------------------------------------------------------
    # 回测
    # ------------------------------------------------------------------
    def start_backtesting(self, setting: dict) -> bool:
        """启动回测（在后台线程中执行，避免界面卡死）"""
        if self.thread and self.thread.is_alive():
            self.write_log("已有回测正在运行，请等待结束")
            return False

        if not self.lab:
            self.write_log("尚未加载研究实验室目录")
            return False

        self.thread = Thread(target=self._run_backtesting, args=(setting,))
        self.thread.start()

        return True

    def _run_backtesting(self, setting: dict) -> None:
        """回测执行逻辑"""
        try:
            self._do_backtesting(setting)
        except Exception:                                       # noqa: BLE001
            self.write_log(f"回测触发异常：\n{traceback.format_exc()}")
        finally:
            self.event_engine.put(Event(EVENT_ALPHA_FINISHED))

    def _do_backtesting(self, setting: dict) -> None:
        """实际的回测流程"""

        # 读取已保存的信号
        signal_name: str = setting["signal_name"]
        signal = self.lab.load_signal(signal_name)

        if signal is None:
            self.write_log(f"找不到信号：{signal_name}")
            return

        # 剔除 ST 是硬性条件：信号日是 ST 的、以及成交日（下一个交易日）戴帽的都不能买。
        # 信号生产时只剔了信号日当天的 ST，次日戴帽的会在成交日买进来。没有 ST 数据直接报错
        before: int = signal.height
        periods = require_st_periods(self.lab.lab_path)
        signal = filter_st_next_day(signal, periods)
        self.write_log(f"按时点剔除 ST（含成交日戴帽）：{before - signal.height} 行")

        sig_start: str = str(signal["datetime"].min())[:10]
        sig_end: str = str(signal["datetime"].max())[:10]
        sig_days: int = signal["datetime"].n_unique()

        self.write_log(
            f"已加载信号{signal_name}，共{signal.height}行，"
            f"覆盖 {sig_start} ~ {sig_end}（{sig_days}个交易日）"
        )

        # 回测区间超出信号范围时告警。超出的日子策略拿不到信号会空转，
        # 但这些天照样计入总交易日和年化收益，把结果稀释得看不出问题
        bt_start: str = setting["start"].strftime("%Y-%m-%d")
        bt_end: str = setting["end"].strftime("%Y-%m-%d")

        if bt_start < sig_start or bt_end > sig_end:
            self.write_log(
                f"警告：回测区间 {bt_start} ~ {bt_end} 超出信号覆盖范围。"
                f"范围外的交易日策略拿不到信号会空转，但仍计入统计指标，"
                f"结果会被稀释。建议把区间改为 {sig_start} ~ {sig_end}"
            )

        # 组织股票池
        universe: str = setting["universe"]
        start: datetime = setting["start"]
        end: datetime = setting["end"]

        vt_symbols: list[str] = self.lab.load_component_symbols(
            universe, setting["universe_start"], end
        )
        if not vt_symbols:
            self.write_log(f"股票池{universe}为空")
            return

        exclude: set[Board] = setting["exclude_boards"]
        if exclude:
            before: int = len(vt_symbols)
            vt_symbols = filter_boards(vt_symbols, exclude)

            names: str = "、".join(b.value for b in exclude)
            self.write_log(f"排除{names}，股票池 {before} -> {len(vt_symbols)} 只")

        self.write_log(f"股票池共{len(vt_symbols)}只，开始加载历史数据")

        # 配置回测引擎
        # 撮合按 A 股实盘规则：停牌不成交、开盘涨停买不到、开盘跌停卖不掉、开盘价加滑点、最低 5 元佣金
        engine = AShareBacktestingEngine(self.lab, slippage=setting.get("slippage", 0.001), st_periods=periods)

        engine.set_parameters(
            vt_symbols=vt_symbols,
            interval=Interval.DAILY,
            start=start,
            end=end,
            capital=setting["capital"],
            annual_days=242
        )

        engine.add_strategy(AShareMultiFactorStrategy, setting["strategy_setting"], signal)

        engine.load_data()
        self.write_log("历史数据加载完成，开始回放")

        engine.run_backtesting()
        engine.calculate_result()

        self.statistics = engine.calculate_statistics()

        # 原始K线只在回放时用。全市场 8 年约千万根 BarData，占 10GB 上下，
        # 留着会一直压在常驻的实盘进程里（图表和详细报告只用逐日结果和成交）
        engine.history_data = {}
        engine.dts = set()
        gc.collect()

        self.backtesting_engine = engine
        self.last_setting = setting

        risk = engine.strategy.risk
        self.write_log(
            f"回测完成。个股止损{risk.stop_loss_count}次，"
            f"个股止盈{risk.take_profit_count + risk.trail_count}次，"
            f"组合回撤清仓{risk.halt_count}次"
        )
        self.write_log("未成交（按实盘规则撤单）：" + "，".join(f"{k}{v}次" for k, v in engine.rejects.items()))

    # ------------------------------------------------------------------
    # 结果读取
    # ------------------------------------------------------------------
    def get_statistics(self) -> dict:
        """获取统计指标"""
        return self.statistics

    def get_daily_df(self) -> Any:
        """获取逐日盈亏数据"""
        if not self.backtesting_engine:
            return None

        return getattr(self.backtesting_engine, "daily_df", None)

    def get_all_trades(self) -> list[TradeData]:
        """获取所有成交记录"""
        if not self.backtesting_engine:
            return []

        return self.backtesting_engine.get_all_trades()

    def export_report(self, output_dir: str, benchmark_symbol: str) -> dict:
        """
        导出详细回测报告（Excel 多工作表 + HTML 图表）

        每日/每月/每年收益、回撤区间、成交明细、逐笔盈亏、每日持仓、个股贡献、
        卖出原因、风控日志，见 backtest_report.py
        """
        if not self.backtesting_engine:
            return {}

        from backtest_report import build_report

        s: dict = self.last_setting
        params: dict = {
            "信号": s.get("signal_name", ""),
            "区间": f"{s['start']:%Y-%m-%d} ~ {s['end']:%Y-%m-%d}" if s.get("start") else "",
            "初始资金": s.get("capital", ""),
            "股票池": s.get("universe", ""),
            "排除板块": "、".join(b.value for b in s.get("exclude_boards", [])),
            **s.get("strategy_setting", {}),
        }
        try:
            return build_report(self.backtesting_engine, self.lab, output_dir,
                                title=s.get("signal_name", "backtest"), params=params,
                                benchmark=benchmark_symbol)
        except Exception:                                       # noqa: BLE001
            self.write_log(f"导出详细报告失败：\n{traceback.format_exc()}")
            return {}

    def export_charts(self, output_dir: str, benchmark_symbol: str) -> list[str]:
        """
        导出plotly图表

        vnpy.alpha的show_chart直接弹浏览器，这里把图表落盘成HTML，
        界面里点一下就能用浏览器打开看交互图。
        """
        if not self.backtesting_engine:
            return []

        import plotly.graph_objects as go       # type: ignore

        path: Path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)

        names: list[str] = ["backtesting_result", "performance_analysis"]
        saved: list[str] = []

        original = go.Figure.show

        def capture(fig, *args, **kwargs) -> None:
            index: int = len(saved)
            name: str = names[index] if index < len(names) else f"chart_{index + 1}"

            file_path: Path = path.joinpath(f"{name}.html")
            fig.write_html(str(file_path))
            saved.append(str(file_path))

        go.Figure.show = capture        # type: ignore[method-assign]

        try:
            self.backtesting_engine.show_chart()
            self.backtesting_engine.show_performance(benchmark_symbol=benchmark_symbol)
        except Exception:                                       # noqa: BLE001
            self.write_log(f"导出图表失败：\n{traceback.format_exc()}")
        finally:
            go.Figure.show = original   # type: ignore[method-assign]

        return saved

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------
    def write_log(self, msg: str) -> None:
        """输出日志到界面"""
        event: Event = Event(EVENT_ALPHA_LOG, msg)
        self.event_engine.put(event)
