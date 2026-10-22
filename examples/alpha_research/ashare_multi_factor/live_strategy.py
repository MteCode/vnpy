"""
A股多因子选股策略（实盘版）

与回测版 ashare_strategy.AShareMultiFactorStrategy 共用同一套调仓逻辑和风控，
区别只在运行环境：

    回测版  继承 vnpy.alpha.AlphaStrategy，配 vnpy.alpha 的回测引擎
    实盘版  继承 vnpy_portfoliostrategy.StrategyTemplate，配实盘引擎与网关

委托、成交、持仓、资金都走 vnpy 的事件引擎，因此在 VeighNa Trader 界面的
委托/成交/持仓/资金监控里能看到完整明细。

三处必须适配的差异
------------------
1. 价格口径
   回测喂的是后复权K线，一手金额要用另存的真实价换算；
   实盘拿到的行情本来就是真实价，不需要任何换算，下单量天然是整数。
   StrategyTemplate.set_target 也只接受 int。

2. 信号来源
   回测由引擎注入信号，实盘要自己从研究实验室读当日信号文件。
   信号由命令行脚本在收盘后生成，策略只负责读取。

3. 可用资金
   回测有 get_cash_available()，实盘要从网关推送的账户数据取。

交易时点
--------
日线策略不可能"按收盘价成交"——收盘时已经没法下单了。
实盘在 rebalance_time（默认14:50）用最新价计算并发出委托，
这十分钟的价差是日线策略无法回避的滑点来源，回测里对应的是
T日收盘发单、T+1开盘成交的那段跳空。
"""

import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from vnpy.trader.constant import Direction, Interval
from vnpy.trader.object import BarData, SubscribeRequest, TickData, TradeData
from vnpy.trader.utility import TRADER_DIR, floor_to

from vnpy_portfoliostrategy import StrategyTemplate

# 策略引擎是以 strategies.live_strategy 的形式导入本模块的，而vnpy只把
# TRADER_DIR 加进了sys.path、没加其下的strategies目录，因此同目录的
# risk_manager 和 download_common 用绝对导入会失败。引擎又会把导入异常
# 静默吞掉，表现为策略类压根不出现在列表里、没有任何报错。
# 这里显式把本文件所在目录加进sys.path。
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

from download_common import BOARD_LIMIT_PCT, MAIN_ST_10PCT_FROM, Board, get_board   # noqa: E402
from risk_manager import RiskManager                         # noqa: E402
from st_filter import is_st_name                             # noqa: E402


class AShareLiveStrategy(StrategyTemplate):
    """A股多因子选股策略（实盘）"""

    author = "ashare_multi_factor"

    # ---------------- 数据来源 ----------------
    lab_path: str = r"D:\WorkSpace\alpha_lab\ashare10y_v2"
    signal_name: str = "walkforward"

    # ---------------- 组合构建参数 ----------------
    top_k: int = 10
    n_drop: int = 2
    buffer_ratio: float = 1.5
    rebalance_days: int = 5
    min_days: int = 5
    max_weight: float = 0.15
    cash_ratio: float = 0.95

    # 策略只使用账户中不超过该金额的部分，0表示用全部资金。
    # 账户里有1000万但只想先拿10万跑策略时用这个，比压 max_weight 直观。
    max_capital: float = 0

    # ---------------- A股交易规则参数 ----------------
    min_volume: int = 100
    min_turnover: float = 5_000_000
    min_order_value: float = 10_000

    # ---------------- 风控参数 ----------------
    stop_loss: float = -0.15
    max_drawdown: float = -0.12
    reduce_drawdown: float = -0.08
    reduce_scale: float = 0.5
    cooldown_days: int = 10
    # 个股固定止盈：较成本上涨 take_profit 即卖出，0 为不启用。卖出后 reentry_days
    # 个交易日内不再买回——信号多半仍把它排在前面，不挡住下个调仓日又买回来，止盈等于没做。
    # 回测（2019-2022 选参、2023 起样本外确认）：止盈30% 在有/无组合风控下都提高收益与夏普
    take_profit: float = 0.0
    reentry_days: int = 10

    # ---------------- 交易参数 ----------------
    price_add: float = 0.02
    # 回测是T日收盘算信号、T+1开盘成交。实盘要对齐就必须在开盘后调仓：
    # 收盘后跑信号生产，次日开盘用当时的最新价下单。
    # 若改成尾盘调仓，手上只有前一交易日的信号，比回测晚近一整个交易日，
    # 对这种短周期反转因子损耗明显。
    rebalance_hour: int = 9
    rebalance_minute: int = 31

    # 卖单发出后，等它们成交再买。
    # 回测受引擎限制只能把买入推到次日（卖买同时撮合、无从得知卖成没成），
    # 实盘没有这个限制：A股卖出资金当日可用，卖完确认到账就能买。
    # 因此实盘不必白等一天，回测相应地偏保守。
    #
    # buy_wait_seconds   卖单最长等待时间。有卖单因跌停或停牌挂着不动时，
    #                    等够这么久就用已到账的现金先买，不整轮放弃。
    # cash_settle_seconds 卖单都成交后，再等账户资金刷新一轮。
    #                    vnpy_qmt 每7秒才查一次账户，成交回报是即时的但
    #                    可用资金是滞后的，立刻读会拿到卖出前的旧现金、
    #                    白白少买。宁可多等十几秒。
    buy_wait_seconds: int = 120
    cash_settle_seconds: int = 15

    # 启动时把 pos_data 对齐到券商实际持仓。
    # 引擎的 pos_data 只来自策略自己的存档文件和自己的成交回报，从不向
    # 网关核对。策略重启后若存档丢失或过期，它就对自己的持仓一无所知：
    # 不会止损、不会卖出、还会在已有仓位之上重复买入。
    # 只认领 vt_symbols 之内的持仓——这个账户里可能有与策略无关的仓位，
    # 全盘认领会把它们当成策略持仓卖掉。
    # 同一个账户上跑多个策略时必须设为0：券商持仓分不出是哪个策略的，
    # 开着的话每个策略都会把全部持仓认领成自己的。
    # 不一致的情况无论开关如何都会写日志。
    adopt_broker_pos: int = 1

    # 盘中启动时的预热。102只合约的行情是陆续推来的，第一个tick到达时
    # last_prices 只有一条，而 is_sellable / is_buyable 全靠它取价：
    # 此时调仓会卖不掉、只买到一两只，而且 last_rebalance_date 一置位
    # 当天就不再重试。所以等行情铺开到一定覆盖率再动手。
    # 覆盖率迟迟上不去（停牌股永远不推tick）则按 warmup_seconds 兜底放行。
    min_price_ratio: float = 0.8
    warmup_seconds: int = 30

    # 每天开盘前订阅信号排名前多少只（剔除ST后）。vnpy 常驻不重启，
    # 添加策略时固化的订阅池会随信号 churn 腐烂：实测冻结5个交易日后
    # 新 top-10 只剩7只在池内，24个交易日后只剩2只，策略会去买第50名。
    # 所以每个交易日第一个tick到来时按最新信号补订阅。
    pool_size: int = 100

    # 记账用的费率估计。QMT 的成交回报不带手续费，按券商常见费率估算：
    # 佣金双向万2.5、最低5元；印花税卖出万5；过户费双向十万分之一。
    # 和券商对账单会有几块钱的出入，用来区分策略收益足够。
    commission_rate: float = 0.00025
    min_commission: float = 5.0
    stamp_tax_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001

    # 调试用：启动后收到第一个tick就立刻调仓一次，不等调仓时点。
    # 上线跑实盘务必设回0，否则任何时间重启策略都会立即发单
    rebalance_now: int = 0

    parameters: list = [
        "lab_path", "signal_name",
        "top_k", "n_drop", "rebalance_days", "min_days",
        "max_weight", "cash_ratio", "max_capital", "min_order_value", "min_turnover",
        "stop_loss", "max_drawdown", "reduce_drawdown", "take_profit", "reentry_days",
        "price_add", "rebalance_hour", "rebalance_minute",
        "buy_wait_seconds", "cash_settle_seconds",
        "adopt_broker_pos", "min_price_ratio", "warmup_seconds", "pool_size", "commission_rate", "min_commission", "stamp_tax_rate",
        "transfer_fee_rate", "rebalance_now",
    ]
    variables: list = [
        "signal_date", "position_count", "risk_level", "drawdown",
        "pending_buy", "last_rebalance_trade_date",
        # 当天已执行过每日检查的日期，落盘。不落盘的话盘中重启 vnpy，
        # 重启后会按当时的价格再跑一遍止损、止盈、ST 检查
        "last_rebalance_date",
        # 止盈卖出后禁止买回的股票及剩余交易日数，落盘，重启不丢
        "tp_blocked",
        # 策略自己的账本。多个策略共用一个账户时，界面的资金和持仓表是
        # 账户级的、分不出策略；这几项按本策略自己的成交核算，组合策略
        # 窗口里每个策略一行。realized_pnl 与 total_fee 会落盘，重启不丢
        "total_pnl", "pnl_pct", "realized_pnl", "holding_pnl", "total_fee",
    ]

    def __init__(self, strategy_engine, strategy_name, vt_symbols, setting) -> None:
        """构造函数"""
        super().__init__(strategy_engine, strategy_name, vt_symbols, setting)

        self.holding_days: defaultdict = defaultdict(int)
        self.entry_prices: dict[str, float] = {}
        self.pre_closes: dict[str, float] = {}
        self.last_prices: dict[str, float] = {}

        self.exit_symbols: set[str] = set()

        self.signal_ranks: dict[str, int] = {}
        self.signal_date: str = ""
        self.last_rebalance_date: str = ""
        # 上一次真正调整组合的交易日，持久化。
        # 原先用内存里的 bar_count 计数，而 bar_count 不在 variables 里、
        # 不落盘，每天重启 vnpy 后归零，0 % rebalance_days == 0 恒成立，
        # 于是每天都调仓——回测的5天周期在实盘变成1天、换手率5倍。
        self.last_rebalance_trade_date: str = ""

        # 信号文件里的全部交易日，当交易日历用（每个交易日一行）
        self.signal_dates: list[str] = []

        # 待买入标志。调仓时先只发卖单，卖单成交、现金到账后同场再买，
        # 详见 rebalance 与 check_pending_buy 的说明
        self.pending_buy: bool = False
        self.sell_sent_at: datetime | None = None
        self.first_tick_at: datetime | None = None
        self.warmup_warned: bool = False
        self.skip_warned: str = ""

        # 当前交易日，以及每只股票最后一次收到tick的交易日。
        # vnpy 常驻运行，last_prices 里留着前几天的价格：拿它判断能不能
        # 买卖，会对今天停牌的股票报单。估值仍用它（停牌股按0估值会让
        # 组合回撤凭空放大、误触发减仓），交易判断只认今天的tick。
        self.current_day: str = ""
        self.tick_days: dict[str, str] = {}

        # 策略账本
        self.total_pnl: float = 0
        self.pnl_pct: float = 0
        self.realized_pnl: float = 0
        self.holding_pnl: float = 0
        self.total_fee: float = 0
        self.pnl_updated_at: datetime | None = None

        # 展示用变量
        self.position_count: int = 0
        self.risk_level: str = "normal"
        self.drawdown: float = 0

        # 止盈卖出后禁止买回：{代码: 剩余交易日数}，每个新交易日减 1
        self.tp_blocked: dict[str, int] = {}

        self.risk: RiskManager = RiskManager(
            stop_loss=self.stop_loss,
            max_drawdown=self.max_drawdown,
            reduce_drawdown=self.reduce_drawdown,
            reduce_scale=self.reduce_scale,
            cooldown_days=self.cooldown_days,
            take_profit=self.take_profit,
        )

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def on_init(self) -> None:
        """初始化"""
        self.write_log("策略初始化，开始加载信号")
        self.load_signal()
        self.write_log(f"初始化完成，信号日期 {self.signal_date}，共{len(self.signal_ranks)}只")

    def on_start(self) -> None:
        """启动"""
        self.write_log("策略启动")
        self.current_day = datetime.now().strftime("%Y-%m-%d")

        # 先补订阅再认领持仓：认领只处理订阅池内的合约，池外的持仓得先订进来
        self.refresh_pool()
        self.sync_broker_positions()

        # 盘后启动收不到行情，主动取一次价格，让界面上的账本马上有数
        self.fill_missing_prices()
        self.update_pnl()
        self.put_event()

    def on_stop(self) -> None:
        """停止"""
        self.write_log("策略停止")

    def sync_broker_positions(self) -> None:
        """
        把策略记录的持仓对齐到券商实际持仓

        pos_data 平时靠成交回报自增自减，并在停止时存盘。存档丢了、
        或者仓位是在策略之外建的（手工下单、通道测试），策略就看不见
        这些持仓：既不止损也不卖出，还会在已有仓位之上重复买入，
        实际占用资金远超 max_capital 的限额。

        只处理 vt_symbols 之内的合约。策略只能对订阅了行情的合约报单，
        而且账户里可能有与策略无关的持仓，全盘认领会把它们当成策略仓位
        卖掉。不在订阅池内的持仓只记一条日志提醒。
        """
        main_engine = getattr(self.strategy_engine, "main_engine", None)
        if not main_engine:
            return

        broker: dict[str, int] = {}
        costs: dict[str, float] = {}
        yesterday: dict[str, int] = {}

        for p in main_engine.get_all_positions():
            if p.direction == Direction.LONG and p.volume:
                broker[p.vt_symbol] = int(p.volume)
                costs[p.vt_symbol] = float(p.price or 0)
                yesterday[p.vt_symbol] = int(p.yd_volume or 0)

        if not broker:
            self.write_log("券商未推送任何持仓，按空仓启动")
            return

        universe: set[str] = set(self.vt_symbols)

        outside: dict[str, int] = {s: v for s, v in broker.items() if s not in universe}
        if outside:
            detail: str = "、".join(f"{s}×{v}" for s, v in sorted(outside.items()))
            self.write_log(
                f"账户里有{len(outside)}只不在订阅池内的持仓，策略不会碰它们："
                f"{detail}。若想让策略管理，把它们加进合约列表后重启策略。"
            )

        # 成本价不在落盘的变量里，重启后是空的。原先只在持仓"不一致"时才
        # 从券商认领成本价，一致时打一句日志就返回——结果重启后 entry_prices
        # 全空：check_stop_loss 拿不到成本价直接跳过（止损失效），持仓盈亏
        # 也算不出来。所以不论一致与否，先给本策略持有的票补齐成本价
        filled: list[str] = []
        for vt_symbol in universe:
            if self.pos_data.get(vt_symbol) and not self.entry_prices.get(vt_symbol):
                if costs.get(vt_symbol):
                    self.entry_prices[vt_symbol] = costs[vt_symbol]
                    filled.append(vt_symbol)
        if filled:
            self.write_log(f"从券商补齐 {len(filled)} 只持仓的成本价")

        mismatch: list[str] = []
        for vt_symbol in sorted(universe):
            actual: int = broker.get(vt_symbol, 0)
            recorded: int = self.pos_data.get(vt_symbol, 0)
            if actual != recorded:
                mismatch.append(f"{vt_symbol} 记录{recorded}→实际{actual}")

        if not mismatch:
            self.write_log("策略持仓与券商一致")
            return

        self.write_log(f"策略持仓与券商不一致（{len(mismatch)}只）：{'、'.join(mismatch)}")

        if not self.adopt_broker_pos:
            self.write_log("adopt_broker_pos=0，保留策略记录不做对齐")
            return

        for vt_symbol in universe:
            volume: int = broker.get(vt_symbol, 0)
            self.pos_data[vt_symbol] = volume

            if not volume:
                self.holding_days.pop(vt_symbol, None)
                self.entry_prices.pop(vt_symbol, None)
                continue

            # 成本价必须一起认领。entry_prices 缺失时 check_stop_loss 直接
            # 返回False，止损会静默失效——持仓在，保护没了。
            if costs.get(vt_symbol):
                self.entry_prices[vt_symbol] = costs[vt_symbol]

            # 持有天数决定能不能卖。defaultdict 默认给0，照搬就卖不出去。
            # 券商的昨仓数量是唯一可靠的依据：有昨仓说明已过T+1，可以卖；
            # 全是今仓则确实锁着，保持0。
            # 认领来的仓位不知道真实持有天数，按刚够 min_days 处理——
            # 强加一段最短持有期只会让策略管不了自己的仓位。
            self.holding_days[vt_symbol] = (
                max(self.min_days, 1) if yesterday.get(vt_symbol) else 0
            )

        locked: list[str] = [
            s for s in sorted(broker)
            if s in universe and not yesterday.get(s)
        ]
        if locked:
            self.write_log(f"以下持仓全是今仓，T+1未到不能卖：{'、'.join(locked)}")

        self.position_count = len(self.get_pos_symbols())
        self.write_log(f"已对齐到券商持仓，当前{self.position_count}只")
        self.put_event()

    # ------------------------------------------------------------------
    # 信号
    # ------------------------------------------------------------------
    def load_signal(self) -> None:
        """
        从研究实验室读取最新一期信号

        信号由命令行脚本在收盘后算好写盘，策略只负责读取。
        取文件里最新的那个日期，若该日期早于今天会在日志里提示，
        避免拿着过期信号交易而不自知。
        """
        import polars as pl

        file_path: Path = Path(self.lab_path) / "signal" / f"{self.signal_name}.parquet"

        if not file_path.exists():
            self.write_log(f"信号文件不存在：{file_path}")
            return

        df: pl.DataFrame = pl.read_parquet(file_path)
        if df.is_empty():
            self.write_log("信号文件为空")
            return

        last_dt = df["datetime"].max()
        self.signal_date = str(last_dt)[:10]

        latest: pl.DataFrame = df.filter(pl.col("datetime") == last_dt).sort(
            "signal", descending=True
        )

        self.signal_ranks = {s: i for i, s in enumerate(latest["vt_symbol"])}

        # 信号每个交易日一行，直接拿来当交易日历用于调仓周期计数
        self.signal_dates = sorted({str(d)[:10] for d in df["datetime"].unique()})

        self.warn_pool_drift()

        today: str = datetime.now().strftime("%Y-%m-%d")
        if self.signal_date < today:
            self.write_log(
                f"注意：信号日期为 {self.signal_date}，早于今天 {today}。"
                f"日线策略用昨收算信号是正常的，但若相差多个交易日，"
                f"说明收盘后的信号生产任务没有执行，此时下单等于用过期排名交易"
            )

    def refresh_pool(self) -> None:
        """
        把信号头部和全部持仓纳入订阅

        vnpy 常驻不重启，添加策略时固化的订阅池会随信号 churn 腐烂，
        而 execute_buy 只能对订阅了的合约报单。每个交易日开盘前按最新
        信号补订阅，订阅只增不减（取消订阅对一个常驻进程没有好处，
        持仓也必须一直订着才能卖）。
        """
        main_engine = getattr(self.strategy_engine, "main_engine", None)
        if not main_engine:
            return

        wanted: list[str] = []

        # 信号头部，剔除 ST：订进来也不会买，白占行情
        for vt_symbol in sorted(self.signal_ranks, key=lambda s: self.signal_ranks[s]):
            if len(wanted) >= self.pool_size:
                break
            if self.st_status(vt_symbol) is False:
                wanted.append(vt_symbol)

        # 自己的持仓必须订阅，否则报不出卖单
        wanted.extend(s for s, v in self.pos_data.items() if v)

        # 券商侧的持仓也带上，供 sync_broker_positions 认领。只在认领开着时做：
        # 同一个账户上跑多个策略时，这一步会让 B 把 A 的持仓认领成自己的，
        # 发现不在自己的信号里就卖掉。多策略共用账户必须把 adopt_broker_pos 关掉
        if self.adopt_broker_pos:
            wanted.extend(
                p.vt_symbol for p in main_engine.get_all_positions()
                if p.direction == Direction.LONG and p.volume
            )

        added: list[str] = [
            s for s in dict.fromkeys(wanted)
            if s not in self.vt_symbols and self.subscribe_symbol(s)
        ]
        if not added:
            return

        self.write_log(f"订阅池新增 {len(added)} 只，共 {len(self.vt_symbols)} 只")

        # 新订阅的合约要等行情到了才能交易，重新预热
        self.first_tick_at = datetime.now()
        self.warmup_warned = False

    def subscribe_symbol(self, vt_symbol: str) -> bool:
        """
        给运行中的策略加一个合约

        引擎只在初始化时按 vt_symbols 订阅并建立 合约->策略 的行情路由，
        运行中加合约要把这三件事自己做一遍。追加到 vt_symbols 的同一个
        列表对象上，引擎移除策略时也能按它把路由清干净。
        """
        main_engine = getattr(self.strategy_engine, "main_engine", None)
        route = getattr(self.strategy_engine, "symbol_strategy_map", None)
        if not main_engine or route is None:
            return False

        contract = main_engine.get_contract(vt_symbol)
        if not contract:
            return False

        req: SubscribeRequest = SubscribeRequest(symbol=contract.symbol, exchange=contract.exchange)
        main_engine.subscribe(req, contract.gateway_name)

        route[vt_symbol].append(self)
        self.vt_symbols.append(vt_symbol)

        return True

    def st_status(self, vt_symbol: str) -> bool | None:
        """
        当前是否为 ST（含 *ST、退市整理）

        取的是行情网关推来的证券简称，就是今天的状态。
        返回 None 表示查不到合约、无法确认——剔除 ST 是硬性条件，
        确认不了就当不能买。
        """
        main_engine = getattr(self.strategy_engine, "main_engine", None)
        if not main_engine:
            return None

        contract = main_engine.get_contract(vt_symbol)
        if not contract:
            return None

        return is_st_name(contract.name)

    def get_held_st(self) -> list[str]:
        """当前持仓中的 ST 股"""
        return [s for s in self.get_pos_symbols() if self.st_status(s) is True]

    def warn_pool_drift(self) -> None:
        """
        信号头部没被订阅池覆盖时告警

        订阅池是添加策略时固化在 portfolio_strategy_setting.json 里的，
        不会随信号更新。而信号每天重算，排名churn很快：实测订阅池冻结在
        2026-09-01 的 top-100，第5个交易日新 top-10 就只剩7只在池内，
        第24个交易日只剩2只——策略会去买第27/46/50/65/78名，而界面上
        稳定显示10只满仓，没有任何迹象。

        修的办法是启动 run_live.py 时刷新订阅池（它会按最新信号重写配置
        文件）。这里只负责让问题可见：界面一直开着不重启的话，刷新不会
        发生，必须有人看到这条日志。
        """
        if not self.vt_symbols or not self.signal_ranks:
            return

        pool: set[str] = set(self.vt_symbols)

        missing: list[str] = [
            s for s, r in sorted(self.signal_ranks.items(), key=lambda kv: kv[1])
            if r < self.top_k and s not in pool
        ]
        if not missing:
            return

        self.write_log(
            f"信号前{self.top_k}名有{len(missing)}只不在订阅池内、买不进去："
            f"{'、'.join(missing)}。订阅池是添加策略时固化的、不随信号更新，"
            f"重启 run_live.py 会按最新信号刷新它"
        )

    # ------------------------------------------------------------------
    # 行情回调
    # ------------------------------------------------------------------
    def on_tick(self, tick: TickData) -> None:
        """Tick回调"""
        if self.first_tick_at is None:
            self.first_tick_at = datetime.now()

        day: str = tick.datetime.strftime("%Y-%m-%d")

        # 只认往前走的日期：订阅时偶尔会补推一笔前一天的快照
        if day > self.current_day:
            self.on_new_day(day)

        if tick.last_price:
            self.last_prices[tick.vt_symbol] = tick.last_price
            self.tick_days[tick.vt_symbol] = day

        if tick.pre_close:
            self.pre_closes[tick.vt_symbol] = tick.pre_close

        # 持仓盈亏随行情变，每10秒刷新一次界面上的账本，逐tick算没必要
        now: datetime = datetime.now()
        if not self.pnl_updated_at or (now - self.pnl_updated_at).total_seconds() >= 10:
            self.pnl_updated_at = now
            self.update_pnl()
            self.put_event()

        # 日线策略不等收盘，到点用最新价调仓
        self.check_rebalance_time(tick.datetime)

        # 卖单成交后同场买入
        self.check_pending_buy()

    def on_bars(self, bars: dict[str, BarData]) -> None:
        """
        不使用

        原先这里由 PortfolioBarGenerator 驱动，以为是日线回调，在里面更新
        昨收和持仓天数。实际上它的第一个参数是**分钟线**回调，每分钟触发：
        昨收被覆盖成上一分钟的收盘价（涨跌停判断全错），持仓天数每分钟+1
        （5分钟就满足"最短持有5天"），调仓计数也按分钟累加。
        日级别的事改由 on_new_day 在每个交易日第一个tick时做一次。
        """

    def on_new_day(self, day: str) -> None:
        """
        每个交易日第一个tick到来时执行一次

        vnpy 常驻运行，日级别的状态得靠日期翻转来推进，不能靠重启。
        """
        # 前一个交易日收盘后的账本落一行，形成本策略自己的净值曲线
        if self.current_day:
            self.update_pnl()
            self.append_ledger("daily", {
                "date": self.current_day,
                "total_pnl": round(self.total_pnl, 2),
                "pnl_pct": self.pnl_pct,
                "realized_pnl": round(self.realized_pnl, 2),
                "holding_pnl": round(self.holding_pnl, 2),
                "total_fee": round(self.total_fee, 2),
                "positions": len(self.get_pos_symbols()),
            })

        # 持仓天数是"交易日"天数。启动当天由 sync_broker_positions 按昨仓
        # 设好，不在这里加
        if self.current_day:
            for vt_symbol, pos in self.pos_data.items():
                if pos:
                    self.holding_days[vt_symbol] += 1

            # 止盈后的禁止买回按交易日倒数。vnpy 没运行的日子不会减，只会挡得更久
            self.tp_blocked = {s: n - 1 for s, n in self.tp_blocked.items() if n > 1}

        self.current_day = day
        self.write_log(f"新交易日 {day}")

        # 每天重新预热：新订阅的合约要等它们的行情到了再调仓
        self.first_tick_at = datetime.now()
        self.warmup_warned = False

        # 读入前一晚生产的信号，按它补订阅
        self.load_signal()
        self.refresh_pool()

    def check_rebalance_time(self, dt: datetime) -> None:
        """到达调仓时刻时执行一次调仓"""
        if not self.trading:
            return

        today: str = dt.strftime("%Y-%m-%d")
        if self.last_rebalance_date == today:
            return

        # rebalance_now 为调试开关，置1时不等调仓时点，收到行情就调一次
        if not self.rebalance_now:
            if (dt.hour, dt.minute) < (self.rebalance_hour, self.rebalance_minute):
                return

        if not self.is_warmed_up():
            return

        self.load_signal()

        # 只有真的调成了才记下日期。资金推送每7秒一次，启动后第一个tick时
        # 账户数据可能还是空的，run_strategy 会直接返回——那就下个tick再试，
        # 而不是记成"今天已调过"然后整天不动。
        if self.run_strategy():
            self.last_rebalance_date = today

    def warn_once(self, key: str, message: str) -> None:
        """同一个原因只写一次日志，避免逐tick刷屏"""
        if self.skip_warned == key:
            return

        self.skip_warned = key
        self.write_log(message)

    def is_warmed_up(self) -> bool:
        """行情是否已铺开到足以调仓"""
        if self.first_tick_at is None:
            return False

        if not self.vt_symbols:
            return False

        covered: float = len(self.last_prices) / len(self.vt_symbols)
        if covered >= self.min_price_ratio:
            return True

        waited: float = (datetime.now() - self.first_tick_at).total_seconds()
        if waited < self.warmup_seconds:
            return False

        if not self.warmup_warned:
            self.warmup_warned = True
            self.write_log(
                f"预热{self.warmup_seconds}秒后行情覆盖率仅{covered:.0%}"
                f"（{len(self.last_prices)}/{len(self.vt_symbols)}），"
                f"按现有价格调仓，取不到价的合约会被跳过"
            )

        return True

    def check_pending_buy(self) -> None:
        """
        卖单处理完后执行买入

        没有活动委托说明卖单都已成交或撤销，现金是确定的，再等
        cash_settle_seconds 让网关把可用资金刷新过来就可以买。
        若有卖单因跌停或停牌挂着不动，等够 buy_wait_seconds 就用已到账的
        现金先买——反正只动用实际到账的钱，不会透支。

        等待时长用本机时钟而不是行情时间戳：tick.datetime 带时区，
        和 datetime.now() 相减会直接抛 TypeError。
        """
        if not self.trading or not self.pending_buy:
            return

        waited: float = (
            (datetime.now() - self.sell_sent_at).total_seconds()
            if self.sell_sent_at else self.buy_wait_seconds
        )

        if self.active_orderids:
            if waited < self.buy_wait_seconds:
                return

            self.write_log(f"仍有{len(self.active_orderids)}笔卖单未成交，用已到账资金先买")
        elif waited < self.cash_settle_seconds:
            # 卖单都处理完了，但账户资金可能还没刷新，再等一轮
            return

        portfolio_value: float = self.get_trading_capital()
        if portfolio_value <= 0:
            return

        self.execute_buy(portfolio_value)
        self.rebalance_portfolio_with_prices()
        self.put_event()

    # ------------------------------------------------------------------
    # 主逻辑
    # ------------------------------------------------------------------
    def run_strategy(self) -> bool:
        """
        执行一次完整的调仓与风控

        Returns
        -------
        bool
            是否真的调成了。返回False时调用方不会记下调仓日期，
            下个tick还会再试一次。
        """
        # 这两个分支每个tick都会走到，盘中一秒能来几十个tick，
        # 不去重会把日志刷爆。同一个原因只记一次。
        if not self.signal_ranks:
            self.warn_once("signal", "没有可用信号，等下一个tick重试")
            return False

        portfolio_value: float = self.get_trading_capital()
        if portfolio_value <= 0:
            self.warn_once("asset", "取不到账户资产，等下一个tick重试")
            return False

        self.skip_warned = ""

        self.risk.update(portfolio_value)
        self.risk_level = self.risk.level.value
        self.drawdown = round(self.risk.drawdown * 100, 2)

        self.sync_targets()

        if self.risk.should_liquidate():
            self.write_log(f"组合风控触发清仓：{self.risk.describe()}")
            self.exit_symbols.update(self.get_pos_symbols())
        else:
            # 剔除 ST 是硬性条件。持仓里一旦有 ST（新戴帽、或者剔除规则
            # 上线前买进来的），当天就调仓：卖掉 ST、按信号补齐，不等周期
            held_st: list[str] = self.get_held_st()
            if held_st:
                self.write_log(f"持仓中有 ST：{'、'.join(held_st)}，今日调仓剔除")

            if self.should_rebalance() or not self.get_pos_symbols() or held_st:
                self.rebalance(portfolio_value)

            self.check_stop_loss()
            self.check_take_profit()

        self.apply_exits()

        self.position_count = len(self.get_pos_symbols())
        self.rebalance_portfolio_with_prices()
        self.put_event()

        return True

    def should_rebalance(self) -> bool:
        """
        是否到了调仓周期

        用交易日历计数，不用内存计数器：计数器不落盘，每天重启后归零，
        会退化成每天调仓。信号文件每个交易日一行，就是一份现成的日历。

        信号覆盖到上一个交易日（今天不在里面），所以"晚于上次调仓日的
        交易日数 + 今天"就是已经过去的交易日数。
        """
        if not self.last_rebalance_trade_date:
            return True

        if not self.signal_dates:
            return False

        later: int = sum(1 for d in self.signal_dates if d > self.last_rebalance_trade_date)

        return later + 1 >= self.rebalance_days

    def rebalance(self, portfolio_value: float) -> None:
        """按信号排名调整组合"""
        pos_symbols: list[str] = self.get_pos_symbols()

        # 卖出：已不在信号池的，以及排名跌出缓冲区的
        sell_symbols: set[str] = {s for s in pos_symbols if s not in self.signal_ranks}

        buffer_size: int = int(self.top_k * self.buffer_ratio)
        outside: list[str] = [
            s for s in pos_symbols
            if s in self.signal_ranks and self.signal_ranks[s] >= buffer_size
        ]
        outside.sort(key=lambda s: self.signal_ranks[s], reverse=True)
        sell_symbols.update(outside[: self.n_drop])

        # ST 无条件卖出，不占 n_drop 的名额，也不受最短持有期约束（只受T+1）。
        # 信号本应已剔除 ST，这里不依赖它：信号是前一晚生产的，戴帽可能就
        # 发生在今天
        held_st: set[str] = set(self.get_held_st())
        sell_symbols.update(held_st)

        # ST 跌停时卖不出去，留着明天再试——持有 ST 会让明天继续触发调仓
        sell_symbols = {
            s for s in sell_symbols if self.is_sellable(s, hard_exit=s in held_st)
        }

        # 先只发卖单。卖买同时发出时，下买单那一刻还不知道卖成没成，
        # 卖单因跌停或停牌未成交就会透支——回测实测20万本金下有21个交易日
        # 现金为负、最低-15,564元。买入交给 check_pending_buy，
        # 等卖单成交、现金到账后同场执行。
        for vt_symbol in sell_symbols:
            self.set_target(vt_symbol, 0)

        self.pending_buy = True
        self.sell_sent_at = datetime.now()
        self.last_rebalance_trade_date = datetime.now().strftime("%Y-%m-%d")

        # 立刻落盘。策略状态平时只在点「停止」时才保存，界面被直接关掉
        # 就丢了，下次启动 last_rebalance_trade_date 为空又会立即调仓。
        self.sync_data()

        # 没有卖单要等就直接买，不必空转一轮
        if not sell_symbols:
            self.execute_buy(portfolio_value)

    def execute_buy(self, portfolio_value: float) -> None:
        """用实际到账的现金补仓，由 check_pending_buy 在卖单成交后调用"""
        self.pending_buy = False

        if not self.risk.can_open():
            return

        target_count, target_value = self.calculate_position_plan(portfolio_value)

        buy_quantity: int = target_count - len(self.get_pos_symbols())
        if buy_quantity <= 0:
            return

        # 只动用已经到账的现金，不预支未成交的卖出收入
        available: float = self.get_available_cash()

        bought: int = 0
        unsubscribed: int = 0
        st_skipped: int = 0
        for vt_symbol in sorted(self.signal_ranks, key=lambda s: self.signal_ranks[s]):
            if bought >= buy_quantity:
                break

            if self.get_pos(vt_symbol):
                continue

            # 止盈卖出后的禁止买回期
            if self.tp_blocked.get(vt_symbol, 0) > 0:
                continue

            # 不在订阅池里就报不出单。信号是全市场4586只的排名，而订阅池
            # 是添加策略时固化的一百来只，池子越旧跳过的越多——必须计数，
            # 否则组合悄悄换成池里的次优名单也看不出来。
            if vt_symbol not in self.vt_symbols:
                unsubscribed += 1
                continue

            # 硬性条件：不买 ST。查不到简称（None）也不买
            if self.st_status(vt_symbol) is not False:
                st_skipped += 1
                continue

            if not self.is_buyable(vt_symbol, min(target_value, available)):
                continue

            price: float = self.get_last_price(vt_symbol)
            volume: int = int(floor_to(min(target_value, available) / price, self.min_volume))

            if volume < self.min_volume or price * volume < self.min_order_value:
                continue

            self.set_target(vt_symbol, volume)
            available -= price * volume * 1.0005
            bought += 1

        if bought < buy_quantity:
            self.write_log(
                f"计划买入{buy_quantity}只，实际只报出{bought}只"
                f"（{unsubscribed}只排名更高但不在订阅池内被跳过）"
            )

        if st_skipped:
            self.write_log(
                f"跳过 {st_skipped} 只排名靠前的 ST 股。信号生产应当已剔除 ST，"
                f"出现这条说明当天有新戴帽，或者信号不是按剔除规则生产的"
            )

    def calculate_position_plan(self, portfolio_value: float) -> tuple[int, float]:
        """
        计算目标持仓数与单票金额

        持仓数由资金规模反推：每笔委托不低于 min_order_value，
        否则券商的最低佣金会把实际费率推高到名义费率的数倍。
        风控降仓体现为持仓数减少，而不是缩小每笔金额。
        """
        budget: float = portfolio_value * self.cash_ratio

        max_positions: int = int(budget / self.min_order_value) if self.min_order_value else self.top_k
        base_count: int = max(1, min(self.top_k, max_positions))

        target_value: float = budget / base_count
        capped: float = portfolio_value * self.max_weight
        if capped >= self.min_order_value:
            target_value = min(target_value, capped)

        scale: float = self.risk.get_position_scale()
        return max(0, int(base_count * scale)), target_value

    # ------------------------------------------------------------------
    # 风控
    # ------------------------------------------------------------------
    def check_stop_loss(self) -> None:
        """个股止损"""
        for vt_symbol in self.get_pos_symbols():
            if vt_symbol in self.exit_symbols:
                continue

            price: float = self.get_last_price(vt_symbol)
            entry: float = self.entry_prices.get(vt_symbol, 0)

            if not self.risk.check_stop_loss(price, entry):
                continue

            self.exit_symbols.add(vt_symbol)
            self.write_log(
                f"触发止损 {vt_symbol} 成本{entry:.2f} 现价{price:.2f} "
                f"浮亏{price / entry - 1:.2%}"
            )

    def check_take_profit(self) -> None:
        """个股固定止盈：较成本上涨 take_profit 即卖出，并在 reentry_days 个交易日内禁止买回"""
        if not self.take_profit:
            return

        for vt_symbol in self.get_pos_symbols():
            if vt_symbol in self.exit_symbols:
                continue

            price: float = self.get_last_price(vt_symbol)
            entry: float = self.entry_prices.get(vt_symbol, 0)

            reason: str = self.risk.check_take_profit(price, entry, price)
            if not reason:
                continue

            self.exit_symbols.add(vt_symbol)
            self.tp_blocked[vt_symbol] = self.reentry_days
            self.write_log(
                f"触发{reason} {vt_symbol} 成本{entry:.2f} 现价{price:.2f} "
                f"浮盈{price / entry - 1:.2%}，{self.reentry_days} 个交易日内不再买回"
            )

    def apply_exits(self) -> None:
        """把待清仓意图落实到目标仓位，跌停与停牌时保留意图次日重试"""
        for vt_symbol in list(self.exit_symbols):
            if not self.get_pos(vt_symbol):
                self.exit_symbols.discard(vt_symbol)
                continue

            if self.holding_days[vt_symbol] < 1:
                continue

            if self.is_limit_down(vt_symbol) or not self.get_last_price(vt_symbol):
                continue

            self.set_target(vt_symbol, 0)

    # ------------------------------------------------------------------
    # A股交易规则
    # ------------------------------------------------------------------
    def get_limit_pct(self, vt_symbol: str) -> float:
        """
        涨跌幅限制比例

        主板 ST 在 2026-07-06 之前是 5%，按板块取的 10% 会把跌停的 ST 判成可卖：
        卖单挂在跌停价上排队不成交。自 2026-07-06 起主板 ST 改为 10%，此后再按
        5% 判，-5% 就会被当成跌停而不卖。创业板 ST 与普通股一样是 20%。
        与 BOARD_LIMIT_PCT 一样略低于名义值，给交易所的价格取整留余量。
        """
        board: Board = get_board(vt_symbol)

        day: date = (datetime.strptime(self.current_day, "%Y-%m-%d").date()
                     if self.current_day else datetime.now().date())
        if (board in (Board.SSE_MAIN, Board.SZSE_MAIN) and day < MAIN_ST_10PCT_FROM
                and self.st_status(vt_symbol)):
            return 0.048

        return BOARD_LIMIT_PCT[board]

    def is_limit_up(self, vt_symbol: str) -> bool:
        """是否涨停"""
        pre_close: float = self.pre_closes.get(vt_symbol, 0)
        price: float = self.get_last_price(vt_symbol)
        if not pre_close or not price:
            return False
        return price >= pre_close * (1 + self.get_limit_pct(vt_symbol))

    def is_limit_down(self, vt_symbol: str) -> bool:
        """是否跌停"""
        pre_close: float = self.pre_closes.get(vt_symbol, 0)
        price: float = self.get_last_price(vt_symbol)
        if not pre_close or not price:
            return False
        return price <= pre_close * (1 - self.get_limit_pct(vt_symbol))

    def has_fresh_price(self, vt_symbol: str) -> bool:
        """今天是否收到过这只股票的tick。停牌股不会有"""
        return self.tick_days.get(vt_symbol) == self.current_day

    def is_buyable(self, vt_symbol: str, budget: float) -> bool:
        """是否可买"""
        if not self.has_fresh_price(vt_symbol):
            return False

        price: float = self.get_last_price(vt_symbol)
        if not price:
            return False

        if self.is_limit_up(vt_symbol):
            return False

        # 买得起：一手的金额不能超过单票预算
        return not (budget and price * self.min_volume > budget)

    def is_sellable(self, vt_symbol: str, hard_exit: bool = False) -> bool:
        """
        是否可卖，含T+1与最短持有期

        hard_exit 为 True 时只受 T+1 约束、不受最短持有期约束，和止损一样。
        最短持有期是策略的偏好（少折腾），剔除 ST 是硬性条件，硬性条件优先：
        2026-10-14 买进的7只 ST，按 min_days=5 要拿到 10/20 才能卖。
        """
        if not self.has_fresh_price(vt_symbol):
            return False

        if self.is_limit_down(vt_symbol):
            return False

        min_days: int = 1 if hard_exit else max(self.min_days, 1)

        return self.holding_days[vt_symbol] >= min_days

    # ------------------------------------------------------------------
    # 成交回调
    # ------------------------------------------------------------------
    def update_trade(self, trade: TradeData) -> None:
        """
        成交推送入口

        组合策略引擎收到成交只调 update_trade（更新 pos_data），从来不调
        on_trade。原先所有成交后的处理都写在 on_trade 里，实盘一次都没执行过：
        新买入的票不记成本价，check_stop_loss 拿不到成本价直接跳过——
        策略自己买的票没有止损。
        """
        super().update_trade(trade)
        self.on_trade(trade)

    def on_trade(self, trade: TradeData) -> None:
        """成交回调，由 update_trade 在 pos_data 更新之后调用"""
        self.book_trade(trade)

        if trade.direction == Direction.LONG:
            old_pos: float = self.get_pos(trade.vt_symbol) - trade.volume
            old_price: float = self.entry_prices.get(trade.vt_symbol, 0)
            new_pos: float = old_pos + trade.volume

            if new_pos > 0:
                self.entry_prices[trade.vt_symbol] = (
                    old_price * old_pos + trade.price * trade.volume
                ) / new_pos

            self.holding_days[trade.vt_symbol] = 0
        elif not self.get_pos(trade.vt_symbol):
            self.holding_days.pop(trade.vt_symbol, None)
            self.entry_prices.pop(trade.vt_symbol, None)
            self.exit_symbols.discard(trade.vt_symbol)

        self.put_event()

    # ------------------------------------------------------------------
    # 账户与价格
    # ------------------------------------------------------------------
    def calculate_fee(self, trade: TradeData) -> float:
        """按费率估算一笔成交的费用"""
        amount: float = trade.price * trade.volume

        fee: float = max(amount * self.commission_rate, self.min_commission)
        fee += amount * self.transfer_fee_rate

        if trade.direction == Direction.SHORT:
            fee += amount * self.stamp_tax_rate

        return fee

    def book_trade(self, trade: TradeData) -> None:
        """
        把一笔成交记进本策略的账本

        必须在 on_trade 更新成本价之前调用：卖出的已实现盈亏要用卖出前的
        持仓成本。
        """
        fee: float = self.calculate_fee(trade)
        self.total_fee += fee

        realized: float = 0
        if trade.direction == Direction.SHORT:
            cost: float = self.entry_prices.get(trade.vt_symbol, 0)
            if cost:
                realized = (trade.price - cost) * trade.volume
                self.realized_pnl += realized
            else:
                self.write_log(f"{trade.vt_symbol} 卖出时没有成本价，这笔已实现盈亏无法计入")

        self.append_ledger("trades", {
            "datetime": trade.datetime.strftime("%Y-%m-%d %H:%M:%S") if trade.datetime else "",
            "vt_symbol": trade.vt_symbol,
            "direction": "买" if trade.direction == Direction.LONG else "卖",
            "price": trade.price,
            "volume": trade.volume,
            "amount": round(trade.price * trade.volume, 2),
            "fee": round(fee, 2),
            "realized_pnl": round(realized, 2),
            "vt_tradeid": trade.vt_tradeid,
        })

        self.update_pnl()

        # 已实现盈亏和累计费用只能靠逐笔累加，丢了就找不回来，每笔成交都落盘
        self.sync_data()

    def fill_missing_prices(self) -> None:
        """
        给没有价格的持仓主动取一次最新快照

        行情是订阅推送的，收盘后不再推。盘后启动的策略一笔行情都收不到，
        持仓盈亏没有价格可算，界面上一排0。这里向 miniQMT 要一次快照，
        只用于估值：不写 tick_days，所以不会被当成"今天有行情、可以交易"。
        """
        missing: list[str] = [
            s for s, v in self.pos_data.items() if v and not self.last_prices.get(s)
        ]
        if not missing:
            return

        try:
            from xtquant import xtdata                         # type: ignore

            suffix: dict[str, str] = {"SSE": "SH", "SZSE": "SZ"}
            codes: dict[str, str] = {
                f"{s.split('.')[0]}.{suffix.get(s.split('.')[1], s.split('.')[1])}": s
                for s in missing
            }

            ticks: dict = xtdata.get_full_tick(list(codes)) or {}
        except Exception as e:                                 # noqa: BLE001
            self.write_log(f"取行情快照失败，持仓盈亏暂时算不出：{e}")
            return

        for code, vt_symbol in codes.items():
            price: float = float((ticks.get(code) or {}).get("lastPrice") or 0)
            if price:
                self.last_prices[vt_symbol] = price

    def update_pnl(self) -> None:
        """
        刷新账本

        收益率的分母是 max_capital——它就是分给这个策略的资金。
        没设上限时退回当前组合市值，此时收益率只有参考意义。
        """
        self.holding_pnl = sum(
            (self.get_last_price(s) - self.entry_prices[s]) * pos
            for s, pos in self.pos_data.items()
            if pos and self.entry_prices.get(s) and self.get_last_price(s)
        )
        self.total_pnl = round(self.realized_pnl + self.holding_pnl - self.total_fee, 2)

        base: float = self.max_capital or self.get_holding_value() or 0
        self.pnl_pct = round(self.total_pnl / base * 100, 2) if base else 0

        self.holding_pnl = round(self.holding_pnl, 2)

    def append_ledger(self, kind: str, row: dict) -> None:
        """
        追加一行到本策略的账本文件

        <TRADER_DIR>/strategy_ledger/<策略名>_<kind>.csv，每个策略一份，
        多个策略共用账户时按文件就能分开复盘。写失败不能影响交易。
        """
        import csv

        try:
            folder: Path = Path(TRADER_DIR) / "strategy_ledger"
            folder.mkdir(parents=True, exist_ok=True)

            path: Path = folder / f"{self.strategy_name}_{kind}.csv"
            is_new: bool = not path.exists()

            with path.open("a", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if is_new:
                    writer.writeheader()
                writer.writerow(row)
        except Exception as e:                                 # noqa: BLE001
            self.write_log(f"账本写入失败：{e}")

    def get_available_cash(self) -> float:
        """从网关推送的账户数据取可用资金"""
        main_engine = getattr(self.strategy_engine, "main_engine", None)
        if not main_engine:
            return 0

        accounts = main_engine.get_all_accounts()
        return sum(a.available for a in accounts) if accounts else 0

    def get_holding_value(self) -> float:
        """持仓市值，按最新价计算"""
        return sum(
            self.get_last_price(s) * pos
            for s, pos in self.pos_data.items() if pos
        )

    def get_portfolio_value(self) -> float:
        """账户总资产"""
        return self.get_available_cash() + self.get_holding_value()

    def get_trading_capital(self) -> float:
        """
        策略可动用的资金基数，受 max_capital 限制

        仓位大小和回撤都按这个基数算。必须走这个函数，不能直接用
        get_portfolio_value：模拟账户有1004万而上限是20万，少设一次限
        就会按整个账户开仓，单票目标金额从1.9万变成95万。
        """
        value: float = self.get_portfolio_value()

        if self.max_capital:
            value = min(value, self.max_capital)

        return value

    def get_last_price(self, vt_symbol: str) -> float:
        """最新价"""
        return self.last_prices.get(vt_symbol, 0)

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------
    def get_pos_symbols(self) -> list[str]:
        """当前持仓代码"""
        return [s for s, pos in self.pos_data.items() if pos > 0]

    def sync_targets(self) -> None:
        """目标仓位同步为实际持仓，避免历史目标残留"""
        for vt_symbol in list(self.target_data.keys()):
            self.set_target(vt_symbol, self.get_pos(vt_symbol))

        for vt_symbol in self.get_pos_symbols():
            self.set_target(vt_symbol, self.get_pos(vt_symbol))

    def calculate_price(self, vt_symbol: str, direction: Direction, reference: float) -> float:
        """调仓委托价，买入上浮、卖出下浮，提高成交概率"""
        if direction == Direction.LONG:
            return reference * (1 + self.price_add)
        return reference * (1 - self.price_add)

    def rebalance_portfolio_with_prices(self) -> None:
        """
        用最新价执行调仓

        StrategyTemplate.rebalance_portfolio 需要一份K线字典作为参考价，
        实盘这里用最新价构造，只取有行情的合约，与回测一致。
        """
        bars: dict[str, BarData] = {}
        now: datetime = datetime.now()

        for vt_symbol in set(list(self.target_data.keys()) + self.get_pos_symbols()):
            price: float = self.get_last_price(vt_symbol)
            if not price:
                continue

            symbol, exchange_str = vt_symbol.split(".")
            from vnpy.trader.constant import Exchange

            bars[vt_symbol] = BarData(
                symbol=symbol, exchange=Exchange(exchange_str), datetime=now,
                interval=Interval.DAILY,
                open_price=price, high_price=price, low_price=price, close_price=price,
                gateway_name="LIVE",
            )

        if bars:
            self.rebalance_portfolio(bars)
