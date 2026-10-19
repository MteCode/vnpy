"""
Alpha回测界面

左侧配置参数、右上看统计指标、右下看资金曲线和回撤，底部是日志。
回测跑在后台线程里，界面不会卡死。
"""

from datetime import datetime
from pathlib import Path

import pyqtgraph as pg          # type: ignore

from vnpy.event import Event, EventEngine
from vnpy.trader.engine import MainEngine
from vnpy.trader.ui import QtCore, QtWidgets

from ..engine import (
    APP_NAME,
    EVENT_ALPHA_FINISHED,
    EVENT_ALPHA_LOG,
    AlphaBacktesterEngine,
)

import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from download_common import BOARD_ALIASES, Board      # noqa: E402


class AlphaBacktesterManager(QtWidgets.QWidget):
    """Alpha策略回测管理组件"""

    signal_log = QtCore.Signal(Event)
    signal_finished = QtCore.Signal(Event)

    def __init__(self, main_engine: MainEngine, event_engine: EventEngine) -> None:
        """构造函数"""
        super().__init__()

        self.main_engine: MainEngine = main_engine
        self.event_engine: EventEngine = event_engine

        engine = main_engine.get_engine(APP_NAME)
        self.backtester_engine: AlphaBacktesterEngine = engine       # type: ignore[assignment]

        self.init_ui()
        self.register_event()
        self.restore_setting()

    # ------------------------------------------------------------------
    # 界面构建
    # ------------------------------------------------------------------
    def init_ui(self) -> None:
        """初始化界面"""
        self.setWindowTitle("Alpha多因子回测")

        left_panel: QtWidgets.QWidget = self.create_setting_panel()
        right_panel: QtWidgets.QWidget = self.create_result_panel()

        splitter: QtWidgets.QSplitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([440, 1060])

        layout: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        layout.addWidget(splitter)
        self.setLayout(layout)

        self.resize(1400, 900)

    def create_setting_panel(self) -> QtWidgets.QWidget:
        """创建左侧参数面板"""
        # 研究实验室目录
        self.lab_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit("./lab/ashare")

        browse_button: QtWidgets.QPushButton = QtWidgets.QPushButton("浏览")
        browse_button.clicked.connect(self.browse_lab)
        browse_button.setFixedWidth(56)

        load_button: QtWidgets.QPushButton = QtWidgets.QPushButton("加载")
        load_button.clicked.connect(self.load_lab)
        load_button.setFixedWidth(56)

        lab_layout: QtWidgets.QHBoxLayout = QtWidgets.QHBoxLayout()
        lab_layout.addWidget(self.lab_line)
        lab_layout.addWidget(browse_button)
        lab_layout.addWidget(load_button)

        # 信号与股票池
        self.signal_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.universe_combo: QtWidgets.QComboBox = QtWidgets.QComboBox()
        self.benchmark_line: QtWidgets.QLineEdit = QtWidgets.QLineEdit("000300.SSE")

        # 回测区间
        self.start_date: QtWidgets.QDateEdit = QtWidgets.QDateEdit(QtCore.QDate(2024, 1, 1))
        self.start_date.setCalendarPopup(True)

        self.end_date: QtWidgets.QDateEdit = QtWidgets.QDateEdit(QtCore.QDate.currentDate())
        self.end_date.setCalendarPopup(True)

        # 资金与组合参数
        self.capital_spin: QtWidgets.QDoubleSpinBox = self.create_double_spin(
            1000, 1e9, 100_000, step=10_000, decimals=0
        )
        self.top_k_spin: QtWidgets.QSpinBox = self.create_int_spin(1, 500, 10)
        self.n_drop_spin: QtWidgets.QSpinBox = self.create_int_spin(1, 100, 2)
        self.rebalance_spin: QtWidgets.QSpinBox = self.create_int_spin(1, 60, 5)
        self.min_days_spin: QtWidgets.QSpinBox = self.create_int_spin(1, 60, 5)
        self.min_order_spin: QtWidgets.QDoubleSpinBox = self.create_double_spin(
            0, 1e7, 10_000, step=1000, decimals=0
        )

        # 风控参数
        self.stop_loss_spin: QtWidgets.QDoubleSpinBox = self.create_double_spin(
            -0.99, 0, -0.15, step=0.01, decimals=2
        )
        # 组合清仓线、减仓线填 -1.00（-100%）即关闭组合风控
        self.max_dd_spin: QtWidgets.QDoubleSpinBox = self.create_double_spin(
            -1.0, 0, -0.12, step=0.01, decimals=2
        )
        self.reduce_dd_spin: QtWidgets.QDoubleSpinBox = self.create_double_spin(
            -1.0, 0, -0.08, step=0.01, decimals=2
        )
        # 个股止盈：0 为不启用；止盈卖出后多少个交易日内不再买回
        self.take_profit_spin: QtWidgets.QDoubleSpinBox = self.create_double_spin(
            0, 5, 0, step=0.05, decimals=2
        )
        self.reentry_spin: QtWidgets.QSpinBox = self.create_int_spin(0, 120, 10)

        # 排除板块
        # 用网格排布而不是单行：五个中文板块名挤在一行会超出面板宽度被截断
        self.board_checks: dict[str, QtWidgets.QCheckBox] = {}

        board_layout: QtWidgets.QGridLayout = QtWidgets.QGridLayout()
        board_layout.setContentsMargins(0, 0, 0, 0)

        for i, (alias, board) in enumerate(BOARD_ALIASES.items()):
            check: QtWidgets.QCheckBox = QtWidgets.QCheckBox(board.value)
            check.setChecked(board in {Board.STAR, Board.BSE})
            self.board_checks[alias] = check
            board_layout.addWidget(check, i // 2, i % 2)

        # 表单
        form: QtWidgets.QFormLayout = QtWidgets.QFormLayout()
        form.addRow("研究实验室", lab_layout)
        form.addRow("信号", self.signal_combo)
        form.addRow("股票池", self.universe_combo)
        form.addRow("基准指数", self.benchmark_line)
        form.addRow("开始日期", self.start_date)
        form.addRow("结束日期", self.end_date)
        form.addRow(self.create_separator("组合参数"))
        form.addRow("初始资金", self.capital_spin)
        form.addRow("持仓数量", self.top_k_spin)
        form.addRow("每期淘汰", self.n_drop_spin)
        form.addRow("调仓周期", self.rebalance_spin)
        form.addRow("最短持有", self.min_days_spin)
        form.addRow("最小委托金额", self.min_order_spin)
        form.addRow(self.create_separator("风控参数"))
        form.addRow("个股止损", self.stop_loss_spin)
        form.addRow("个股止盈(0=关)", self.take_profit_spin)
        form.addRow("止盈后不买回(天)", self.reentry_spin)
        form.addRow("组合清仓线(-1=关)", self.max_dd_spin)
        form.addRow("组合减仓线(-1=关)", self.reduce_dd_spin)
        form.addRow(self.create_separator("排除板块"))
        form.addRow(board_layout)

        # 按钮
        self.run_button: QtWidgets.QPushButton = QtWidgets.QPushButton("开始回测")
        self.run_button.clicked.connect(self.start_backtesting)

        self.chart_button: QtWidgets.QPushButton = QtWidgets.QPushButton("导出图表")
        self.chart_button.clicked.connect(self.export_charts)
        self.chart_button.setEnabled(False)

        self.report_button: QtWidgets.QPushButton = QtWidgets.QPushButton("导出详细报告")
        self.report_button.setToolTip("Excel：每日/每月/每年收益、回撤、成交明细、逐笔盈亏、每日持仓、个股贡献；HTML：图表")
        self.report_button.clicked.connect(self.export_report)
        self.report_button.setEnabled(False)

        hint: QtWidgets.QLabel = QtWidgets.QLabel(
            "因子计算请用命令行脚本完成，\n界面只负责读取已保存的信号做回测。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray;")

        layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        layout.addLayout(form)
        layout.addWidget(self.run_button)
        layout.addWidget(self.chart_button)
        layout.addWidget(self.report_button)
        layout.addWidget(hint)
        layout.addStretch()

        widget: QtWidgets.QWidget = QtWidgets.QWidget()
        widget.setLayout(layout)

        scroll: QtWidgets.QScrollArea = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(widget)

        # 只允许纵向滚动。宽度不够时出现横向滚动条会把「浏览」「加载」按钮挤出视野，
        # 用户根本看不到它们
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(420)

        return scroll

    def create_result_panel(self) -> QtWidgets.QWidget:
        """创建右侧结果面板"""
        self.statistics_table: QtWidgets.QTableWidget = QtWidgets.QTableWidget()
        self.statistics_table.setColumnCount(2)
        self.statistics_table.setHorizontalHeaderLabels(["指标", "数值"])
        self.statistics_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.statistics_table.verticalHeader().setVisible(False)

        self.chart_widget: pg.GraphicsLayoutWidget = pg.GraphicsLayoutWidget()
        self.balance_plot = self.chart_widget.addPlot(title="资金曲线")
        self.chart_widget.nextRow()
        self.drawdown_plot = self.chart_widget.addPlot(title="回撤")
        self.drawdown_plot.setXLink(self.balance_plot)
        self.chart_widget.setMinimumHeight(240)

        self.log_edit: QtWidgets.QTextEdit = QtWidgets.QTextEdit()
        self.log_edit.setReadOnly(True)

        # 用纵向分割器而不是固定高度：之前给统计表设了420的最小高度，
        # 窗口一变矮就会把图表挤到只剩几十像素。分割器既能按比例分配，
        # 又允许用户自己拖，图表永远有地方显示。
        splitter: QtWidgets.QSplitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        splitter.addWidget(self.statistics_table)
        splitter.addWidget(self.chart_widget)
        splitter.addWidget(self.log_edit)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 5)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([330, 440, 130])

        layout: QtWidgets.QVBoxLayout = QtWidgets.QVBoxLayout()
        layout.addWidget(splitter)

        widget: QtWidgets.QWidget = QtWidgets.QWidget()
        widget.setLayout(layout)

        return widget

    def create_separator(self, text: str) -> QtWidgets.QLabel:
        """创建分组标题"""
        label: QtWidgets.QLabel = QtWidgets.QLabel(text)
        label.setStyleSheet("font-weight: bold; margin-top: 8px;")
        return label

    def create_int_spin(self, low: int, high: int, value: int) -> QtWidgets.QSpinBox:
        """创建整数输入框"""
        spin: QtWidgets.QSpinBox = QtWidgets.QSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        return spin

    def create_double_spin(
        self,
        low: float,
        high: float,
        value: float,
        step: float = 0.01,
        decimals: int = 2
    ) -> QtWidgets.QDoubleSpinBox:
        """创建浮点数输入框"""
        spin: QtWidgets.QDoubleSpinBox = QtWidgets.QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(value)
        return spin

    # ------------------------------------------------------------------
    # 配置持久化
    # ------------------------------------------------------------------
    def collect_setting(self) -> dict:
        """收集界面上的全部配置"""
        return {
            "lab_path": self.lab_line.text(),
            "signal": self.signal_combo.currentText(),
            "universe": self.universe_combo.currentText(),
            "benchmark": self.benchmark_line.text(),
            "start": self.start_date.date().toString("yyyy-MM-dd"),
            "end": self.end_date.date().toString("yyyy-MM-dd"),
            "capital": self.capital_spin.value(),
            "top_k": self.top_k_spin.value(),
            "n_drop": self.n_drop_spin.value(),
            "rebalance_days": self.rebalance_spin.value(),
            "min_days": self.min_days_spin.value(),
            "min_order_value": self.min_order_spin.value(),
            "stop_loss": self.stop_loss_spin.value(),
            "take_profit": self.take_profit_spin.value(),
            "reentry_days": self.reentry_spin.value(),
            "max_drawdown": self.max_dd_spin.value(),
            "reduce_drawdown": self.reduce_dd_spin.value(),
            "exclude_boards": [
                alias for alias, check in self.board_checks.items() if check.isChecked()
            ],
        }

    def restore_setting(self) -> None:
        """
        恢复上次保存的配置

        数据目录通常是一长串绝对路径，每次开界面重填一遍太折腾。
        恢复完自动加载研究实验室，并把上次选中的信号和股票池选回来。
        """
        setting: dict = self.backtester_engine.load_setting()
        if not setting:
            return

        if setting.get("lab_path"):
            self.lab_line.setText(setting["lab_path"])

        if setting.get("benchmark"):
            self.benchmark_line.setText(setting["benchmark"])

        for key, date_edit in [("start", self.start_date), ("end", self.end_date)]:
            text: str = setting.get(key, "")
            if text:
                date_edit.setDate(QtCore.QDate.fromString(text, "yyyy-MM-dd"))

        spins: dict = {
            "capital": self.capital_spin,
            "top_k": self.top_k_spin,
            "n_drop": self.n_drop_spin,
            "rebalance_days": self.rebalance_spin,
            "min_days": self.min_days_spin,
            "min_order_value": self.min_order_spin,
            "stop_loss": self.stop_loss_spin,
            "take_profit": self.take_profit_spin,
            "reentry_days": self.reentry_spin,
            "max_drawdown": self.max_dd_spin,
            "reduce_drawdown": self.reduce_dd_spin,
        }
        for key, spin in spins.items():
            if key in setting:
                spin.setValue(setting[key])

        if "exclude_boards" in setting:
            saved: set = set(setting["exclude_boards"])
            for alias, check in self.board_checks.items():
                check.setChecked(alias in saved)

        # 自动加载数据目录，并选回上次用的信号和股票池
        if self.lab_line.text():
            self.load_lab()

            for key, combo in [("signal", self.signal_combo), ("universe", self.universe_combo)]:
                index: int = combo.findText(setting.get(key, ""))
                if index >= 0:
                    combo.setCurrentIndex(index)

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------
    def register_event(self) -> None:
        """注册事件监听"""
        self.signal_log.connect(self.process_log_event)
        self.signal_finished.connect(self.process_finished_event)

        self.event_engine.register(EVENT_ALPHA_LOG, self.signal_log.emit)
        self.event_engine.register(EVENT_ALPHA_FINISHED, self.signal_finished.emit)

    def process_log_event(self, event: Event) -> None:
        """处理日志事件"""
        self.log_edit.append(f"{datetime.now().strftime('%H:%M:%S')}  {event.data}")

    def process_finished_event(self, event: Event) -> None:
        """处理回测结束事件"""
        self.run_button.setEnabled(True)
        self.run_button.setText("开始回测")

        self.update_statistics()
        self.update_chart()

        if self.backtester_engine.get_statistics():
            self.chart_button.setEnabled(True)
            self.report_button.setEnabled(True)

    # ------------------------------------------------------------------
    # 操作
    # ------------------------------------------------------------------
    def browse_lab(self) -> None:
        """选择研究实验室目录"""
        path: str = QtWidgets.QFileDialog.getExistingDirectory(self, "选择研究实验室目录")
        if path:
            self.lab_line.setText(path)
            self.load_lab()

    def load_lab(self) -> None:
        """加载研究实验室"""
        if not self.backtester_engine.load_lab(self.lab_line.text()):
            return

        self.signal_combo.clear()
        self.signal_combo.addItems(self.backtester_engine.get_signal_names())

        self.universe_combo.clear()
        self.universe_combo.addItems(self.backtester_engine.get_universe_names())

        # 选中信号时自动把日期对齐到它的覆盖范围
        self.signal_combo.currentTextChanged.connect(self.sync_date_to_signal)
        self.sync_date_to_signal(self.signal_combo.currentText())

    def sync_date_to_signal(self, signal_name: str) -> None:
        """
        把回测区间对齐到信号的覆盖范围

        区间超出信号范围时策略会空转，统计指标被稀释却没有任何提示，
        所以默认直接对齐，用户要改再自己改。
        """
        if not signal_name:
            return

        start, end, days = self.backtester_engine.get_signal_range(signal_name)
        if not start:
            return

        self.start_date.setDate(QtCore.QDate.fromString(start, "yyyy-MM-dd"))
        self.end_date.setDate(QtCore.QDate.fromString(end, "yyyy-MM-dd"))

        self.log_edit.append(f"信号 {signal_name} 覆盖 {start} ~ {end}（{days}个交易日），日期已自动对齐")

    def start_backtesting(self) -> None:
        """开始回测"""
        signal_name: str = self.signal_combo.currentText()
        universe: str = self.universe_combo.currentText()

        if not signal_name or not universe:
            QtWidgets.QMessageBox.warning(self, "提示", "请先加载研究实验室并选择信号与股票池")
            return

        exclude: set[Board] = {
            BOARD_ALIASES[alias]
            for alias, check in self.board_checks.items()
            if check.isChecked()
        }

        start: datetime = self.start_date.dateTime().toPython()
        end: datetime = self.end_date.dateTime().toPython()

        setting: dict = {
            "signal_name": signal_name,
            "universe": universe,
            # 股票池要从更早的日期开始收集，才能覆盖回测期内所有曾经的成分股
            "universe_start": datetime(start.year - 6, 1, 1),
            "start": start,
            "end": end,
            "capital": self.capital_spin.value(),
            "exclude_boards": exclude,
            "strategy_setting": {
                "top_k": self.top_k_spin.value(),
                "n_drop": self.n_drop_spin.value(),
                "rebalance_days": self.rebalance_spin.value(),
                "min_days": self.min_days_spin.value(),
                "min_order_value": self.min_order_spin.value(),
                "stop_loss": self.stop_loss_spin.value(),
                "take_profit": self.take_profit_spin.value(),
                "reentry_days": self.reentry_spin.value(),
                "max_drawdown": self.max_dd_spin.value(),
                "reduce_drawdown": self.reduce_dd_spin.value(),
            },
        }

        # 每次启动回测都把当前配置存下来，下次开界面直接用
        self.backtester_engine.save_setting(self.collect_setting())

        if self.backtester_engine.start_backtesting(setting):
            self.run_button.setEnabled(False)
            self.run_button.setText("回测中...")
            self.chart_button.setEnabled(False)
            self.report_button.setEnabled(False)
            self.log_edit.clear()

    def export_charts(self) -> None:
        """导出plotly图表"""
        path: str = QtWidgets.QFileDialog.getExistingDirectory(self, "选择图表保存目录")
        if not path:
            return

        saved: list[str] = self.backtester_engine.export_charts(
            path, self.benchmark_line.text()
        )

        if saved:
            QtWidgets.QMessageBox.information(
                self, "导出完成", "图表已保存：\n" + "\n".join(saved)
            )

    def export_report(self) -> None:
        """导出详细回测报告，完成后打开所在目录"""
        path: str = QtWidgets.QFileDialog.getExistingDirectory(self, "选择报告保存目录")
        if not path:
            return

        self.report_button.setEnabled(False)
        self.report_button.setText("生成中...")
        QtWidgets.QApplication.processEvents()
        try:
            paths: dict = self.backtester_engine.export_report(path, self.benchmark_line.text())
        finally:
            self.report_button.setEnabled(True)
            self.report_button.setText("导出详细报告")

        if not paths:
            QtWidgets.QMessageBox.warning(self, "导出失败", "详细报告生成失败，原因见日志")
            return

        QtWidgets.QMessageBox.information(
            self, "导出完成", f"Excel：{paths['excel']}\nHTML：{paths['html']}"
        )
        import os
        os.startfile(str(paths["html"]))                # 用默认浏览器打开图表报告

    # ------------------------------------------------------------------
    # 结果展示
    # ------------------------------------------------------------------
    def update_statistics(self) -> None:
        """更新统计指标表"""
        statistics: dict = self.backtester_engine.get_statistics()
        if not statistics:
            return

        labels: list[tuple[str, str, str]] = [
            ("start_date", "首个交易日", "date"),
            ("end_date", "最后交易日", "date"),
            ("total_days", "总交易日", "int"),
            ("capital", "起始资金", "money"),
            ("end_balance", "结束资金", "money"),
            ("total_return", "总收益率", "pct"),
            ("annual_return", "年化收益", "pct"),
            ("max_ddpercent", "百分比最大回撤", "pct"),
            ("sharpe_ratio", "Sharpe Ratio", "float"),
            ("return_drawdown_ratio", "收益回撤比", "float"),
            ("total_commission", "总手续费", "money"),
            ("total_turnover", "总成交金额", "money"),
            ("total_trade_count", "总成交笔数", "int"),
        ]

        self.statistics_table.setRowCount(len(labels))

        for row, (key, name, fmt) in enumerate(labels):
            value = statistics.get(key, "")

            if fmt == "money":
                text: str = f"{float(value):,.2f}"
            elif fmt == "pct":
                text = f"{float(value):,.2f}%"
            elif fmt == "int":
                text = f"{int(value):,}"
            elif fmt == "float":
                text = f"{float(value):,.2f}"
            else:
                text = str(value)

            self.statistics_table.setItem(row, 0, QtWidgets.QTableWidgetItem(name))
            self.statistics_table.setItem(row, 1, QtWidgets.QTableWidgetItem(text))

    def update_chart(self) -> None:
        """更新资金曲线与回撤图"""
        self.balance_plot.clear()
        self.drawdown_plot.clear()

        df = self.backtester_engine.get_daily_df()

        if df is None:
            self.log_edit.append("绘图失败：没有逐日盈亏数据")
            return

        if df.is_empty():
            self.log_edit.append("绘图失败：逐日盈亏数据为空")
            return

        missing: list[str] = [c for c in ("balance", "ddpercent") if c not in df.columns]
        if missing:
            self.log_edit.append(f"绘图失败：缺少列 {missing}，现有列 {df.columns}")
            return

        balance: list[float] = df["balance"].to_list()
        drawdown: list[float] = df["ddpercent"].to_list()
        x: list[int] = list(range(len(balance)))

        self.balance_plot.plot(x, balance, pen=pg.mkPen("#4DA6FF", width=2))

        self.drawdown_plot.plot(
            x,
            drawdown,
            pen=pg.mkPen("#FF6B6B", width=1),
            fillLevel=0,
            brush=(255, 107, 107, 80)
        )

        # 显式自动缩放。依赖默认自动量程时，如果视图之前被交互改动过
        # （拖动、滚轮缩放），新数据可能落在可视范围之外，看起来就像没画出来。
        self.balance_plot.enableAutoRange()
        self.drawdown_plot.enableAutoRange()
        self.balance_plot.autoRange()
        self.drawdown_plot.autoRange()

        self.log_edit.append(
            f"绘图完成：{len(balance)}个交易日，"
            f"资金 {min(balance):,.0f} ~ {max(balance):,.0f}，"
            f"回撤 {min(drawdown):.2f}% ~ {max(drawdown):.2f}%"
        )
