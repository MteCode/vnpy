"""Interactive offline portfolio replay in the vn.py desktop."""

import traceback
import pandas as pd
from vnpy.trader.ui import QtCore, QtGui, QtWidgets as W
from vnpy_ctabacktester.ui.widget import BacktesterChart

from . import APP_NAME
from .replay import OUT, load, replay
from .results import export

MODELS = {
    "baseline": "基础模型",
    "limit": "品种限频",
    "stop": "波动止损",
    "trail": "移动止损",
    "combined": "限频与移动止损",
    "state": "市场状态",
    "state_combined": "状态、限频与移动止损",
    "delayed": "延后一根入场",
    "agree": "双模型同向",
    "risk": "同向加风险限制",
    "risk_late": "风险限制加延迟",
    "risk_stop": "风险限制加止损",
}


class ReplayWorker(QtCore.QThread):
    progress = QtCore.Signal(str)
    ready = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def run(self):
        try:
            start, end, no_pg, capital, model, mult = self.params
            data = load(start, end, no_pg=no_pg, log=self.progress.emit)
            e, daily, stats = replay(data, capital, model, mult, log=self.progress.emit)
            path, orders, fills = export(e, daily, stats, no_pg)
            self.ready.emit((daily, stats, path, orders, fills))
        except Exception:
            self.failed.emit(traceback.format_exc())


def populate(table, frame):
    table.clear()
    table.setColumnCount(len(frame.columns))
    table.setHorizontalHeaderLabels(frame.columns.tolist())
    table.setRowCount(len(frame))
    for i, row in enumerate(frame.itertuples(index=False, name=None)):
        for j, value in enumerate(row):
            label = (
                f"{value:,.4f}".rstrip("0").rstrip(".")
                if isinstance(value, float)
                else str(value)
            )
            table.setItem(i, j, W.QTableWidgetItem(label))
    table.resizeColumnsToContents()


class PortfolioWidget(W.QWidget):
    def __init__(self, main_engine, event_engine):
        super().__init__()
        self.engine = main_engine.get_engine(APP_NAME)
        self.setWindowTitle(
            "期货组合回测    ·    vn.py PortfolioStrategy    ·    离线研究"
        )
        self.resize(1240, 810)
        layout = W.QVBoxLayout(self)
        self.inputs = W.QWidget()
        form = W.QHBoxLayout(self.inputs)
        self.model, self.mult = W.QComboBox(), W.QComboBox()
        for key, title in MODELS.items():
            self.model.addItem(title, key)
        self.mult.addItems(["1 倍", "2 倍", "3 倍"])
        self.capital = W.QSpinBox()
        self.capital.setRange(1000, 100000000)
        self.capital.setSingleStep(50000)
        self.capital.setValue(50000)
        self.no_pg = W.QCheckBox("剔除 PG 重训版")
        self.start, self.end = W.QDateEdit(), W.QDateEdit()
        for label, widget in [
            ("策略", self.model),
            ("本金（元）", self.capital),
            ("成本", self.mult),
            ("开始", self.start),
            ("结束", self.end),
        ]:
            form.addWidget(W.QLabel(label))
            form.addWidget(widget)
        form.addWidget(self.no_pg)
        self.run_button = W.QPushButton("开始回测")
        self.run_button.clicked.connect(self.run)
        form.addWidget(self.run_button)
        layout.addWidget(self.inputs)
        self.summary = W.QLabel(
            "按月滚动模型  ·  5 分钟行情  ·  每合约 1 手  ·  最多同时持有两个板块"
        )
        self.summary.setStyleSheet("font-size: 16px; font-weight: bold; padding: 8px;")
        layout.addWidget(self.summary)
        self.tabs = W.QTabWidget()
        self.chart = BacktesterChart()
        self.tabs.addTab(self.chart, "权益与回撤")
        self.daily, self.fills, self.orders = [W.QTableWidget() for _ in range(3)]
        for name, table in [
            ("每日净值", self.daily),
            ("成交", self.fills),
            ("委托", self.orders),
        ]:
            table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setAlternatingRowColors(True)
            self.tabs.addTab(table, name)
        self.log = W.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.tabs.addTab(self.log, "回测日志")
        layout.addWidget(self.tabs)
        bottom = W.QHBoxLayout()
        self.status = W.QLabel("仅回测，不连接交易账户。保证金与交易成本为研究假设。")
        bottom.addWidget(self.status, 1)
        self.open_button = W.QPushButton("打开本次结果目录")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self.open_folder)
        bottom.addWidget(self.open_button)
        layout.addLayout(bottom)
        try:
            dates = pd.read_csv(OUT / "signals.csv", usecols=["day"]).day
            first, last = [
                QtCore.QDate.fromString(v, "yyyy-MM-dd")
                for v in (dates.min(), dates.max())
            ]
            for widget, value in [(self.start, first), (self.end, last)]:
                widget.setCalendarPopup(True)
                widget.setDisplayFormat("yyyy-MM-dd")
                widget.setDateRange(first, last)
                widget.setDate(value)
        except Exception:
            self.inputs.setEnabled(False)
            self.failure(
                "请先运行 qh_robust.py 生成模型和因子文件。\n" + traceback.format_exc()
            )

    def open_folder(self):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.folder)))

    def run(self):
        if not self.inputs.isEnabled():
            return
        self.inputs.setEnabled(False)
        self.open_button.setEnabled(False)
        self.chart.clear_data()
        for table in (self.daily, self.fills, self.orders):
            table.setRowCount(0)
        self.summary.setText("组合回测进行中…")
        self.log.clear()
        self.tabs.setCurrentWidget(self.log)
        worker = self.engine.worker = ReplayWorker()
        worker.params = (
            self.start.date().toPython(),
            self.end.date().toPython(),
            self.no_pg.isChecked(),
            self.capital.value(),
            self.model.currentData(),
            self.mult.currentIndex() + 1,
        )
        worker.progress.connect(self.log.appendPlainText)
        worker.ready.connect(self.display)
        worker.failed.connect(self.failure)
        worker.finished.connect(self.finished)
        worker.start()

    def finished(self):
        self.inputs.setEnabled(True)

    def failure(self, message):
        self.summary.setText("未完成回测，请查看日志")
        self.log.appendPlainText(message)
        self.tabs.setCurrentWidget(self.log)

    def display(self, result):
        daily, s, self.folder, orders, fills = result
        self.chart.set_data(daily)
        renamed = daily.reset_index().rename(
            columns={
                "date": "日期",
                "balance": "权益",
                "nav": "净值",
                "net_pnl": "净盈亏",
                "ddpercent": "回撤 %",
                "trade_count": "成交笔数",
                "commission": "手续费",
                "slippage": "滑点及冲击",
                "margin_estimate": "预计保证金",
                "turnover": "成交额",
            }
        )
        populate(
            self.daily,
            renamed[
                "日期 权益 净值 净盈亏".split()
                + ["回撤 %", "成交笔数", "手续费", "滑点及冲击", "预计保证金", "成交额"]
            ],
        )
        populate(self.orders, orders)
        populate(self.fills, fills)
        self.summary.setText(
            f"{MODELS[s['model']]}   {s['capital']:,.0f} 元   成本 ×{s['cost_multiple']}    "
            f"期末 {s['end_balance']:,.2f}    收益 {s['total_return']:+.2f}%    "
            f"最大回撤 {s['max_ddpercent']:.2f}%    成交 {len(fills)} 笔    最多同时持仓 {s['max_positions']} 个"
        )
        self.status.setText(
            f"{s['start_date']} 至 {s['end_date']}    {len(daily)} 个交易日    "
            f"{s['contracts']} 个合约    {s['bars']:,} 根 5 分钟线    离线回测，成本为估算值"
        )
        self.log.appendPlainText(str(self.folder))
        self.open_button.setEnabled(True)
        self.tabs.setCurrentWidget(self.chart)
