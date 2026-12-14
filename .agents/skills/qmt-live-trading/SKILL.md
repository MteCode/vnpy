---
name: qmt-live-trading
description: 给大QMT（国金QMT交易端）写、改、生成会下单的内置 Python 策略，或告诉用户怎么在 QMT 里运行/重启策略时必读。用户规定一律实盘：「模型交易」+「实盘」运行模式、DRY_RUN = False，不写也不建议模拟模式、模拟盘、先空跑、在策略编辑器里点「运行」下单。适用于 ashare20w_qmt.py、突破策略等所有 QMT 下单策略和 make_qmt_copies.py 生成的副本。
---

# QMT 策略一律实盘

用户要求（2026-11-05）：**不要模拟盘，全都是实盘；以后生成的代码和运行说明也不要模拟盘。**

起因：2026-11-05 调仓日，ashare20w 算出 3 卖 3 买，6 笔一笔都没到账户。当时开着两个实例，一个是「模型交易」选了「模拟」，一个是策略编辑器里点的「运行」，这两种 `passorder` 都只记信号、不报单。

## 规则

1. **运行方式只有一种**：会下单的策略在「模型交易」里运行，运行模式选「实盘」。
   - 不要让用户选「模拟」，也不要让用户在策略编辑器里点「运行」来下单。
   - 回复和文档里都不要写「先模拟跑几天」「先空跑」「运行模式选模拟」这类建议。
2. **代码默认实盘**：下单开关（`DRY_RUN` 一类）在源文件和副本里都是真下单（`DRY_RUN = False`）。
   - `make_qmt_copies.py` 的 `live_trading()` 会把副本里的 `DRY_RUN = True` 改回 `False`，新增的 QMT 下单文件要加进它的 `SOURCES`。
   - 新写的策略不要加「先空跑」步骤，也不要把空跑当默认值。`True` 只在用户明确要求排查时临时用。
3. **只留一个实例**：重启或换代码时，让用户先停掉旧实例，包括编辑器里点「运行」的那个，再在「模型交易」里启动一个。
   - 两个实盘实例同时开着会重复下单。
4. **下单后核对是否真报到了账户**：每个会下单的策略都要做。
   - 下单后几秒，用 `get_trade_detail_data(账号, "stock", "order")` 查备注等于策略名的委托。
   - 查不到就在日志里报警、当天停止下单，不能接着报买单。
   - 参照 `ashare20w_qmt.py` 的 `warn_not_routed()` 和 `ORDER_CHECK_SECONDS`。

## 怎么确认是实盘在跑

看 `D:\NEW-QMT\国金QMT交易端模拟\userdata\log\XtClient_Formula_<日期>.log`：

| 运行方式 | 启动时日志 | reqid | 下单时日志 |
|---|---|---|---|
| 模型交易·实盘（要的） | `[trade]start trading mode`（在 XtClient_FormulaOutput 日志里） | `py_000300…` | `send order to tradeModule`，随后有 `python push order` / `push deal` |
| 模型交易·模拟（不要） | `[trade]start simulation mode` | `py_000300…` | 只有 `Send Trading Record` |
| 编辑器「运行」（不要） | `[quote]start simulation mode` | `py_SH000300…` | 只有 `Send Trading Record` |

用户说「没下单」「持仓没变」时，先查这个日志：现在开着几个实例、各是什么模式。不要先去怀疑数据或策略逻辑。

## 不变的约束

- 我不替用户点 QMT 的按钮，下单、启动、停止都由用户操作。
- 资金账号由 QMT 登录和「模型交易」界面决定。聊天里只写尾号，账号不进 git（副本已 gitignore）。
- 策略资金上限 20 万、剔除 ST 等硬约束照旧。
- 只打印、不下单的检测脚本（`qmt_env_check2`、`qmt_download_probe`、`qmt_shm_probe` 等）可以在编辑器里「运行」，它们不调用 `passorder`。
