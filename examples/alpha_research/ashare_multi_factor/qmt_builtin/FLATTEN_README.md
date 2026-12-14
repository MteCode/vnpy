# QMT 股票、期货一次性平仓

两个独立策略只减仓，不负责选股、开仓或恢复原策略。没有账户密码，也不使用旧配置中保存的股票账号；资金账号一律取自QMT「模型交易」运行界面的选择。

## 文件

| 文件 | 用途 |
| --- | --- |
| flatten_stock_qmt_gbk.py | 股票版，GBK编码源码；不要仅复制到客户端python目录后直接启动 |
| flatten_futures_qmt_gbk.py | 期货版，GBK编码源码；不要仅复制到客户端python目录后直接启动 |
| 对应的 _paste.py | 在文本编辑器打开、复制全部代码并粘贴进QMT；不能当GBK文件导入 |
| flatten_stock_qmt.py / flatten_futures_qmt.py | 完整UTF-8源码，已嵌入公共实现，不依赖本地模块 |
| flatten_core.py | 公共逻辑维护源；不要单独作为策略运行 |

## 行为与范围

- 股票：普通股票账户中的 A 股、沪深场内 ETF 和已上市沪深可转债，读取 `m_nCanUseVolume`，使用 `opType=24` 和指定限价卖出。每笔最多 10000 股、份或张，尾数按实际剩余量处理。冻结、T+1 锁定仓位会出现在 `ROUND_DONE` 的 `residual` 里。未支持的证券代码会记录 `SKIP_POSITION` 并保留在残仓里。
- 期货：普通投机持仓，使用POSITION_STATISTICS的m_nPosition/m_nCanCloseVol；多头opType=6、空头opType=8，都是只平仓、优先平今，由QMT处理交易所今昨仓规则。每笔1手，上一笔全部成交且持仓数量核对后再报下一笔，可同时处理多、空持仓。套利/套保持仓不套用投机报单规则，本版停止。
- 成交价格：卖出取买一，买平取卖一，使用指定限价；要求行情30秒内更新、价格在涨跌停范围内且符合最小变动价位。缺对手报价、停牌或非交易时段等待有效行情；限价委托不能保证全部成交。
- 行情：订阅每个待平标的的实时 Tick，结合全推快照检查对应买一或卖一的挂量。没有可用报价时，向 QMT 请求该标的最近 5 分钟的 Tick，每个标的至少间隔 60 秒，并回读最新一条原始 Tick。回读数据需带原始行情时间戳和盘口，并在发单时通过 30 秒时效与挂量检查。`TICK_BACKFILL_REQUEST` 表示发起请求，`TICK_BACKFILL_READBACK` 表示读到近期 Tick，`SUBMIT` 行的 `quote=tick_readback` 表示使用了回读报价。
- 每个实例只处理启动时可平的那批数量，不追着后来新增仓位继续卖。
- 如果账户已有未完成委托（包含其他策略委托），停止发单，不擅自撤单。先由用户解决在途委托。
- 每笔报单10秒内检查带唯一备注的委托及柜台合同编号。缺回报、废单、撤单或部撤会报警并停止继续报单；挂单/部分成交等待，不重复报单、不自动撤单追价。
- save_py_key在第一笔报单前写入BATCH_ID并读回核对，持久化失败则不发单。同一批次重启拒绝再次下单；QMT当日已有本工具委托时也拒绝盲目重启。仅允许一个实例，持久化读写不提供跨进程原子锁。
- ROUND_DONE表示一轮计划结束；须看residual字段。非零残仓不表示已经全部清空。

## 由用户在客户端运行

1. 停掉会继续开仓或补仓的原交易策略；两个平仓工具均只保留一个对应账户实例。否则原策略可能买回刚卖掉的股票，或重新建立期货仓位。
2. 在QMT「模型研究」中新建**内置Python策略**，Python环境选择3.12。用文本编辑器打开对应 `_paste.py`，全选复制到QMT策略编辑器，点击「编译」保存，再关闭编辑器。不在编辑器点「运行」下单。不要只是把明文.py复制到客户端python目录；客户端策略导入通常使用其专有.rzrk包，本次交付的是源码。
3. 在「模型交易」中选择「实盘」。期货版选择客户端实际列出的、此次需要平仓的期货资金账户；客户端登录号不一定等于交易资金账号。股票版选择股票资金账户，不能把期货账号填作股票账号。密码仅用于用户自己登录QMT，不填进策略。
   每个实例只处理运行界面绑定的一个账户，不会自动遍历或清仓其他账户。如需分别处理两个期货账户，每个账户各绑定一个实例，先核对READY日志显示的账号尾号；同一账户不能重复启动。
4. 选择活跃行情主图与1分钟周期，使handlebar持续收到实时回调；股票可用000300.SH，期货用正在交易的实际合约。策略不在init里下单，首个实时最后bar回调开始检查并执行。
5. 启动即表示执行所选账户全部适用、可平持仓。看SUBMIT、FILLED、WAIT、ALARM_STOP、ROUND_DONE日志，同时核对账户委托、成交和剩余持仓。
6. 默认 `BATCH_ID` 见各策略顶部。运行过后若确需再次清仓，先核查持仓、委托和失败原因，再换一个新的 `BATCH_ID`。已有本工具当日委托时，当日重启仍会被拦截。未成交委托由用户在账户中处理。

日志由QMT写入当前客户端安装目录的userdata/log/XtClient_FormulaOutput_日期.log；委托/成交的底层回报在XtClient_Formula_日期.log及XtClient_日期.log。工具不清理日志。

## 本地再生成与验证

在仓库根目录运行（不会连接账户或调用QMT下单）：

```powershell
.venv/Scripts/python.exe -c "import sys; sys.path.insert(0,'examples/alpha_research/ashare_multi_factor/qmt_builtin'); import make_qmt_copies as m; m.make_copies('flatten_stock_qmt.py'); m.make_copies('flatten_futures_qmt.py')"
.venv/Scripts/python.exe -m pytest examples/alpha_research/ashare_multi_factor/qmt_builtin/test_flatten_qmt.py -q
```

接口核对来源：[迅投交易函数](https://dict.thinktrader.net/innerApi/trading_function.html)、[持仓/委托字段](https://dict.thinktrader.net/innerApi/data_structure.html)、[委托状态和投保枚举](https://dict.thinktrader.net/innerApi/enum_constants.html)。本地验证为注入接口的离线测试与编码/语法检查，没有启动终端策略或报出真实委托。

## PC_TEST开始运行后立即结束（2026-12-04实机日志）

在期货客户端中，PC_TEST.py内容确实是期货平仓源码，但客户端主日志出现cstrategy run、doRun execude cmd（外部命令行包含-u及脚本路径）、return code:1，并出现load file [PC_TEST] parse error。同期Formula输出日志没有本策略READY或ALARM_STOP。这些说明故障发生在内置策略回调之前，不是委托报出后未成交。

此情形重新按第2步创建并编译保存内置Python模型；若运行设置中有「启动本地Python」选项，不启用它。本代码依赖QMT注入的account、passorder、get_trade_detail_data以及init/handlebar回调，不是可直接以python.exe执行的外部程序。若创建后仍只出现开始/结束，继续核对客户端主日志中的启动分支和退出码，不添加脚本主入口绕过账户保护。
