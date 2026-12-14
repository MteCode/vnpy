# ashare20w 大 QMT 内置版

2026-11-30：用户将资金预算改为 **5 万元**，默认保留 10 只，最低委托 2000 元；按保护限价、费用、现有持仓和在途买单约束新增买入。旧策略名保留以兼容委托与回撤状态。详见 [5 万适配与历史比较](ASHARE_5W_REVIEW.md)。下文原 20 万历史回测与旧部署记录不代表当前参数；保存源码不会自动更新正在运行的客户端实例。

选股和交易全部在大 QMT 的内置 Python 里完成，运行时不读写文件、不连网络、不与外部进程通信。

**运行环境：QMT 官方 Python 3.12**（QMT 更新包，2026-10-27 起提供，自带 numpy/pandas），不支持 3.6。
取数用 `get_market_data_ex`：等比后复权、不填充停牌日，与本地实验室口径相同，带日期。
因子只用标准库 `math` 实现（已与本地 vnpy 表达式逐个核对），全市场约 4600 只，本地计算 2 秒。

| 文件 | 作用 |
|---|---|
| `ashare20w_qmt.py` | 策略本体（UTF-8，仓库里维护这一份） |
| `ashare20w_qmt_paste.py` | **复制粘贴进 QMT 编辑器用**：UTF-8 编码，任何编辑器打开都不乱码，首行声明 gbk（QMT 编辑器按 GBK 保存） |
| `ashare20w_qmt_gbk.py` | GBK 编码副本，用 QMT「导入」功能时用。用 UTF-8 编辑器打开会显示乱码，属正常，**不要从乱码里复制** |
| `make_qmt_copies.py` | 由 UTF-8 源文件生成上面两种副本（改了策略后运行；导出权重时会自动运行）。副本的 `ACCOUNT` 自动填本机 `~/.vntrader/qmt_link_setting.json` 的 account_id；`DRY_RUN` 一律为 `False`（实盘下单）；副本含账号，不进 git，clone 后先运行一次 |
| `export_qmt_weights.py` | 把当年因子权重写进策略文件，并生成 GBK 副本 |
| `qmt_env_check2_paste.py` / `_gbk.py` | 在 QMT 里检测接口（Python 版本、股票池、交易日历、日线、全市场取数耗时、只读的持仓/资金/委托字段） |
| `qmt_download_probe_paste.py` / `_gbk.py` | 收盘后（15:30 以后）在 QMT 里测下载日线的耗时：内置 `download_history_data` 逐只、自带 xtquant 的 `download_history_data2` 批量；用来决定每天补日线能否写进策略。只打印，不下单 |
| `verify_qmt_port.py` | 本地核对：因子逐个比对、全市场排名与本地信号比对 |
| `test_ashare20w_qmt.py` | 交易规则的单元测试 |

## 与本地版的一致性（2026-10-27 核对）

- 因子（纯 Python 版）：抽样 2 × 300 只，43 个因子中 41 个与本地 vnpy 表达式结果一致（相对误差 < 1e-7）；
  `sharpe_mom_20` 个别股票 1e-5 量级的数值误差；`up_ratio_20` 约 1% 的股票差一天
  （平盘日复权价末位浮点误差，本地版在归一化价格上比较），该因子权重很小。
- 信号：得分 = 剔除 ST 后的截面排序归一化 × 当年 IC 权重，与 `factor_signal.compose_signal_on_df` 相同。
  全市场核对（2026-10-23，2026 年权重）：4420 只两边一致，排名相关 0.999999，前 20 名完全相同、前 10 名顺序也相同。
- 交易：规则与 `live_strategy.py` 相同（09:31 检查 ST、止损 8%、止盈 25% 及 10 日禁买；
  每 5 个交易日调仓，最多淘汰 2 只，卖单成交后补足 10 只；资金上限 20 万）。

## 与本地版的差异（不能存文件带来的）

- 调仓日按交易日历推算：`REBALANCE_ANCHOR` 起每 5 个交易日一次。持仓出现 ST 时当天会卖出、补仓，但不改变调仓节奏。启动时和每天 09:31 检查后，日志里写明今天是不是调仓日、下次调仓是哪天（往后的日期按工作日推算，遇节假日顺延）。每天收盘后补完日线，用当天收盘的信号打印「下次调仓预览」：每只持仓的名次、成本、现价、盈亏、止损线，预计卖哪些、买哪些；调仓日 09:20 算完信号再打印一次「今天调仓预览」。预览只打印，实际买卖在 09:31 按实时价重算
- 止盈后的 10 日禁买名单、跌停没卖掉的待卖名单只在内存里，重启 QMT 策略会清空
- 组合回撤清仓：每个交易日 15:05 后记一次策略净值，从最高点回撤 15% 的，下一个交易日 09:31 全部卖出，空仓 10 个交易日，第 11 个交易日按排名买回。净值、最高点、触发日每天收盘用 QMT 自带的 `save_py_key` 存到 QMT 服务器，启动时用 `get_py_key` 读回来接着算（2026-11-10 实测重启后还在），不读写本地文件。要清掉存的状态，把 `DD_STATE_IGNORE_UP_TO` 填成当天日期。读不到记录、账户又空仓时，先等 10 个交易日再买，只不买、不卖
- QMT 的持仓查询不区分策略：账户里的主板、创业板个股都视为本策略持仓（ETF、可转债、科创板等不碰）。
  同一账户可以同时跑交易其他品种的策略，但不能再跑买主板/创业板个股的策略，也不要手动买这类股票
- 策略资金 = 上述持仓市值 + 可用现金，不超过 20 万

## 部署步骤

1. **生成权重**（每年 1 月一次，以及首次部署）：
   ```
   python qmt_builtin/export_qmt_weights.py
   ```
2. **QMT 数据**：首次部署时「数据管理」→ 补充数据 → 板块数据；沪深 A 股日线（一年以上）。
   之后策略每天 15:35 起用 QMT 定时器（`schedule_run`，每分钟一次）逐只 `download_history_data` 补最近 15 天，
   2026-11-03 实测每只 0.04 秒、全市场约 4 分钟；补完核对两市都有九成以上到当天，不全时每 10 分钟再试，最多 6 次。
   交易日 08:30–15:35 不补（盘中下载慢，会拖住 09:31 的检查）；收盘后 QMT 没开着的，次日 08:30 前启动也会补。
   QMT 自带 xtquant 的批量下载 `download_history_data2` 在策略里连不上（要投研版或极简版），不用。
   策略发现最新日线不是上一个交易日时，只做 ST、止损、止盈，不调仓，并在日志里报警。
3. **新建策略**：模型研究 → 新建 Python 策略，打开 `ashare20w_qmt_paste.py` 全选复制、粘贴进去。
   Python 版本选 3.12，主图 000300.SH，周期日线即可（实时运行时 QMT 约每 3 秒随 tick 调用一次 handlebar，与周期无关）。
   日志会打印浦发银行最近 3 天的日期和收盘价，与行情软件核对。取数失败时每 5 分钟重试。
4. **运行：一律实盘**（用户要求，2026-11-05；规则见仓库 `.claude/skills/qmt-live-trading/SKILL.md`）。
   在「模型交易」里选这个策略、选资金账号，**运行模式选「实盘」**，`DRY_RUN = False`（源文件和副本都是）。
   不用模拟模式，不在策略编辑器里点「运行」：这两种 `passorder` 都只出信号、不报单，QMT 的 `XtClient_Formula_日期.log`
   里只有 `Send Trading Record`，没有 `send order to tradeModule`（2026-11-05 实测，调仓 6 笔单子一笔都没到账户）。
   策略下单 10 秒后核对账户里有没有备注 `ashare20w` 的委托，没有就报警，当天不再下单。
   只留一个运行实例（编辑器「运行」的也停掉），否则日志重复打印，两个都是实盘时会重复下单。
   与本地 vnpy 版不要同时对同一账户下单。

## 需要在你的 QMT 版本上确认的接口

不同券商的 QMT 版本接口细节可能不同。首次运行时注意日志里有没有报错，重点是：

| 用到的接口 | 用途 |
|---|---|
| `ContextInfo.get_market_data_ex(字段, 代码, period="1d", count=N, dividend_type="back_ratio", fill_data=False, subscribe=False)` | 全市场等比后复权日线，带日期 |
| `ContextInfo.get_stock_list_in_sector("沪深A股")` | 股票池 |
| `ContextInfo.get_stock_name`、`get_instrumentdetail`（`UpStopPrice`/`DownStopPrice`） | ST 判断、涨跌停价 |
| `ContextInfo.get_full_tick`（`lastPrice`/`volume`） | 最新价、当天是否有成交 |
| `ContextInfo.get_trading_dates` | 交易日历（调仓节奏） |
| `get_trade_detail_data(账号, "stock", "position"/"account"/"order")` | 持仓（`m_dOpenPrice` 作为成本价、`m_dMarketValue` 市值）、资金、委托；`qmt_env_check2` 用运行界面选的账号只读检测这些字段 |
| `passorder(23/24, 1101, 账号, 代码, 11, 价格, 数量, 策略名, 2, 策略名, ContextInfo)` | 限价买卖，备注为策略名 |

## 防止重复下单

- 10:00 以后才启动的，当天不再检查
- 当天已有备注为策略名的委托（说明盘中重启过），当天不再检查

## 未接入策略的共享内存代码（2026-10-29，券商书面同意后做的预研）

`ashare20w_qmt.py` 本体不含任何共享内存代码。下面这些是独立文件，现在没有任何东西调用它们：

| 文件 | 作用 |
|---|---|
| `shm_channel.py` | Windows 命名共享内存通道（单写者最新值信箱，seqlock + crc32） |
| `qmt_shm_probe_paste.py` / `_gbk.py` | 在 QMT 里探测 mmap、run_time 能否用，只打印 |
| `qmt_signal_bridge.py` | 外部端：收 QMT 送来的日线、更新实验室、重算信号、送回（QMT 侧的发送代码已从策略移除，桥现在收不到数据） |
| `qmt_bars_push.py` | QMT 侧：收盘后把全市场日线送给 `qmt_signal_bridge.py`（BARS 代码段，由 make_qmt_copies.py 嵌入 QMT 侧文件） |
| `qmt_vnpy_agent.py` | 未完成：vnpy 经共享内存通过 QMT 收行情、下单的 QMT 中转（已嵌入 SHM、BARS 段；vnpy 侧网关 QmtShmGateway 还没写） |

保留备用，后续接 vnpy ⇄ QMT 时继续。
