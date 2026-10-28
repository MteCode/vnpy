# ashare20w 大 QMT 内置版

选股和交易全部在大 QMT 的内置 Python 里完成，运行时不读写文件、不连网络，
符合券商"交易信号完全在 QMT 系统内部产生、不与外部环境交互"的要求。

**因子只用 Python 标准库**（`math`），QMT 的两个 Python 环境都能跑：
- Python 3.12（QMT 官方更新包，2026-10-27 起提供，自带 numpy/pandas）：取数用 `get_market_data_ex`，
  等比后复权、不填充停牌日，与本地实验室口径相同，带日期。
- Python 3.6.8（旧环境，标准库被精简，numpy/pandas 无法加载）：`get_market_data_ex` 不可用时自动改用
  `get_history_data`，日期靠交易日历对齐（见部署步骤 3）。补回被删的模块等于绕开券商的限制，不这样做。

全市场约 4600 只，本地 Python 3.11 计算因子 2 秒。

| 文件 | 作用 |
|---|---|
| `ashare20w_qmt.py` | 策略本体（UTF-8，仓库里维护这一份） |
| `ashare20w_qmt_gbk.py` | 同内容的 GBK 编码副本，粘贴/导入 QMT 用（由导出脚本生成） |
| `export_qmt_weights.py` | 把当年因子权重写进策略文件，并生成 GBK 副本 |
| `qmt_env_check2_gbk.py` | 在 QMT 里检测取数接口（股票池、交易日历、日线是否含当天） |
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

- 调仓日按交易日历推算：`REBALANCE_ANCHOR` 起每 5 个交易日一次。持仓出现 ST 时当天会卖出、补仓，但不改变调仓节奏
- 止盈后的 10 日禁买名单、跌停没卖掉的待卖名单只在内存里，重启 QMT 策略会清空
- 账户里的全部股票持仓都视为本策略持仓：这个资金账号只能跑这一个策略

## 部署步骤

1. **生成权重**（每年 1 月一次，以及首次部署）：
   ```
   python qmt_builtin/export_qmt_weights.py
   ```
2. **QMT 数据**：「数据管理」→ 补充数据 → 板块数据；沪深 A 股、沪深300 日线（一年以上）。每个交易日收盘后补一次
   （或在设置里开启自动补充）。策略发现最新日线不是上一个交易日时，只做 ST、止损、止盈，不调仓，并在日志里报警。
3. **新建策略**：模型研究 → 新建 Python 策略，内容用 `ashare20w_qmt_gbk.py`。
   主图 000300.SH，周期 1 分钟。修改 `ACCOUNT` 为资金账号。
   在 QMT 的 Python 设置里选 3.12。只有退回 3.6 时才用 `get_history_data`，它不返回日期，最后一根日线是不是今天（盘中未走完的K线）由策略每天自动判断：
   取 12 只大盘股的不复权收盘价与行情里的昨收比对，至少 3 只能判断且全部一致才算信号，否则每 5 分钟重试。
   日志会打印判断结果和浦发银行最近 3 天的日期、收盘价，与行情软件核对，确认日期没有错位。
   确认过 QMT 的行为后，也可以把 `DATA_INCLUDES_TODAY` 直接写成 True/False。
4. **空跑**（`DRY_RUN = True`，默认）：运行模式选「模拟」，连续跑几个交易日：
   - 09:20 日志打印信号日和前 20 名，与本地 `verify_qmt_port.py signal` 或本地信号核对
   - 09:31 打印拟卖出、拟买入，带"【空跑未下单】"
5. **正式下单**：核对无误后把 `DRY_RUN` 改为 `False`。先在模拟账户跑，再切实盘。
   与本地 vnpy 版不要同时对同一账户下单。

## 需要在你的 QMT 版本上确认的接口

不同券商的 QMT 版本接口细节可能不同。空跑时注意日志里有没有报错，重点是：

| 用到的接口 | 用途 |
|---|---|
| `ContextInfo.set_universe` + `get_history_data(N, "1d", 字段, 4, False)` | 等比后复权日线（不依赖 pandas；4 = 等比后复权，False = 停牌日也返回、按日历对齐） |
| `ContextInfo.get_stock_list_in_sector("沪深A股")` | 股票池 |
| `ContextInfo.get_stock_name`、`get_instrumentdetail`（`UpStopPrice`/`DownStopPrice`） | ST 判断、涨跌停价 |
| `ContextInfo.get_full_tick`（`lastPrice`/`volume`） | 最新价、当天是否有成交 |
| `ContextInfo.get_trading_dates` | 交易日历（调仓节奏） |
| `get_trade_detail_data(账号, "stock", "position"/"account"/"order")` | 持仓（`m_dOpenPrice` 作为成本价）、资金、委托 |
| `passorder(23/24, 1101, 账号, 代码, 11, 价格, 数量, 策略名, 2, 策略名, ContextInfo)` | 限价买卖，备注为策略名 |

## 防止重复下单

- 10:00 以后才启动的，当天不再检查
- 当天已有备注为策略名的委托（说明盘中重启过），当天不再检查
