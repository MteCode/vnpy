# ashare20w 大 QMT 内置版

下单在大 QMT 的内置 Python 里完成，运行时不读写文件、不连网络。
信号优先用本机外部进程经共享内存送来的（券商 2026-10-29 书面同意，见文末），与 QMT 内自己算的交叉核对。

**运行环境：QMT 官方 Python 3.12**（QMT 更新包，2026-10-27 起提供，自带 numpy/pandas），不支持 3.6。
取数用 `get_market_data_ex`：等比后复权、不填充停牌日，与本地实验室口径相同，带日期。
因子只用标准库 `math` 实现（已与本地 vnpy 表达式逐个核对），全市场约 4600 只，本地计算 2 秒。

| 文件 | 作用 |
|---|---|
| `ashare20w_qmt.py` | 策略本体（UTF-8，仓库里维护这一份） |
| `ashare20w_qmt_paste.py` | **复制粘贴进 QMT 编辑器用**：UTF-8 编码，任何编辑器打开都不乱码，首行声明 gbk（QMT 编辑器按 GBK 保存） |
| `ashare20w_qmt_gbk.py` | GBK 编码副本，用 QMT「导入」功能时用。用 UTF-8 编辑器打开会显示乱码，属正常，**不要从乱码里复制** |
| `make_qmt_copies.py` | 由 UTF-8 源文件生成上面两种副本（改了策略后运行；导出权重时会自动运行） |
| `export_qmt_weights.py` | 把当年因子权重写进策略文件，并生成 GBK 副本 |
| `qmt_env_check2_paste.py` / `_gbk.py` | 在 QMT 里检测接口（Python 版本、股票池、交易日历、日线、全市场取数耗时、只读的持仓/资金/委托字段） |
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
- QMT 的持仓查询不区分策略：账户里的主板、创业板个股都视为本策略持仓（ETF、可转债、科创板等不碰）。
  同一账户可以同时跑交易其他品种的策略，但不能再跑买主板/创业板个股的策略，也不要手动买这类股票
- 策略资金 = 上述持仓市值 + 可用现金，不超过 20 万

## 部署步骤

1. **生成权重**（每年 1 月一次，以及首次部署）：
   ```
   python qmt_builtin/export_qmt_weights.py
   ```
2. **QMT 数据**：「数据管理」→ 补充数据 → 板块数据；沪深 A 股、沪深300 日线（一年以上）。每个交易日收盘后补一次
   （或在设置里开启自动补充）。策略发现最新日线不是上一个交易日时，只做 ST、止损、止盈，不调仓，并在日志里报警。
3. **新建策略**：模型研究 → 新建 Python 策略，打开 `ashare20w_qmt_paste.py` 全选复制、粘贴进去。
   Python 版本选 3.12，主图 000300.SH，周期 1 分钟。在运行界面选择资金账号（`ACCOUNT` 留空即用界面选的）。
   日志会打印浦发银行最近 3 天的日期和收盘价，与行情软件核对。取数失败时每 5 分钟重试。
4. **空跑**（`DRY_RUN = True`，默认）：运行模式选「模拟」，连续跑几个交易日：
   - 09:20 日志打印信号日和前 20 名，与本地 `verify_qmt_port.py signal` 或本地信号核对
   - 09:31 打印拟卖出、拟买入，带"【空跑未下单】"
5. **正式下单**：核对无误后把 `DRY_RUN` 改为 `False`。先在模拟账户跑，再切实盘。
   与本地 vnpy 版不要同时对同一账户下单。

## 需要在你的 QMT 版本上确认的接口

不同券商的 QMT 版本接口细节可能不同。空跑时注意日志里有没有报错，重点是：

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

## 共享内存通道（外部进程 ⇄ QMT 内置策略，2026-10-29 券商书面同意后加入）

`shm_channel.py`：Windows 命名共享内存（`mmap(-1, size, tagname=...)`，由分页文件支撑、不落盘），只用标准库。
两个单向通道，各 4MB：`Local\ashare20w_q2x`（QMT → 外部）、`Local\ashare20w_x2q`（外部 → QMT）。

- 单写者、"最新值信箱"，不是队列：每条消息是完整状态（JSON），读者只取最新一份，漏掉中间版本不影响结果
- seqlock + crc32：写入中（seq 为奇数）或内容不完整的读不到；写者中途退出不会留下半条消息
- QMT 内置策略不能 import 本地模块：`SHM-BEGIN/SHM-END` 段由 `make_qmt_copies.py` 原样嵌入 QMT 侧文件，测试保证两边一致
- 只要有一方还开着，映射就一直在；两边都退出后内容消失

| 文件 | 作用 |
|---|---|
| `shm_channel.py` | 通道实现；单独运行是外部端探测程序（前台，每秒写心跳、打印 QMT 消息） |
| `qmt_shm_probe_paste.py` / `_gbk.py` | QMT 侧探测：检查 mmap 等模块能否导入、能否打开命名内存，与外部端互发 20 次，只打印 |
| `test_shm_channel.py` | 往返、半条消息、损坏、超长、跨进程、嵌入代码一致性 |

探测步骤：
1. 本地前台运行 `python qmt_builtin/shm_channel.py`
2. QMT 新建 Python 策略，粘贴 `qmt_shm_probe_paste.py`，主图 000300.SH、周期 1 分钟，点「运行」
3. QMT 日志应有"收到外部第 N 条"，外部端应有"收到 QMT 第 N 条"

探测通过之前不要部署带共享内存的 `ashare20w_qmt.py`：QMT 的导入钩子如果拦了 `mmap`，策略会整个加载失败。

### 外部算信号、QMT 下单

```
15:40 QMT ashare20w_qmt.py ──(SHM_BARS：最近10天全市场日线、交易日历、证券简称)──> qmt_signal_bridge.py
                                                   与实验室重叠日比对 → 写实验室 → run_daily_signal.py（ST刷新+交叉核对、重算、校验、原子替换）
09:20 QMT 读 SHM_SIGNAL <──(全市场得分，信号日 = 上一交易日)───────────────────── 发送最新一期信号
      与自己算的信号比：排名相关 ≥ 0.95 用外部的；< 0.95 当天不调仓；外部信号没有/信号日不对/只数不够 → 用自己算的
```

- 收盘后、开盘前没有 K 线推送：QMT 侧用 `ContextInfo.run_time` 每 60 秒触发一次（非交易日什么都不做）
- 15:40 当天日线不到 90%：先用 `download_history_data` 补缺的，仍不够就打印提示、5 分钟后再试
- 桥：前台运行、单实例；与实验室重叠日的收盘价、成交量不一致就整批不写（复权基准或单位不同会让因子静默失效）；
  失败只记日志，QMT 次日用自己算的信号。日志在 `<lab>/log/qmt_bridge_<日期>.log`
- 外部信号同样剔除 ST（实验室训练按时点 ST 区间剔除，QMT 侧再按当前简称剔除一次）、剔除科创板
- 默认 `EXTERNAL_SIGNAL = False`（只用 QMT 内自己算的信号）；探测通过、桥运行起来后再改 True

| 文件 | 作用 |
|---|---|
| `qmt_signal_bridge.py` | 外部信号桥（本地前台运行，一直开着） |
| `test_qmt_signal_bridge.py` | 消息转K线（手→股、不复权价）、重叠比对、信号消息、两边格式一致 |
