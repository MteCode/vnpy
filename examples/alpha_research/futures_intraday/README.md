# 5 万元期货日内策略：vn.py + QMT

**多品种组合回测**　双击 [run_portfolio.cmd](run_portfolio.cmd) 打开 vn.py 和“期货组合回测”窗口。查看[运行方法、回测口径及结果](PORTFOLIO.md)。该入口只做离线研究。

已下载真实螺纹钢分钟数据，已在 vn.py 完成回测并入库，已生成共享信号逻辑的 QMT 内置 Python 策略。**首版样本外亏损，不合格，不能据此上线实盘。** QMT 终端委托回报尚未验证。

最新进展：按用户要求暂停 QMT 接入，先研究策略。已补齐豆粕数据，完成预先确定的 12 种规则 × 2 个品种开发期比较，24 个组合均未通过筛选；豆粕后 111 日没有用于策略绩效比较。详见 [第二轮结果](ROUND2_RESULTS.md) 与 [本轮预先固定的规则](RESEARCH_ROUND2.md)。

模型训练：已完成一个包含 21 个特征的 LightGBM 30 分钟收益回归模型，并保存模型、元数据和独立推理入口。验证期预测幅度不足以覆盖研究成本，两品种均未触发交易，未进入后 111 日评估。详见 [模型训练结果](MODEL_RESULTS.md) 与 [模型研究方案](MODEL_STUDY.md)。

后续训练：固定岭回归已完成并保存，见 [岭回归结果](RIDGE_RESULTS.md)。已从 GitHub 审阅安装 10 个 ML4T 技能，来源、许可证和适配说明见 [金融研究工具](FINANCIAL_TOOLS.md)。据此完成 25 特征市场状态随机森林三折滚动训练，见 [专项训练结果](REGIME_RESULTS.md)；生成的独立 vn.py CTA 回测策略与批量回放在 9,000 根分钟、720 次预测上完全一致。这些模型均未通过含成本的交易门槛，豆粕后 111 日继续隔离。

最新第六轮：完成直接预测含止损、止盈和时间退出的净利润模型，三折多空各一个，共 6 个森林。48 个实际行情单笔标签与严格 vn.py 成交/费用一致；验证期所有候选净利润预测仍为负，无实际策略交易。详见 [本轮结果](OUTCOME_RESULTS.md) 与 [预登记方案](OUTCOME_STUDY.md)。保存最终双模型和独立推理入口，没有替换此前 GUI 策略或启动账户。

## 已有数据

- 来源：天勤 EDB 公开 HTTPS 接口，无需账户或 token。只读取公共行情，不连接交易账户。
- 请求区间：2025-12-01 至 2026-11-27；实际完整区间：**2025-12-01 至 2026-11-13**。最后 14 个自然日的数据未覆盖，不能把请求截止日当成实际截止日。
- 231 个完整日盘，**51,975 根 1 分钟 K 线**；原始下载包含夜盘，首版仅保留完整日盘。
- 实际合约：rb2601、rb2605、rb2610、rb2701，按前一已观测交易日的成交量选次日执行合约，换月前平仓，不把主连当作能成交的价格。
- 每日应有 225 根：09:01–10:15、10:31–11:30、13:31–15:00，数据入研究引擎时使用分钟结束时间。
- EDB 原始时间是分钟开始时间；导入 vn.py 原生数据库时保留开始时间，策略通过 `bar_timestamp=start` 转成结束时间计算信号。
- 标准化数据：`data/edb_rb/bars.parquet`；原始分块和响应 SHA256：`data/edb_rb/raw/`；逐日映射与覆盖：同目录 `execution_mapping.parquet`、`coverage.csv`、`download_summary.json`。

已导入本机 vn.py 数据库 `C:/Users/51453/.vntrader/database.db`，策略安装在 `C:/Users/51453/strategies/vnpy_intraday_channel.py`。导入记录在 `output/vnpy_installation.json`。数据库原有的 ETF 日线仍在。

| 合约 | 导入根数 | 实际日盘范围 |
| --- | ---: | --- |
| rb2601.SHFE | 450 | 2025-12-01 至 12-02 |
| rb2605.SHFE | 18,225 | 2025-12-03 至 2026-04-07 |
| rb2610.SHFE | 22,725 | 2026-04-08 至 09-01 |
| rb2701.SHFE | 10,575 | 2026-09-02 至 11-13 |

## 策略规则

类名 `IntradayChannelStrategy`，固定规则在读取绩效前确定，没有根据样本外结果重新调参：

- 已结束的 1 分钟收盘突破此前 20 根最高/最低价，20 根均价与 60 根均价方向一致，成交量不低于此前 20 根均量时，开多/开空一手。
- 收盘观察到反向穿越 20 根均价、亏损达到 10 跳、持有达到 30 根，发出平仓指令；上午休市、午休、收盘前 5 分钟发出平仓指令。
- 总预算不超过 50,000 元，一次一手；一手保证金最多占策略权益 30%，一笔计划风险最多 0.5%；当日亏损达到日初策略权益 1% 后停止开仓。
- 每个交易间歇后重新预热。没有足够数据、预算不足、旧委托尚未结束时不新增委托；不在同一动作里平仓再反手。
- 仅支持螺纹钢日盘。股指期货尚未完成这套资金约束下的研究，不能直接换代码就运行；夜盘也不在第一版范围内。

`shared_core.py` 是共用信号源。vn.py 和 QMT 交付文件嵌入同一段代码，并记录 SHA256，不依赖 QMT 导入外部本地模块。两边输入相同的已结束分钟和账户/持仓状态时，信号一致；真实成交、回报时延会造成后续状态差异。

## 实测回测结果

正式结果来自 `run_portable_backtest.py`，使用 vn.py CTA 策略接口和研究执行引擎：信号后最早下一分钟开盘成交，最多偏离信号收盘 3 跳；平仓失败不会伪造成交。无真实涨跌停价格时保留 NaN，并保守拒绝所有一价 K 线；这仍不等于完整的涨跌停/排队模型。

研究假设：客户保证金率 20%；开仓和平今各 12 元/手；单边 1 跳不利滑点。**这些是研究假设，不是已核实的国金客户费率。** 实盘设置需要替换为实际客户参数。

| 区间 | 交易日 | 完整交易 | 扣费后盈亏 | 收益率 |
| --- | ---: | ---: | ---: | ---: |
| 开发观察：2025-12-01 至 2026-06-02 | 120 | 73 | -3,302 元 | -6.60% |
| 留出检查：2026-06-03 至 11-13 | 111 | 64 | -3,236 元 | **-6.47%** |
| 留出检查，手续费与滑点加倍 | 111 | 64 | -6,052 元 | -12.10% |

完整结果：`output/portable_backtest/summary.json`，以及各段逐日盈亏和逐笔成交 CSV。当前留出段不足 240 个交易日，真实客户费率、历史涨跌停、盘口和终端回报也未完成核对，`qualified_for_live=false`。工程可运行不代表策略有收益优势。

## 在 vn.py 中运行

在仓库根目录执行：

```powershell
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/run_portable_backtest.py
```

这是复现上表精确研究口径的入口，跨合约逐日换月并核对策略现金账本和 vn.py 盈亏。

若需要图形界面：

```powershell
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/run_vnpy_backtester.py
```

界面选择 `IntradayChannelStrategy`，例如 `rb2701.SHFE`、1 分钟、2026-09-02 至 2026-11-13，初始资金 50000、合约乘数 10、最小价格变动 1、滑点 1、手续费率 0。该启动器按策略的 `open_fee` / `close_today_fee` 参数单独记固定手续费，策略默认各 12 元；GUI 中的比例手续费字段不适用本策略。参数 `bar_timestamp` 保持 `start`。

GUI 使用 vn.py 原生撮合逻辑，主要用于交互查看单合约；上表使用的更严格下一开盘成交、资金拒单、跨合约组合核算仍以命令行入口为准。无需配置在线 datafeed 即可读取已导入的数据。

若换电脑或需要重新安装/下载：

```powershell
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/download_edb.py
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/install_vnpy.py
```

下载有分块缓存，空响应也会保留以审计本次缺失。若要重试缺失分块，需要先另存输出目录或显式处理对应缓存，不能把旧空缓存当成源站已永久没有数据。

## QMT 接入文件

交付目录 `output/delivery/`：

- `futures_intraday_qmt_gbk.py`：QMT 导入用的独立 GBK 文件。
- `futures_intraday_qmt_paste.py`：UTF-8 打开复制粘贴到 QMT 编辑器用，不用导入方式读取此文件。
- `vnpy_intraday_channel.py`：vn.py 独立策略文件。
- `qmt_settings.template.json`：期货合约和客户参数模板，不含账户凭证。
- `manifest.json`：共用核心和各文件校验值。

QMT 源文件位于 `../ashare_multi_factor/qmt_builtin/futures_intraday_qmt.py`，已加入现有 `make_qmt_copies.py`，但不会套用股票策略保存的账号。资金账号来自模型交易界面注入的 `account`，使用 `FUTURE` 类型核对账户、持仓、委托和成交。

接入配置（只有在后续研究合格并准备由用户启动时使用）：

1. 将参数模板复制为本目录 `data/qmt_settings.json`。核实当前实际合约、国金客户保证金率、开仓和平今手续费、QMT 分钟时间语义，然后设 `broker_parameters_confirmed=true`；模板的假设数值不得当作客户已核实值。
2. QMT 选 Python 3.12，导入 GBK 交付文件。会下单的策略只使用“模型交易”中的“实盘”运行模式，由用户启动；`DRY_RUN=False`。
3. 先由用户停止旧实例，只保留一个实例。代码另有账户/合约文件锁，防止同机重复实例；跨机器、跨目录启动仍需用户管理。
4. 设置界面主图为同一实际期货合约、1 分钟周期，绑定期货账户。源文件不含密码，也不需要把账号或密码写入仓库。

QMT 代码使用期货六键：0 开多、3 开空、2 平今多、5 平今空，也可识别意外昨仓并使用 1/4 平昨指令。下单后 10 秒核对具体备注的委托是否有柜台编号/已报状态，未确认则报警并停止新开仓；等待未知结果时不会再次报同一笔单。未成交委托只撤一次，并等待撤单回报后再决策。重启遇到已有持仓、旧活动委托或缺失本地账本会要求人工核对。

这部分已做函数级接口测试，**没有在用户 QMT 终端完成真实委托验证，也没有启动实盘**。断线、客户端停止、数据停更时无法保证按计划平仓；本地风控不是交易所托管止损。

## 验证与生成

```powershell
.venv/Scripts/python.exe -m pytest examples/alpha_research/futures_intraday -q
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/build_delivery.py
```

当前 71 项测试通过，覆盖无未来数据、分钟起止转换、预算拒单、费用与滑点账本、跨合约平仓、共用信号一致性、期货开平仓映射、重复成交去重、未报入柜台暂停开仓、撤单确认、模型序列化、整日隔离、流式策略预测，以及成本后标签与下一开盘成交的一致性。API 测试使用测试对象，不触及真实账户。

另保留 `research.py` 的四候选滚动研究框架（120 日训练、40 日验证、40 日测试），本次交付的是固定通道规则，未把机器学习训练结果用于实盘。旧的 Tushare 检查记录在 `output/tushare_probe/`：日线可用，当前 token 无 `ft_mins` 权限。

数据、输出和本地配置均被 Git 忽略。现有 A 股策略运行参数未改；只扩展副本生成器以支持新的期货文件。

## 接口来源

- [信易 EDB 免费数据说明](https://forum.shinnytech.com/question/26446/)
- [迅投期货开平仓枚举](https://dict.thinktrader.net/innerApi/enum_constants.html)
- [迅投委托与账户查询](https://dict.thinktrader.net/innerApi/trading_function.html)
- [vn.py CTA 回测模块](https://www.vnpy.com/docs/cn/community/app/cta_backtester.html)
