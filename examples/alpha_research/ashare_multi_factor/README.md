# A股多因子策略

基于 `vnpy.alpha` 模块实现的A股日频多因子选股策略，包含完整的
"行情数据 → 因子计算 → 信号合成 → 策略回测 → 绩效分析" 流程。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `download_data_qmt.py` | **miniQMT（迅投xtquant）** 数据下载，支持全市场 |
| `download_data_tushare.py` | **tushare pro** 数据下载，支持全市场和历史成分股 |
| `download_data_baostock.py` | baostock 数据下载（免费无需注册，可用于交叉校验） |
| `download_common.py` | 代码转换、**成交量/成交额单位标定**、全市场股票池构造 |
| `ashare_dataset.py` | A股多因子数据集，43个量价因子 + 因子方向先验 |
| `factor_signal.py` | 规则法（打分法）多因子合成，支持等权和IC加权 |
| `ashare_strategy.py` | A股多因子选股策略，适配T+1、涨跌停、整手等交易规则 |
| `run_backtesting.py` | 研究与回测主程序（命令行） |
| `run_trader.py` | 启动带 Alpha 回测界面的 VeighNa Trader |
| `vnpy_alphabacktester/` | VeighNa Trader 图形界面应用 |
| `risk_manager.py` | 风控模块：个股止损 + 组合回撤控制 |
| `generate_demo_data.py` | 模拟数据生成器，**仅用于无数据源时自测代码能否跑通** |

## 快速开始

```bash
pip install "vnpy[alpha]"
```

### 推荐方案：tushare 取成分股 + miniQMT 取日线

miniQMT 的日线是本地数据，读取快、质量好；但**标准版客户端拿不到历史成分股**
（原因见下）。tushare 的 `index_weight` 接口有真正的历史成分，两边配合最合适，
而且只用 tushare 拉成分股很省积分。

```bash
set TUSHARE_TOKEN=你的token && python download_data_tushare.py --components-only --lab ./lab/csi300
```

```bash
python download_data_qmt.py --universe index --index 000300.SSE --lab ./lab/csi300
```

```bash
python run_backtesting.py --lab ./lab/csi300
```

### 全市场

```bash
python download_data_qmt.py --universe all --lab ./lab/ashare --start 2018-01-01
```

```bash
python run_backtesting.py --lab ./lab/ashare --universe ASHARE --index 000300.SSE
```

全市场没有指数成分的概念，脚本用**每只股票实际的K线起止日期**界定它何时在股票池中，
上市前和退市后都不计入，这样既不凭空捏造成分，也能正确处理次新股和退市股。
股票池键名固定为 `ASHARE`，基准指数仍用 `--index` 单独指定。

注意 QMT 的 `沪深A股` 板块（约5200只）**只包含当前仍在上市的股票**，
已退市的不在其中，仍有幸存者偏差。要拿到完整股票池（含退市股）：

```bash
set TUSHARE_TOKEN=你的token && python download_data_tushare.py --universe all --lab ./lab/ashare
```

`stock_basic` 会同时取上市（L）、退市（D）、暂停上市（P）三种状态。

### 其他数据源

```bash
python download_data_tushare.py --lab ./lab/csi300 --universe index    # 全部用tushare
python download_data_baostock.py --lab ./lab/csi300                    # 免费，无需注册
```

## 图形界面

vnpy 自带的图形回测器 `vnpy_ctabacktester` 装不下这个策略，源码里两处硬约束：

```python
def run_backtesting(self, class_name: str, vt_symbol: str, ...)   # 只接受单个合约
and issubclass(value, CtaTemplate)                                # 只收录 CtaTemplate 子类
```

`vnpy_portfoliostrategy` 虽然支持多合约，但它的界面只有实盘策略管理，没有回测界面。
所以这里按 `BaseApp` 规范自己做了一个 `vnpy_alphabacktester`：

```bash
python run_trader.py
```

启动后在菜单栏「功能」→「Alpha回测」打开。左侧配置参数，右上看统计指标，
右下看资金曲线和回撤，底部是日志。回测跑在后台线程里，界面不会卡死。

界面**只负责回测**，读取已保存的信号：全市场的因子计算要跑一个多小时，
放进界面既会卡住操作，也没必要每次调个持仓数就重算一遍。分工是

```bash
python run_backtesting.py --lab ./lab/ashare --universe ASHARE   # 算因子、存信号
python run_trader.py                                             # 界面里反复调参
```

### 一个容易踩的坑

`MainEngine` 初始化时会执行 `os.chdir(TRADER_DIR)`（见 `vnpy/trader/engine.py:99`），
把工作目录切到 `.vntrader` 所在目录，没有的话就切到用户主目录。
所以 app 里的相对路径不能按当前工作目录解析，否则会指到用户主目录去。
`engine.py` 在模块导入时（早于 `MainEngine` 构造）记下启动目录来解析相对路径。

## 三个必须知道的数据坑

这三个问题都**不会报错**，只会让因子静默失效。

### 1. miniQMT 拿不到历史成分股

标准版 miniQMT 客户端实测结果：

* `xtdata.download_history_data("", "stocklistchange", ...)` 报错 `function not realize`
* `xtdata.get_stock_list_in_sector("沪深300", date)` **无视 date 参数**，
  `20200102` 与今天返回的 300 只**完全相同**（差异数 0）

真实沪深300每年调整约 10%，对比 tushare/baostock 的历史成分，2018年初与2026年
首尾两期的差异达 **288/300**。用当前成分回测历史 = 严重的幸存者偏差。

所以 `download_data_qmt.py --universe index` 会**拒绝**用 QMT 的当前成分冒充历史，
必须先由 tushare（或 baostock）提供成分股数据。

### 2. 复权

三个下载脚本都强制使用**后复权**（QMT `dividend_type="back"`、tushare `adj="hfq"`、
baostock `adjustflag="1"`）。用不复权数据的话，除权日会出现虚假暴跌，
反转类和波动率类因子会被严重污染。

### 3. 成交量/成交额的单位标定必须用不复权数据

各数据源单位不一致，搞错会让 Amihud 非流动性、成交额、vwap 相关因子全部失效。
`download_common.calibrate_units` 用 `(成交额/成交量)/收盘价` 的比值在候选组合中匹配，
但**必须喂不复权数据**——后复权把价格按复权因子放大（600000 在 2024-01-02 真实价
6.60 元、后复权价 97.55 元，因子 14.8 倍），而成交额始终是真实金额。实测：

| 数据源 | 不复权比值 | 后复权比值 | 真实单位 |
| --- | --- | --- | --- |
| baostock | **1.00** ✓ | 0.08 ✗ | 股 / 元 |
| miniQMT | **100.29** ✓ | 6.79 ✗ | 手 / 元 |
| tushare | **0.10** ✓ | — | 手 / 千元 |

标定结果会与数据源文档声明的单位交叉核对，不一致时告警。

## 因子库

43个因子全部只依赖日线量价数据（`open/high/low/close/volume/turnover/vwap`），
不需要财务数据，分为七大类：

| 类别 | 因子 | 逻辑 |
| --- | --- | --- |
| 动量反转 | `ret_1/5/10/20/60/120`、`mom_120_20`、`sharpe_mom_20` | A股短周期反转显著，中长周期存在弱动量 |
| 波动率 | `vol_5/20/60`、`amp_20`、`max_ret_20`、`min_ret_20`、`updown_vol_20` | 低波动异象、彩票效应 |
| 流动性 | `ln_amount_20`、`amount_ratio_5`、`volume_ratio`、`illiq_20`、`vstd_20` | 成交额是市值和关注度的代理，Amihud非流动性溢价 |
| 量价关系 | `corr_pv_20`、`corr_rv_20`、`wvma_20` | 价格变动是否有成交量支撑，换手拥挤度 |
| 趋势技术 | `bias_5/20/60`、`rsv_20`、`slope_20`、`rsqr_20`、`resi_20`、`rsi_14`、`up_ratio_20` | 均线乖离回归、趋势方向与趋势质量 |
| 日内形态 | `kmid`、`klen`、`kup`、`klow`、`gap_20`、`intraday_20`、`cvwap`、`cvwap_20` | 隔夜/日内收益分解、收盘收益与成交均价收益之差 |
| 市场风险 | `beta_60`、`corr_mkt_60`、`ivol_60` | 低Beta异象、低特质波动率 |

标签为 `ts_delay(close, -6) / ts_delay(close, -1) - 1`，即T+1收盘到T+6收盘的收益率。
之所以从T+1而不是T日算起，是因为回测引擎在T日收盘发单、T+1日开盘撮合，
标签必须与实际可执行的交易时点对齐，否则会引入前视偏差。

### 写因子时要避开的两个陷阱

* **整型陷阱**：比较运算（如 `close > ts_delay(close, 1)`）返回的是整型列，
  直接套 `ts_mean` 会做整数运算恒等于0，必须先乘 `1.0` 转成浮点。
  vnpy内置 `Alpha158` 的 `cntp_*` / `cntn_*` / `cntd_*` 共15个因子正是这个写法，实际值恒为0。
* **vwap量纲陷阱**：`AlphaLab.load_bar_df` 中 `vwap = turnover / volume` 是原始价格量纲，
  但 `open/high/low/close` 随后被除以首日收盘价做了归一化，两者量纲不一致。
  所以不能写 `close / vwap`（那实际在度量股票的初始价位），本项目的 `cvwap` 改用
  收盘收益与vwap收益之差。`Alpha158` 的 `vwap_0 = vwap / close` 有同样问题。

## 信号合成

### 规则法（默认，`--signal score`）

传统多因子打分法，无需训练模型：

1. 每个因子做横截面排序归一化，映射到 `[-0.5, 0.5]`，消除量纲差异和异常值影响
2. 确定因子权重
   * `--weighting ic`（默认）：在**训练集**上计算每个因子的RankIC，用IC作为权重，
     方向和权重完全由数据决定，并剔除IC绝对值低于阈值的因子
   * `--weighting equal`：使用 `FACTOR_DIRECTIONS` 中的方向先验等权合成
3. 加权求和得到综合打分

`FACTOR_DIRECTIONS` 中的方向是业界对A股的常见先验（短期反转、低波动、低关注度、
彩票效应、低Beta等），**不保证在任意样本区间都成立**。建议先用
`factor_signal.calculate_factor_ic()` 在自己的数据上检验一遍。

### 机器学习法（`--signal model`）

用LightGBM拟合因子与未来收益之间的非线性关系，训练集训练、验证集早停、测试集预测。
也可以换成 `vnpy.alpha.model.models` 下的 `LassoModel` 或 `MlpModel`。

## 策略逻辑

`AShareMultiFactorStrategy` 是纯多头策略，采用"缓冲区 + 分批淘汰"的调仓方式，
相比每期全部重构组合可以显著降低换手率：

1. 每 `rebalance_days`（默认5）个交易日调仓一次
2. **卖出**：已调出股票池的持仓优先卖出；排名跌出 `top_k * buffer_ratio`
   （默认10×1.5=15名）的持仓中，每期最多淘汰排名最差的 `n_drop`（默认2）只
3. **买入**：按信号排名从高到低补足到目标持仓数，等权配置
4. 非调仓日只做风控检查，目标仓位与实际持仓保持同步，不产生多余交易

### 持仓数由资金规模反推，不是写死的

券商普遍有 5 元最低佣金，万五费率下对应 1 万元委托。低于这个金额实际费率就更高：
3000 元的单子收 5 元等于千分之 1.7，是名义费率的 3.3 倍。所以

```
实际持仓数 = min(top_k, 资金 × cash_ratio ÷ min_order_value)
```

10 万本金按 `top_k=10` 直接算每笔只有 9500 元，会被最低委托门槛全部拒掉、
**策略一笔都不成交且不报错**，因此自动降到 9 个仓位、单票 10555 元。

还有两处相关处理：

* 买入数量向下取整到整手后金额可能跌破门槛（预算 10555、股价 30 元 → 3 手 = 9000），
  差不多一半价位区间会被拒。**不够就补一手**，以可用资金和权重上限为界。
* 小资金下权重上限与最低委托会直接冲突（5 万本金要满足每笔 1 万，单票必占 20% > 15%）。
  最低委托是券商硬约束、权重上限是自设偏好，因此前者优先，并告警暴露实际集中度。

## 风控

`risk_manager.RiskManager` 分两层。

**个股层**：浮亏超过 `stop_loss`（默认 −15%）立即卖出，不等调仓日。

**组合层**：

| 回撤 | 动作 |
| --- | --- |
| > `reduce_drawdown` | 正常 |
| `reduce_drawdown` ~ `max_drawdown` | 持仓数减半，**仍可开仓** |
| ≤ `max_drawdown` | 清空全部持仓 + 冷静期 |

两个容易写错、都已用测试锁住的地方：

* **冷静期结束必须以当前净值重置峰值**。不重置的话回撤永远停在触发状态，策略再也恢复不了。
* **降仓档不能禁止开仓**。走出回撤需要持仓，只减不增会形成单向棘轮。
  实测这个 bug 让成交笔数从 520 骤降到 102、收益从 +67.71% 变成 −16.37%，
  回撤反而从 −7.34% 恶化到 −12.47%，风控让收益和回撤同时变差。

### 实测代价（10万本金、全市场、2024-01~2026-09）

| 配置 | 总收益 | 最大回撤 | Sharpe |
| --- | --- | --- | --- |
| 无风控 | 67.71% | −26.53% | 1.04 |
| 仅个股止损 | 60.07% | −23.85% | 1.01 |
| 仅组合回撤 | 48.64% | −21.26% | 0.95 |
| 两者都开（−15%） | 46.25% | −18.15% | 0.96 |
| 两者都开（−12%） | 66.96% | −14.27% | 1.23 |
| 基准沪深300 | 33.10% | −15.66% | 0.67 |

**设 −15% 实际会跑到 −18.15%**：日线风控只能收盘判断、次日开盘执行，中间会跳空，
跌停和停牌还卖不掉。要真打到 15% 得设 −12%。

而且实际回撤有个 **14~16% 的地板**：阈值扫描里 −0.08 到 −0.11 四档的实际回撤
全是 −15.91%，完全相同——那笔回撤是日线风控根本拦不住的。

**不要按收益挑阈值。** 扫描中 −0.10 跑出 110.51%、−0.15 只有 46.25%，看似越紧越好，
但相邻阈值差 30-50 个百分点且存在非单调（−0.12→−0.13、−0.18→−0.20 都反弹），
风控全程只触发 1-3 次，这种差异就是路径运气。

### A股交易规则适配

| 规则 | 实现 |
| --- | --- |
| T+1 | 回测引擎T日收盘发单、T+1日开盘成交，叠加 `min_days` 最短持有期约束（默认5个交易日）|
| 涨跌停 | 涨停不买、跌停不卖；按板块区分涨跌幅上限：主板10%、创业板/科创板20%、北交所30% |
| 一字板 | `high == low` 的K线不参与买入 |
| 停牌 | 当日没有K线推送或成交量为零的股票不参与交易 |
| 最小交易单位 | 买入数量向下取整到100股（一手），用 `floor_to` 而非四舍五入，避免超出可用资金 |
| 流动性 | 日成交额低于 `min_turnover`（默认500万）的股票不买入 |
| 交易成本 | 买入佣金万五，卖出佣金万五 + 印花税千一，在合约配置中设置 |

## 主要参数

```bash
python run_backtesting.py --help
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--lab` | `./lab/csi300` | 数据目录 |
| `--universe` | 同 `--index` | 股票池键名，全市场用 `ASHARE` |
| `--index` | `000300.SSE` | 基准指数，用于计算超额收益 |
| `--signal` | `score` | 信号合成方式，`score` 规则法 / `model` LightGBM |
| `--weighting` | `ic` | 规则法的加权方式，`ic` / `equal` |
| `--train/--valid/--test` | 2018–2022 / 2023 / 2024–2026 | 样本划分 |
| `--exclude-boards` | `star,bse` | 排除板块，科创板北交所开户需50万资产+2年经验 |
| `--capital` | 100000 | 初始资金 |
| `--top-k` | 10 | 目标持仓数量上限（实际由资金规模反推） |
| `--n-drop` | 2 | 每次调仓最多淘汰数量 |
| `--rebalance-days` | 5 | 调仓周期 |
| `--min-days` | 5 | 最短持有天数 |
| `--min-order-value` | 10000 | 单笔委托最小金额 |
| `--stop-loss` | -0.15 | 个股止损线，0表示关闭 |
| `--max-drawdown` | -0.15 | 组合清仓线 |
| `--reduce-drawdown` | -0.10 | 组合减仓线 |
| `--use-saved-signal` | — | 跳过因子计算，复用已存信号 |
| `--export-charts` | — | 导出图表HTML的目录 |
| `--workers` | 4 | 因子计算并行进程数 |

## 已知限制

* **冲击成本**只用 `price_add`（默认2%的委托价格偏移）粗略近似，大资金在小盘股上的
  实际冲击会明显更高。
* **ST股票的5%涨跌幅**无法仅凭行情数据识别，代码按10%处理。
  tushare 的 `daily_basic` 和 baostock 的 `isST` 字段可以拿到ST标记，
  需要的话可以在下载阶段剔除。
* **除权日的vwap**：后复权只调整了价格，成交额仍是原始金额，所以除权当日
  `cvwap` 会有一次跳变。之所以不把成交额一起复权，是因为 Amihud 因子和流动性
  过滤需要真实的成交金额。20日均值已能稀释这个影响。
* **成分股按月采样**：成分调整发生在月中时，最多有一个月的误差。
* 未处理的还有：新股上市初期的异常波动、退市风险警示。

## 用模拟数据自测

没有任何数据源时，可以先验证代码能否跑通：

```bash
python run_backtesting.py --lab ./lab/demo --generate-demo
```

`generate_demo_data.py` 刻意植入了短期反转和低波动溢价，**回测必然赚钱**，
它只用来验证流程，绝不能用于评估策略表现。往已有真实数据的目录写模拟数据会直接报错。
