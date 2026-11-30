# 5 万 A 股因子研究流程

本目录把现有因子库、滚动权重和 vn.py A 股事件引擎组织为可重复的研究流程。技能文件提供方法约束，实际计算由这些 Python 模块完成。没有调用 QMT 登录、下单、启动或停止接口。

2026-11-30 完成的全矩阵结果见 [RESULTS.md](RESULTS.md)。外部实验目录另保留逐笔成交、逐日账本、源码快照、PNG/交互曲线和审阅压缩包。

## 一条命令运行

在仓库根目录：

```powershell
.venv/Scripts/python.exe examples/alpha_research/ashare_multi_factor/research_5w/pipeline.py --output D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v2
```

流程包括：8 因子重算 → 扩展/滚动年度权重 → 市值控制 → 同库信号消融 → 46 次严格 vn.py 回放 → 2 次 QMT 补仓时序对照 → 独立成交审计 → 报告、图表和审阅包。输入为现有 `ashare10y_v2` 实验室及其 `factor_lib/qlib_cn_v3` 缓存。实验方案固定在 [STUDY.md](STUDY.md)。

完成的回放逐项保存，重启按同一源码校验恢复；源码变化需要新输出目录。数据文件发生变化时最终校验失败，不能把混合版本结果当作一份研究。日期覆盖不足、回放异常、负现金、买入 ST、记账不一致、非整手买入或 T+1 违规均不能通过最终核验。

已有 46 次回放完成后，仅做最终核验和报告：

```powershell
.venv/Scripts/python.exe examples/alpha_research/ashare_multi_factor/research_5w/pipeline.py --finalize-only --output D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v2
```

## 模块

| 模块 | 作用 |
| --- | --- |
| factor_audit.py | 8 个因果因子、可估值标签、分段 IC、HAC、BH、多相位分组及相关性 |
| weight_diagnostics.py | 每年扩展/3 年滚动重拟合，标签边界剔除与权重漂移 |
| size_audit.py | 控制时点流通市值后的偏 RankIC；不伪称行业中性化 |
| research.py | 固定试验登记、同版本信号控制、逐日覆盖、46 次回放、源码快照 |
| engine.py | 固定资金上限、虚拟风控净值、列式行情复用、现金与日结账本核对 |
| strict_engine.py | 成交日真实股数取整，逐单检查费用、现金、单票和总预算 |
| timing_control.py | 离线调用 QMT 卖出计划纯函数，检验前日排名、同日先卖后买的时序差异 |
| execution_audit.py | 对原始日线核对量、真实股数、T+1、末期持仓和无报价估值敏感性 |
| report.py | 全部方案报告、逐年/起点/成本/消融表、资金曲线 PNG 和交互 HTML |
| pipeline.py | 各阶段串联、数据版本检查、来源记录和审阅压缩包 |

## 数据与结论的边界

归档两段信号只到 2026-11-05，本轮不把行情更晚的日期冒充策略覆盖。2019–2026 都曾参与历史研究，因此只能作为历史复核；不能重命名为全新的独立测试。注册表有 117 个因子，本轮明确只重算 8 个基础因子，未声称重训所有因子或替换实盘 41 个权重。

初始账户资金 5 万，后续新增投资预算仍受 5 万上限；利润留在账户，不无限放大持仓。现金权益曲线和按部署资金计算的风控净值分别记录。日线开盘是 09:31 的代理，不是终端逐笔成交；客户费率、盘口和摘帽历史窗口仍有终端校准工作。原始与市值控制检验、已用历史筛选偏差和标签删失在报告中披露。

首轮实现的整手审计例外及修正见 [EXECUTION_REVISION.md](EXECUTION_REVISION.md)。`systematic_5w_v1` 仅保留为旧执行实现对照，最终报告使用 `systematic_5w_v2` 的严格结果，两个目录不混合挑选收益。

## 测试

```powershell
.venv/Scripts/python.exe -m pytest examples/alpha_research/ashare_multi_factor/research_5w/test_research.py -q
```

新增测试覆盖日期缺口、节假日、5 万预算、行情列式存储等价、虚拟净值、未来数据不变性、HAC/BH、年度标签剔除、市值控制、除权整手、连续买入的资金占用及同日补仓的时序。配合既有因子库、滚动训练、ST、撮合、风控和 QMT 资金单元测试，本轮相关检查合计 181 项通过。
