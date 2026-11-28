# GitHub 期货研究技能安装与使用记录

已从 [ML4T Skills](https://github.com/ml4t/skills/tree/691857537a0c8befc11dc2f2ad7a458b7c7e801c) 审阅安装 10 个技能。许可证 Apache-2.0，固定提交 `691857537a0c8befc11dc2f2ad7a458b7c7e801c`。安装器使用 Codex 自带的 `skill-installer`；本机安装位置是 `C:/Users/51453/.codex/skills/ml4t-*`。每个目录保留 LICENSE、SOURCE.json 和原始 SKILL.md；安装内容逐字节与审阅版本核对一致。下一轮对话可自动发现这些技能。

| 技能名 | 在本项目中的用途 |
| --- | --- |
| ml4t-continuous-futures | 检查换月跳价；本项目按实际合约逐日计算特征，不用复权连续价格下单或计算保证金 |
| ml4t-horizon-design | 检查标签窗口与费用关系；本轮仍固定 30 分钟，未根据验证结果搜索窗口 |
| ml4t-regime-features | 已加入滞后趋势效率、波动比、量比、真实波幅比四个状态特征 |
| ml4t-walk-forward-cv | 已用于三个连续开发时段的扩展窗口训练与验证 |
| ml4t-purging-embargo | 已实现整日隔离、两个品种同步划分及实际 label_end 检查 |
| ml4t-cost-model | 已沿用显式费用和滑点事件回放，新增三倍成本研究 |
| ml4t-fetch-data | 数据来源和字段核对的依赖说明；本轮使用已保存数据，不调用账户 |
| ml4t-lookahead-bias | 状态特征严格滞后；训练/验证隔离与未来修改不变性测试 |
| ml4t-transaction-costs | 预测幅度与往返成本先比较；不足则不强迫开仓 |
| ml4t-triple-barrier | 供下一步标签研究使用；本轮没有使用三重障碍标签 |

完整来源路径和 SHA256 在 `FINANCIAL_TOOLS.json`。技能包仅含说明文档，没有运行第三方脚本或 hooks；实际训练继续用本地已有的 scikit-learn、numpy、pandas 和 vn.py。安装技能不会自动产生盈利模型。

## 审阅中没有照搬的内容

- [Vibe-Trading vnpy-export](https://github.com/HKUDS/Vibe-Trading/blob/d08b8a4d9858a8c130296a9ecd59a29eea878c59/agent/src/skills/vnpy-export/SKILL.md) 已下载审阅，MIT；其示例的 `buy_stop/short_stop`、布林带三值返回及“收盘价限价相当于市价”等约定与本地接口/成交机制不符，因此没有安装或直接复制。审阅件保存在被 Git 忽略的 `output/github_skills_review/`。
- ML4T 的隔离示例包含测试期之后的训练行，适用于另一种划分思路。本项目按真实部署顺序只训练过去，用共同交易日和实际标签时间做断言，不把该例当作滚动训练实现。
- 文档的示意美股/CME 参数、IC 数字及成本区间不能当作国内期货证据。本项目一手乘数、滑点和费率另行声明，客户实际费率仍未确认。
- 未采用直接用 `prediction * label` 年化成策略夏普的示例。报告交易绩效来自 vn.py 事件成交、日结算和显式费用；重叠分钟 IC 只作诊断。

## 专项训练与策略文件

预登记：`REGIME_STUDY.md`。训练入口：`train_regime.py`。特征及无 pickle 推理：`regime_model.py`。逐根 CTA 策略：`vnpy_regime_forest.py`。独立文件生成：`build_regime_delivery.py`。导出策略与批量回放核对：`verify_regime.py`。

```powershell
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/train_regime.py --output examples/alpha_research/futures_intraday/output/regime_reproduction
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/build_regime_delivery.py
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/verify_regime.py
```

第一条命令另存重训记录；后两条默认检查本轮 `regime_forest_v1`。训练程序拒绝覆盖已有完整结果。

生成的 `output/regime_delivery/RegimeForestStrategy.py` 与 `regime_model.json` 放在同一目录即可在 vn.py CTA 回测加载，不再依赖本研究目录的 Python 模块。默认分钟时间为 vn.py 的起始时间；严格研究回放使用结束时间，参数 `bar_timestamp=end`。

策略会校验模型 SHA256，使用一手、日盘、无反手叠单、每日两次开仓上限、冷却和日损约束。它尚未通过研究验证，限定为回测；没有接入 QMT 或启动实盘。vn.py 原生 GUI 的比例费率不能精确表达本研究的每边固定 12 元手续费，GUI 默认 rate=0 的汇总不能用作含费业绩；本项目公布的费用结果必须以严格事件回放为准。
