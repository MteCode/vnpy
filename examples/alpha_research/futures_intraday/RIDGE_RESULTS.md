# 岭回归训练结果

本轮以同样的螺纹钢、豆粕分钟数据训练 StandardScaler + Ridge(alpha=100)。前 100 日共 3593 个观测；缩放仅拟合训练数据，保存 JSON 参数后逐条验证预测一致。未查看后 111 日。

| 品种 | 开发验证 RMSE，bp | 训练均值基线 RMSE，bp | Rank IC | 最大预测绝对值，bp | 成本中位数，bp | 完整交易 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 豆粕 m | 19.748 | 19.641 | 0.032 | 9.089 | 14.696 | 0 |
| 螺纹钢 rb | 15.880 | 15.879 | 0.049 | 4.724 | 13.741 | 0 |

两个品种相对训练均值基线均未改善。预测幅度比上一轮浅树更大，但仍未超过成本 1.5 倍的开仓门槛，不能以空仓的零亏损称作稳定。固定选择现金，未接入 QMT。

前 80 日模型在隔离日后的 19 日内部诊断：豆粕 RMSE 16.614 bp、基线 16.166；螺纹钢 11.945、基线 12.066。参数没有根据这些数值调整。第 101–120 日的 20 日开发验证已被前一轮使用，属于重复研究，不能称为独立测试。分钟标签重叠，Rank IC 也不是独立样本显著性证据。

源码：`train_ridge.py`；预登记：`RIDGE_STUDY.md`。模型、校验元数据、系数、逐分钟验证预测及交易账本保存在 `output/ridge_v1/`。原生 JSON 模型 SHA256：`cee7a66abf3eb859744753d92ffb6dc9407f73c8cc8b2ceb39607a63ebc9c438`。

重新训练需指定新的输出目录，避免覆盖完成的记录：

```powershell
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/train_ridge.py --output examples/alpha_research/futures_intraday/output/ridge_reproduction
```

推理入口：

```powershell
.venv/Scripts/python.exe examples/alpha_research/futures_intraday/train_ridge.py --predict examples/alpha_research/futures_intraday/output/lgbm_v1/known_validation_input.parquet --output examples/alpha_research/futures_intraday/output/ridge_v1/inference_check.parquet
```
