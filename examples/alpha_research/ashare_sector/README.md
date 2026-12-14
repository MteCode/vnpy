# 板块龙头研究的数据

跟随板块、捕捉龙头股的新策略用的数据。和 ashare20w 分开，不改那边的任何文件。

## 数据在哪、从哪来

全部在 `D:\WorkSpace\alpha_lab` 下。

| 数据 | 位置 | 来源 | 历史 | 时点口径 |
|---|---|---|---|---|
| 东财涨停池、炸板池、跌停池、强势股池、昨日涨停池 | `sector/em_pool/<zt\|zb\|dt\|strong\|prev>/<交易日>.parquet` | 东财 | 2026-10-22 起 | 东财只给最近约 14 个交易日，必须每天存 |
| 东财概念、行业板块列表 | `sector/em_board/<concept\|industry>/list/<下载日>.parquet` | 东财 | 2026-11-11 起 | 当天涨跌、领涨股 |
| 东财概念、行业成分 | `sector/em_board/<concept\|industry>/cons/<下载日>.parquet` | 东财 | 2026-11-11 起 | 只有当天名单，每天存一份才有历史 |
| 东财概念、行业指数日线 | `sector/em_board/<concept\|industry>/hist/<BK代码>.parquet` | 东财 | 最早 2000-01-04，新板块从上线那天起 | 东财没说明早年那段是不是用后来的成分回补的；板块上线前的指数别直接当时点数据用 |
| 东财人气榜前 100 | `sector/em_hot/top/<下载日>.parquet` | 东财 | 2026-11-11 起 | 下载时刻的榜 |
| 每只股票每日人气排名 | `sector/em_hot/rank/<下载日>.parquet` | 东财 | 最近一年 | 每周拉一次整表，合并后超过一年 |
| QMT 板块成分（T概念、D概念、T行业、申万、证监会、指数成分、地域） | `sector/qmt_sector/<日期>.parquet` | QMT 本地板块文件 | 2026-11-11 起 | 用 `file_date` 列作时点，不用文件名 |
| 申万一到三级行业成分（带纳入、剔除日期） | `tushare/index_member_all/` | tushare | 全部历史 | 真正的时点数据 |
| 龙虎榜、机构席位、大宗交易、融资融券明细、港股通持股、资金流 | `tushare/<接口>/<年>/<交易日>.parquet` | tushare | 多年 | 逐日 |
| 个股日线、涨跌停价、每日指标 | `tushare/daily`、`stk_limit`、`daily_basic` | tushare（20:30 信号任务更新） | 1990 起 | 逐日 |
| 个股 1 分钟、5 分钟线 | `minute/<1m\|5m>/<vt_symbol>.parquet` | QMT | 2025-10 起 | 不复权，bar 结束时刻，volume 为手 |
| ETF、可转债分钟线 | `minute_etf_cb/<1m\|5m>/` | QMT | 看 QMT 下载了多少 | 同上 |

更早的概念快照（格式不同，没有合并）：`ashare10y_v2/concept/`（miniQMT 时期的通达信概念，10-15 ~ 10-23）、
`qmt/qmt_sector/2026101{5,6}.parquet`。

## 没有的数据

- **概念成分的历史**：tushare 本账号没有同花顺、东财、通达信、开盘啦概念接口的权限
  （2026-11-11 逐个实测 35 个接口，只有 `concept` 能调，每天限 5 次）。东财、QMT 都只给当天名单。
  用今天的名单回测过去是未来函数，概念相关的规则只能用 2026-11-11 以后攒的快照。
- **涨停原因、题材标签**（开盘啦那类）：没有。强势股池有"入选理由"，涨停池有"所属行业"。
- **逐笔、委托队列的历史**：没有，回测判断不了打板排队能否成交。
- **2026-10-22 以前的涨停池**：东财查不到了。首次封板时间、炸板次数、连板数可以用 1 分钟线加涨停价自己算。

## 已知的数据问题

- 东财偶尔返回错位的表：同一代码出现两次，其中一行的数字是别的股票的，还会漏几只
  （2026-11-11 实测同一请求时好时坏）。下载脚本发现重复代码就重拉，一直不干净就不存、下次再拉。
- 东财涨停池不含 ST、含北交所；和"日线收盘价等于涨停价"相比，个别非 ST 股票不在池里。
  用涨停池前先和日线核对。
- QMT 板块文件只在 QMT「数据管理」下载板块数据时才更新（11-11 看到概念文件停在 10-14）。

## 每天自动跑

计划任务 `AShareSectorData`，周一到周五 17:30，运行 `run_sector_daily.bat`：

1. `snapshot_qmt_sector.py`：QMT 板块文件快照，和上一份相同就不存
2. `download_em_sector.py`（独立环境 `D:\WorkSpace\.venv_akshare`）：涨停池、板块、人气榜
3. `import_qmt_minute.py`：把 QMT 下载好的分钟线续接进仓库（股票指数、ETF 可转债各一次）
4. `download_tushare_all.py --only top_list top_inst ...`：龙虎榜等（20:30 的信号任务不更新这些）

日志：`alpha_lab/sector/log/daily.log`、`sector/log/em_<日期>.log`、`minute/log/import_dat_<日期>.log`、`tushare/log/`。
停用：`Disable-ScheduledTask -TaskName AShareSectorData`。

## 要在 QMT 里手动做的

分钟线和板块文件只有 QMT 自己能下载（miniQMT 停用后外部程序连不上）。收盘后在「数据管理」里：

- 1 分钟线、5 分钟线：沪深 A 股，从仓库断开的那天到今天（QMT 服务器只留最近一年，隔太久会永久缺一段）
- 板块数据

下载完不用做别的，当天 17:30 的任务会导入；想马上导入就运行 `import_qmt_minute.py`。

## 注意

- `download_tushare_all.py` 的 `--start` 会让整段类接口（指数日线、指数权重、融资融券汇总等）
  只按这个起点重写整个文件，补数据时不要加 `--start`（2026-11-11 误用过一次，已重拉恢复）。
- 20:30 信号任务运行期间不要读写实验室数据（见 ashare_multi_factor 的说明）。
