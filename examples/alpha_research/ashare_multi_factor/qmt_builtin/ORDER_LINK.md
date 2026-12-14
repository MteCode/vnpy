# vn.py 与 QMT 委托通信探测

vn.py 负责行情、研究、回测和生成委托意图。QMT 执行端最终只负责校验及路由委托，并将委托状态和成交传回。当前探测版验证委托意图能否往返，QMT 端只回 `PROBE_ACK`，这个回执没有报单或成交含义。

首选同一 Windows 登录会话中的命名共享内存。复用仓库已有的 `ShmChannel`，分别开请求、回执两个方向，每个方向一个写者。一次只允许一个在途请求，发端只认同协议、同请求编号的回执。消息带有效期。通道为最新值信箱，生产版如需并发委托须另建队列和持久订单状态。

2026-12-08 实机验证：`VNTEST` 进入 QMT 内置实盘运行器后，15:35:28 输出 `[ORDER_LINK] OPEN_FAILED PermissionError operation not permitted`。此时还未进入读写和回执环节。在当前运行环境下，共享内存方案验证失败，两进程测试仅证明 Windows 本地通道可用。不要换通道名称或反复发请求尝试修复打开失败。

安装目录 `D:/QH-QMT/国金QMT交易端模拟/userdata_mini` 的官方 XtTrader 连接探测返回 `-1`，也没有发现 `up_queue_xtquant`。当前运行的是完整客户端；这些信息不足以判断已获准的极简模式是否可用。下一次试验应使用券商提供且明确支持该期货账户的官方环境，先只做 `connect()` 和 `query_account_infos()` 验收。见[迅投连接排障说明](https://dict.thinktrader.net/nativeApi/question_function.html)。

## 本地复现

在仓库根目录运行下列命令生成 QMT 粘贴文件。

```powershell
.venv/Scripts/python.exe examples/alpha_research/ashare_multi_factor/qmt_builtin/order_link.py --build
```

下面两条命令分别在两个终端执行，先启动接收端。接收端用本地 Python 调用同一份 QMT 回调。

```powershell
.venv/Scripts/python.exe examples/alpha_research/ashare_multi_factor/qmt_builtin/order_link.py --peer
.venv/Scripts/python.exe examples/alpha_research/ashare_multi_factor/qmt_builtin/order_link.py
```

## QMT 实机通信验收

在 QMT 模型研究里新建内置 Python 模型，复制 `order_link_qmt_paste.txt` 的全部内容。编译后运行这份探测模型，看到 `[ORDER_LINK] READY` 后，在 vn.py 端执行上面的第二条命令。实机探测时只启动一个接收端，关闭本地 `--peer`。两端出现同编号 `PROBE_ACK` 才代表实机通信成功。`OPEN_FAILED` 表示不能打开映射，只有 `READY` 没有回执则继续看定时器和回调。

生产执行需要另外验收按账户绑定、方向和开平映射、跨重启去重、报单超时后按原委托核对，以及真实拒单、部分成交、撤单等状态返回。当前只有单请求通信，尚未接入真实委托。
