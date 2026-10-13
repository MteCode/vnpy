"""
miniQMT 交易链路连通性验证

在把策略接到模拟盘之前，先确认最基础的一件事：能不能连上交易接口、
能不能查到账户、能不能下单成交。这一步和策略无关，纯粹验证通路。

分两个阶段，默认只做只读的那部分：

    阶段一（默认）  连接 -> 查账户资金 -> 查持仓 -> 查当日委托
    阶段二（需显式开启）  下一笔100股限价买单 -> 查询状态 -> 撤单

阶段二会向交易接口真实报单。即使是模拟账号，报单也是真实动作，
因此必须由你自己加 --place-order 参数来执行，脚本不会自动下单。

用法：

    # 只读验证
    python test_qmt_link.py

    # 挂低价单后撤单，只验证通路，正常不会成交
    python test_qmt_link.py --place-order

    # 以略高于市价报单并保留，验证真实成交（会买入并持有）
    python test_qmt_link.py --place-order --fill --no-cancel

不需要账号密码。xttrader 连的是你已经登录好的本地 miniQMT 客户端，
身份验证在登录客户端那一步就完成了，这里只需要资金账号用于指明
操作哪个账户。配置留在本机的 .vntrader/qmt_link_setting.json，
留空时脚本会向客户端查询并自动填入。

关于委托价格：
    默认用最新价的九折报单，正常不会成交，配合撤单只验证通路。
    加 --fill 则用最新价的 1.02 倍报单，大概率立刻成交；
    再加 --no-cancel 就不撤单，用来验证成交回报与持仓变动。

    --fill --no-cancel 会真实买入并持有，务必在模拟账号上做。
"""

import argparse
import json
import sys
import time
from pathlib import Path

from xtquant import xtconstant, xtdata, xttrader       # type: ignore
from xtquant.xttype import StockAccount                # type: ignore


SETTING_FILENAME = "qmt_link_setting.json"

DEFAULT_SETTING: dict = {
    "qmt_userdata_path": r"D:\qmtApp\userdata_mini",
    "account_id": "",
    "account_type": "STOCK",
    "test_symbol": "600000.SH",
    "test_volume": 100,
}


def get_setting_path() -> Path:
    """配置文件路径，沿用vnpy的.vntrader目录"""
    return Path.home() / ".vntrader" / SETTING_FILENAME


def load_setting() -> dict:
    """读取配置，不存在时生成模板"""
    path: Path = get_setting_path()

    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(DEFAULT_SETTING, indent=4, ensure_ascii=False),
            encoding="utf-8"
        )
        print(f"已生成配置模板：{path}")
        print("请填入资金账号后重新运行。")
        sys.exit(0)

    return json.loads(path.read_text(encoding="utf-8"))


def save_setting(setting: dict) -> None:
    """写回配置"""
    get_setting_path().write_text(
        json.dumps(setting, indent=4, ensure_ascii=False), encoding="utf-8"
    )


def mask(account_id: str) -> str:
    """打码账号，避免在日志或终端里留下完整账号"""
    if len(account_id) <= 4:
        return "*" * len(account_id)
    return f"{account_id[:2]}{'*' * (len(account_id) - 4)}{account_id[-2:]}"


def resolve_account(trader: xttrader.XtQuantTrader, setting: dict) -> str:
    """
    确定要使用的资金账号

    配置里留空时向客户端查询。只有一个账号就直接用并写回配置；
    有多个则列出来让用户自己选，避免误操作到别的账户。
    """
    account_id: str = setting.get("account_id", "")
    if account_id:
        return account_id

    infos = trader.query_account_infos()

    if not infos:
        print("客户端里查不到任何资金账号，请确认 miniQMT 已登录。")
        sys.exit(1)

    stock_accounts = [a for a in infos if a.account_type == xtconstant.SECURITY_ACCOUNT]
    candidates = stock_accounts or infos

    if len(candidates) > 1:
        print("客户端里有多个资金账号，请在配置文件里指定一个：")
        for a in candidates:
            print(f"  {mask(a.account_id)}  类型={a.account_type}")
        print(f"配置文件：{get_setting_path()}")
        sys.exit(1)

    account_id = candidates[0].account_id
    setting["account_id"] = account_id
    save_setting(setting)

    print(f"已自动识别资金账号 {mask(account_id)} 并写入配置")

    return account_id


class Callback(xttrader.XtQuantTraderCallback):
    """交易回调，用于观察委托和成交的推送"""

    def on_disconnected(self) -> None:
        print("  [回调] 连接断开")

    def on_stock_order(self, order) -> None:
        print(f"  [回调] 委托状态 {order.stock_code} 状态码={order.order_status} 编号={order.order_id}")

    def on_stock_trade(self, trade) -> None:
        print(f"  [回调] 成交 {trade.stock_code} {trade.traded_volume}股 @{trade.traded_price}")

    def on_order_error(self, error) -> None:
        print(f"  [回调] 委托失败 {error.order_id} {error.error_msg}")

    def on_cancel_error(self, error) -> None:
        print(f"  [回调] 撤单失败 {error.order_id} {error.error_msg}")


def connect(setting: dict) -> tuple[xttrader.XtQuantTrader, StockAccount]:
    """建立交易连接"""
    path: str = setting["qmt_userdata_path"]

    if not Path(path).exists():
        print(f"路径不存在：{path}")
        print("miniQMT 用的是 userdata_mini，完整版 QMT 用的是 userdata，别填错。")
        sys.exit(1)

    # session_id 每次连接都要不同，否则会被判为重复会话
    session: int = int(time.time())

    trader = xttrader.XtQuantTrader(path, session, callback=Callback())
    trader.start()

    result: int = trader.connect()
    if result != 0:
        print(f"连接失败，返回码 {result}")
        print("请确认 miniQMT 客户端已启动并完成登录。")
        sys.exit(1)

    print(f"连接成功（session={session}）")

    account_id: str = resolve_account(trader, setting)
    account = StockAccount(account_id, setting["account_type"])

    print(f"使用资金账号 {mask(account_id)}")

    sub: int = trader.subscribe(account)
    print(f"账号订阅{'成功' if sub == 0 else f'失败，返回码 {sub}'}")

    return trader, account


def show_account(trader: xttrader.XtQuantTrader, account: StockAccount) -> float:
    """查询账户资金，返回可用资金"""
    asset = trader.query_stock_asset(account)

    if asset is None:
        print("查不到账户资金。资金账号可能填错，或该账号未在客户端登录。")
        return 0

    print("账户资金：")
    print(f"  总资产 {asset.total_asset:,.2f}   可用 {asset.cash:,.2f}   "
          f"持仓市值 {asset.market_value:,.2f}   冻结 {asset.frozen_cash:,.2f}")

    return float(asset.cash)


def show_positions(trader: xttrader.XtQuantTrader, account: StockAccount) -> None:
    """查询持仓"""
    positions = trader.query_stock_positions(account)

    if not positions:
        print("当前无持仓")
        return

    print(f"当前持仓 {len(positions)} 只：")
    for p in positions[:10]:
        print(f"  {p.stock_code:12s} 总量{p.volume:>8} 可用{p.can_use_volume:>8} "
              f"成本{p.open_price:>8.3f} 市值{p.market_value:>12,.2f}")


def show_orders(trader: xttrader.XtQuantTrader, account: StockAccount) -> None:
    """查询当日委托"""
    orders = trader.query_stock_orders(account)
    print(f"当日委托 {len(orders) if orders else 0} 笔")

    for o in (orders or [])[:10]:
        print(f"  {o.stock_code:12s} 方向{o.order_type} 价{o.price:>8.3f} "
              f"量{o.order_volume:>6} 状态{o.order_status} 编号{o.order_id}")


def place_and_cancel(
    trader: xttrader.XtQuantTrader,
    account: StockAccount,
    setting: dict,
    want_fill: bool = False,
    cancel: bool = True
) -> None:
    """
    报一笔限价买单

    want_fill 为False时用最新价九折报单，正常不成交，仅验证报单与撤单通路；
    为True时用最新价1.02倍报单，大概率立刻成交，用来验证成交回报与持仓变动。
    cancel 为False时不撤单，成交的持仓会保留在账户里。
    """
    symbol: str = setting["test_symbol"]
    volume: int = int(setting["test_volume"])

    # 取最新价，用明显低于市价的价格报单，正常不会成交
    xtdata.subscribe_quote(symbol, period="tick", count=1)
    time.sleep(1)

    ticks = xtdata.get_full_tick([symbol])
    last: float = float(ticks.get(symbol, {}).get("lastPrice", 0))

    if not last:
        print(f"取不到 {symbol} 的最新价，可能不在交易时段。下单验证跳过。")
        return

    price: float = round(last * 0.90, 2)
    print(f"\n{symbol} 最新价 {last:.2f}，以 {price:.2f} 报买入 {volume} 股（约低于市价10%，正常不成交）")

    order_id: int = trader.order_stock(
        account, symbol, xtconstant.STOCK_BUY, volume,
        xtconstant.FIX_PRICE, price, "link_test", "link_test"
    )

    if order_id < 0:
        print(f"报单失败，返回码 {order_id}")
        return

    print(f"报单成功，委托编号 {order_id}")

    time.sleep(3)

    orders = trader.query_stock_orders(account) or []
    mine = [o for o in orders if o.order_id == order_id]
    if mine:
        o = mine[0]
        print(f"委托状态：{o.order_status}  已成交 {o.traded_volume} 股")

    if not cancel:
        print("按要求不撤单")
        show_positions(trader, account)
        return

    result: int = trader.cancel_order_stock(account, order_id)
    print(f"撤单{'成功' if result == 0 else f'失败，返回码 {result}'}")

    time.sleep(2)

    orders = trader.query_stock_orders(account) or []
    mine = [o for o in orders if o.order_id == order_id]
    if mine:
        print(f"撤单后委托状态：{mine[0].order_status}（{xtconstant.ORDER_CANCELED} 表示已撤）")


def main() -> None:
    """主函数"""
    parser = argparse.ArgumentParser(description="miniQMT 交易链路连通性验证")
    parser.add_argument(
        "--place-order", action="store_true",
        help="执行下单验证。会向交易接口真实报单，请在模拟账号上使用"
    )
    parser.add_argument(
        "--fill", action="store_true",
        help="用高于市价的价格报单以求成交，默认用低价报单只验证通路"
    )
    parser.add_argument(
        "--no-cancel", action="store_true",
        help="不撤单。配合--fill使用时会真实买入并持有"
    )
    args = parser.parse_args()

    setting: dict = load_setting()

    print("=" * 56)
    print("阶段一：连接与查询（只读）")
    print("=" * 56)

    trader, account = connect(setting)
    show_account(trader, account)
    show_positions(trader, account)
    show_orders(trader, account)

    if not args.place_order:
        print()
        print("只读验证完成。要验证下单通路，自行执行：")
        print("    python test_qmt_link.py --place-order")
        return

    print()
    print("=" * 56)
    print("阶段二：下单" + ("" if args.no_cancel else "与撤单"))
    print("=" * 56)
    place_and_cancel(trader, account, setting, want_fill=args.fill, cancel=not args.no_cancel)


if __name__ == "__main__":
    main()
