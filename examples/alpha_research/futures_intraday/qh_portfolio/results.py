"""Export only native replay results. Optional post-run audit against legacy CTA files."""

from datetime import datetime
import numpy as np
import pandas as pd
from vnpy.trader.constant import Direction, Offset

from .replay import OUT, OUTPUT


def records(engine):
    orders = pd.DataFrame(
        [
            (
                o.datetime,
                o.orderid,
                o.vt_symbol,
                o.direction.value,
                o.offset.value,
                o.price,
                o.volume,
                o.traded,
                o.status.value,
            )
            for o in engine.get_all_orders()
        ],
        columns="委托时间 委托号 合约 方向 开平 限价 数量 已成交 状态".split(),
    )
    fills = pd.DataFrame(
        [
            (
                t.datetime,
                t.orderid,
                t.tradeid,
                t.vt_symbol,
                t.direction.value,
                t.offset.value,
                t.price,
                t.volume,
            )
            for t in engine.get_all_trades()
        ],
        columns="成交时间 委托号 成交号 合约 方向 开平 成交价 数量".split(),
    )
    return orders, fills


def export(engine, df, stats, no_pg=False):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUTPUT / f"{stats['model']}_{int(engine.capital)}_{stamp}"
    folder.mkdir(parents=True)
    orders, fills = records(engine)
    summary = dict(stats, no_pg=no_pg, engine="vnpy_portfoliostrategy")
    for name, table in [
        ("orders", orders),
        ("fills", fills),
        ("daily", df.reset_index()),
        ("statistics", pd.DataFrame([summary])),
    ]:
        table.to_csv(folder / f"{name}.csv", encoding="utf-8-sig", index=False)
    return folder, orders, fills


def verify(engine, daily, stats, no_pg):
    """Full-range audit, independent of the strategy and price inputs."""

    def reference(name):
        table = pd.read_csv(OUT / f"{name}.csv")
        return table[
            (table.period == "full")
            & (table.model == stats["model"])
            & (table.capital == engine.capital)
            & (table.mult == stats["cost_multiple"])
            & (table.no_pg == int(no_pg))
        ]

    old = reference("equity")
    np.testing.assert_array_equal(old.day, daily.index.astype(str))
    np.testing.assert_allclose(old.equity, daily.balance, rtol=0, atol=1e-6)
    np.testing.assert_allclose(old.net, daily.net_pnl, rtol=0, atol=1e-6)
    expected = []
    for r in reference("trades").itertuples():
        expected.extend(
            [
                (r.entry_bar, r.symbol, r.side, True, r.entry, 1),
                (r.exit_bar, r.symbol, -r.side, False, r.exit, 1),
            ]
        )
    actual = [
        (
            str(t.datetime),
            t.symbol,
            1 if t.direction == Direction.LONG else -1,
            t.offset == Offset.OPEN,
            t.price,
            t.volume,
        )
        for t in engine.get_all_trades()
    ]
    if sorted(expected) != sorted(actual):
        raise AssertionError("成交时间、合约、方向、开平、价格或手数不符")
    return f"{len(old)} 个交易日逐日权益、{len(actual)} 笔成交逐笔核对通过"
