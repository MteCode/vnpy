from decimal import Decimal
from qmt_archive.positions import ledger, sold_row, curve


def sale(qty, amount, fee):
    return {
        "操作": "卖出",
        "证券代码": "000001",
        "成交数量": str(qty),
        "成交金额": str(amount),
        "手续费": str(fee),
    }


def test_two_fills_and_pre_archive_gain_have_different_signs():
    old = {"当前拥股": "1000", "持仓成本": "4900.00", "市值": "6100.00"}
    new = {
        "当前拥股": "0",
        "盈亏": "700.00",
        "持仓成本": "-700.00",
        "盈亏比例": "-100.00%",
    }
    snapshots = {
        d: [("", "", {"总市值": p.get("市值", 0), "positions": {"000001": p}})]
        for d, p in [("20261203", old), ("20261211", new)]
    }
    deals = {
        "20261211": [
            ("", "", sale(400, 2200, 4.00)),
            ("", "", sale(600, 3420, 6.00)),
        ]
    }
    days = [(d, d + "150500", 0, 0, 0, 0, 0, "", "收盘") for d in snapshots]
    held, sold, series = ledger(
        days,
        snapshots,
        deals,
        [("20261203", "000001", 0), ("20261211", "000001", -490.00)],
    )
    assert not held and len(sold) == 1
    assert sold[0]["卖出均价"] == Decimal("5.6200")
    assert sold[0]["复算盈亏"] == Decimal("710.00")
    assert sold[0]["QMT盈亏"] == Decimal("700.00")
    assert (
        sold[0]["截至卖出日贡献"]
        == series["000001"][-1]["累计贡献"]
        == Decimal("-490.00")
    )


def test_partial_sale_uses_prior_cost_only_when_reconciled():
    ticket = [sale(200, 1300, 2)]
    old = {"当前拥股": "500", "成本价": "5.0"}
    current = {"当前拥股": "300", "盈亏": "100"}
    row = sold_row("20261211", "000001", ticket, old, current, "未知", True)
    assert row["分摊成本"] == 1000 and row["复算盈亏"] == 298
    assert row["QMT盈亏"] is None and row["状态"] == "部分卖出"
    for previous, clean in [
        (old, False),
        ({"当前拥股": "500"}, True),
        ({"当前拥股": "400", "持仓成本": "2000"}, True),
    ]:
        row = sold_row("20261211", "000001", ticket, previous, current, "未知", clean)
        assert row["复算盈亏"] is None and row["复算收益率"] == "—"


def test_curve_distinguishes_last_intraday_mark():
    assert 'stroke-dasharray="6 5"' in curve(
        ["20261214", "20261215"], [0, 1], "%", True
    )
    assert "<circle" in curve(["20261214"], [0], "元")
