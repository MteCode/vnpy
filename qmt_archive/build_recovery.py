"""只生成 12 月 14 日漏记修复副本，不写 QMT。用 python -m qmt_archive.build_recovery。"""

import hashlib
import json
import math
import sys
from pathlib import Path

from .archive import CAPITAL, HOME, connect, load
from .research import ROOT, daily_prices

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "examples/alpha_research/ashare_multi_factor/qmt_builtin"
    ),
)
from make_qmt_copies import local_account, make_new_stock


def build(db, account):
    if hashlib.sha256(account.encode()).hexdigest()[:16] != "d2571b3a9ae378dd":
        raise ValueError("本机配置并非 NEW 目标账户")
    path = HOME / "recovery.json"
    if not path.is_file():
        raise FileNotFoundError("缺少本机核账记录 data/recovery.json，停止生成修复副本")
    verified = json.loads(path.read_text(encoding="utf8"))
    directory = next(ROOT.glob("*/datadir"))
    days = ["20261210", "20261211", "20261214"]
    records = load(db, "stock", "1162", "Snapshot")
    rates = []
    for d in days:
        expected, pnl = verified["snapshots"][d]
        row = records[d][0][2]
        volumes = {
            c + (".SH" if c.startswith("6") else ".SZ"): int(p["当前拥股"])
            for c, p in row["positions"].items()
            if int(p["当前拥股"])
        }
        value = round(
            sum(
                q * daily_prices(directory / c[-2:] / "86400" / (c[:6] + ".DAT"), 0)[d]
                for c, q in volumes.items()
            ),
            2,
        )
        amount, note = db.execute(
            "select pnl,note from daily where day=? and market='stock' and account='1162'",
            (d,),
        ).fetchone()
        if (
            value != expected
            or amount != pnl
            or note not in ("收盘", "次日反推", "日线复核")
            or float(row["可用金额"]) < CAPITAL
        ):
            raise ValueError("历史记录已变化，停止生成")
        if d != days[0]:
            rates.append((d, pnl / CAPITAL))
    # 12 月 14 日 FormulaOutput 记录了净值和最高点，均仅显示四位小数。
    # 策略从原服务器值开始累乘，不把这两项四舍五入的数当作真实起点。
    repair = dict(
        start=days[0],
        day=days[-1],
        rates=rates,
        index=verified["index"],
        peak=verified["peak"],
        volumes=volumes,
        value=value,
        capital=CAPITAL,
        account=account,
    )

    # 12 月 15 日登录状态误拦截，若跨日换版，允许 QMT 在核对收盘日线后补此断点。
    missed = "20261215"
    if missed in records and records[missed][0][1][8:] >= "150500":
        _, _, close = records[missed][0]
        same_book = {
            c: int(v["当前拥股"])
            for c, v in close["positions"].items()
            if int(v["当前拥股"])
        }
        if (
            close["交易日"] == missed
            and float(close["手续费"]) == 0
            and float(close["可用金额"]) == float(row["可用金额"])
            and not load(db, "stock", "1162", "Deal").get(missed)
            and not load(db, "stock", "1162", "Order").get(missed)
            and same_book == {c[:6]: v for c, v in volumes.items()}
            and float(close["总市值"]) == verified["missed_value"]
            and all(float(close["positions"][c]["市值"]) > 0 for c in same_book)
        ):
            repair["missed_close"] = dict(day=missed, value=float(close["总市值"]))
    return repair


def performance_seed(db, account):
    """只带入已完成的收盘点，盘中估值留给 QMT。"""
    if hashlib.sha256(account.encode()).hexdigest()[:16] != "d2571b3a9ae378dd":
        raise ValueError("绩效归档账户不匹配")
    snapshots = load(db, "stock", "1162", "Snapshot")
    rows = db.execute(
        "select day,pnl,equity,drawdown,note from daily where market='stock' and account='1162' order by day"
    ).fetchall()
    if rows and rows[-1][4].startswith("盘中"):
        rows.pop()
    if len(rows) < 2 or any(r[4] not in ("收盘", "次日反推", "日线复核") for r in rows):
        raise ValueError("缺少连续核对的收盘记录")
    equity = peak = CAPITAL
    worst = 0.0
    for _, pnl, balance, drawdown, _ in rows:
        equity = round(equity + pnl, 2)
        peak = max(peak, equity)
        if (
            not math.isfinite(equity)
            or abs(equity - balance) > 0.01
            or abs(equity / peak - 1 - drawdown) > 1e-8
        ):
            raise ValueError("归档累计盈亏或回撤不符")
        worst = min(worst, equity / peak - 1)
    day, pnl, _, _, note = rows[-1]
    snap = snapshots[day][0][2]
    volumes = {
        c + (".SH" if c.startswith("6") else ".SZ"): int(p["当前拥股"])
        for c, p in snap["positions"].items()
        if int(p["当前拥股"])
    }
    value = float(snap["总市值"])
    if note != "收盘":
        directory = next(ROOT.glob("*/datadir"))
        value = round(
            sum(
                q
                * daily_prices(directory / c[-2:] / "86400" / (c[:6] + ".DAT"), 0)[day]
                for c, q in volumes.items()
            ),
            2,
        )
    book = dict(
        start=rows[0][0],
        day=day,
        capital=CAPITAL,
        pnl=round(equity - CAPITAL, 2),
        last_pnl=pnl,
        high=peak / CAPITAL - 1,
        worst=worst,
        volumes=volumes,
        value=value,
    )
    seed = dict(book=book, day=day, account=account)
    # 可选的历史复核输入只用于估算展示，不改动完整归档或策略净值。
    bridge = HOME / "nav_bridge.json"
    if bridge.is_file():
        history = json.loads(bridge.read_text(encoding="utf8"))
        rates = [x / CAPITAL for x in history["pnl"]]
        if (
            history["from_day"] < history["nav_day"] <= book["start"]
            and rates
            and all(math.isfinite(x) and abs(x) <= 0.25 for x in rates)
        ):
            seed.update(
                from_day=history["from_day"],
                nav_day=history["nav_day"],
                bridge=math.prod(1 + x for x in rates),
            )
    return seed


if __name__ == "__main__":
    db = connect()
    repair = build(db, local_account())
    seed = performance_seed(db, repair["account"])
    db.close()
    (HOME / "new_performance.json").write_text(json.dumps(seed), encoding="utf8")
    make_new_stock()
    make_new_stock(repair)
    print("已生成独立 NEW 旧净值修复副本，未调用交易接口。")
