"""只生成 12 月 14 日漏记修复副本，不写 QMT。用 python -m qmt_archive.build_recovery。"""

import hashlib
import json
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


if __name__ == "__main__":
    db = connect()
    repair = build(db, local_account())
    db.close()
    make_new_stock(repair)
    print("已生成独立 NEW 旧净值修复副本，未调用交易接口。")
