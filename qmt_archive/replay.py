"""离线补历史评分。使用 NEW 本地日线及当前行业表，绝不用于成交决策。"""

import struct
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

if __package__:
    from .research import ROOT, CN, store_scores
else:
    from research import ROOT, CN, store_scores

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "examples/alpha_research/ashare_multi_factor/qmt_builtin"
    ),
)
import ashare20w_qmt as q


@lru_cache(None)
def date(t):
    return datetime.fromtimestamp(t, CN).strftime("%Y%m%d")


def read(path):
    if not path.exists():
        return []
    buf = path.read_bytes()[8:]
    end = len(buf) // 64 * 64
    records = []
    scale = 1.0
    last = 0
    for t, o, h, low, c, v, a, prev in struct.iter_unpack(
        "<Iiiii4xI4xq12xi8x", buf[max(0, end - 400 * 64) : end]
    ):
        if c <= 0 or not v:
            continue
        if last and prev > 0 and last != prev:
            scale *= last / prev
        last = c
        records.append(
            (
                date(t),
                o * scale / 1000,
                h * scale / 1000,
                low * scale / 1000,
                c * scale / 1000,
                v * 100,
                float(a),
            )
        )
    return records


def replay(db, days):
    directory = next(ROOT.glob("*/datadir"))
    stocks = {
        c + (".SH" if c.startswith("6") else ".SZ"): n
        for c, n in db.execute("select code,name from sector order by code")
    }
    data = {
        c: read(directory / c[-2:] / "86400" / (c[:6] + ".DAT"))
        for c in stocks
        if q.is_strategy_stock(c)
    }
    for day in days:
        bars = {}
        for c, values in data.items():
            subset = [r for r in values if r[0] < day][-q.HISTORY_DAYS :]
            if subset:
                bars[c] = q.clean_bars(
                    dict(
                        zip(
                            (
                                "dates",
                                "open",
                                "high",
                                "low",
                                "close",
                                "volume",
                                "amount",
                            ),
                            map(list, zip(*subset, strict=False)),
                            strict=False,
                        )
                    )
                )
        signal = max(b["dates"][-1] for b in bars.values() if b["dates"])
        if q.coverage_shortfall(data, bars, signal):
            print(day, "coverage shortfall")
            continue
        factors = {
            c: f
            for c, f in q.compute_factor_table(bars, signal).items()
            if not q.is_st_name(stocks[c])
        }
        base = q.score_table(factors, q.WEIGHTS)
        scores = q.two_stage_scores(base, factors) if q.TWO_STAGE else base
        if sys.stdout is not None:
            print(day, signal, len(scores), scores[:4], flush=True)
        with db:
            store_scores(
                db, day, signal, q.factor_rows(factors, dict(base), scores), "日线回放"
            )


if __name__ == "__main__":
    from .archive import connect, report

    db = connect()
    days = [
        d
        for (d,) in db.execute(
            "select day from daily where day not in (select day from scores) order by day desc"
        )
    ]
    if days:
        replay(db, days)
    report(db)
    db.close()
