"""Reproducible 46-run A-share factor/portfolio research; no live APIs."""
import argparse
import gc
import hashlib
import json
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from engine import AuditedEngine, BudgetStrategy, ColumnarHistory, summary  # noqa: E402
from strict_engine import StrictAuditedEngine  # noqa: E402
from compare_signals import count_st_buys, require_signal_coverage  # noqa: E402
from download_common import filter_boards, parse_boards  # noqa: E402
from st_filter import filter_st_next_day, require_st_periods  # noqa: E402
from two_stage_signal import lab_inputs, pool_mask, to_matrix, to_signal, two_stage  # noqa: E402
from vnpy.alpha import AlphaLab  # noqa: E402
from vnpy.trader.constant import Interval  # noqa: E402

END = "2026-11-05"
BASE_SETTING = {"min_order_value": 2000, "stop_loss": -0.08, "take_profit": 0.25,
                "max_drawdown": -0.15, "reduce_drawdown": -1.0, "reentry_days": 0,
                "refill_after_exit": 2, "skip_exited": 1, "cash_ratio": 0.95,
                "max_weight": 0.15, "n_drop": 2, "buffer_ratio": 1.5, "rebalance_days": 5}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding="utf-8")


def prepare_signals(lab_path, output, calendar):
    signal_dir = Path(lab_path)/"signal"
    base = pl.read_parquet(signal_dir/"walkforward_ts.parquet")
    current = pl.read_parquet(signal_dir/"twostage_qmt.parquet")
    for frame in [base, current]:
        require_signal_coverage(frame, datetime(2019, 1, 1), datetime.fromisoformat(END), calendar)
    args = SimpleNamespace(lab=lab_path, signal="walkforward_ts")
    dates, symbols, comp, amount, mats = lab_inputs(args, [("amihud_20", 1.0), ("amount_20", -1.0)])
    pool = pool_mask(comp, amount >= 5e6, 0.6)
    combined = two_stage(comp, pool, mats)
    actual = to_matrix(current, "signal", {d: i for i, d in enumerate(dates)},
                       {s: j for j, s in enumerate(symbols)}, combined.shape)
    if not np.array_equal(np.isnan(actual), np.isnan(combined)):
        raise ValueError("Archived combined signal missingness differs from reconstruction")
    error = float(np.nanmax(np.abs(actual-combined)))
    result = {"combined": current, "first_stage": base, "rebuilt_combined": to_signal(combined, dates, symbols)}
    overlaps = []
    for i, dt in enumerate(dates):
        old_top = set(np.argsort(np.nan_to_num(actual[i], nan=-np.inf))[-20:])
        new_top = set(np.argsort(np.nan_to_num(combined[i], nan=-np.inf))[-20:])
        overlaps.append({"date": dt, "top20_overlap": len(old_top & new_top)/20})
    pl.DataFrame(overlaps).write_parquet(output/"archived_rebuilt_top20_overlap.parquet")
    for name, factors in [("amihud_only", mats[:1]), ("amount_only", mats[1:])]:
        result[name] = to_signal(two_stage(comp, pool, factors), dates, symbols)
    for name, frame in result.items():
        frame.write_parquet(output/f"signal_{name}.parquet")
    save(output/"signal_audit.json", {"effective_start": str(dates[0]), "effective_end": str(dates[-1]),
         "reconstructed_combined_max_error": error, "reconstruction_is_exact": error <= 1e-8,
         "top20_mean_overlap": float(np.mean([r["top20_overlap"] for r in overlaps])),
         "ablation_control": "rebuilt_combined", "primary_portfolio_signal": "archived combined",
         "input_sha256": {n: sha(signal_dir/f"{n}.parquet") for n in ["walkforward_ts", "twostage_qmt"]},
         "production_signal_files_overwritten": False})
    return result


def jobs(calendar):
    days = [d for d in calendar if datetime(2019, 1, 1) <= d <= datetime.fromisoformat(END)]
    cases = []
    def add(label, start, end, count, signal="combined", stress=False):
        cases.append({"id": f"{label}_k{count}", "start": start, "end": end, "count": count,
                      "signal": signal, "stress": stress})
    for count in [10, 7]:
        add("full", "2019-01-01", END, count)
        for year in range(2019, 2027):
            add(f"year{year}", f"{year}-01-01", min(f"{year}-12-31", END), count)
        for phase in range(1, 5):
            add(f"phase{phase}", days[phase].strftime("%Y-%m-%d"), END, count)
        for year in range(2021, 2026):
            add(f"start{year}", f"{year}-01-01", END, count)
        add("development", "2019-01-01", "2022-12-31", count)
        add("historical_validation", "2023-01-01", "2025-12-31", count)
        add("stress", "2019-01-01", END, count, stress=True)
    for signal in ["first_stage", "amihud_only", "amount_only", "rebuilt_combined"]:
        add(f"ablate_{signal}", "2019-01-01", END, 10, signal)
    assert len(cases) == 46
    return cases


def run(lab_path, output, strict=True):
    output.mkdir(parents=True, exist_ok=True)
    lab = AlphaLab(lab_path)
    calendar = sorted(pl.read_parquet(lab.daily_path/"000300.SSE.parquet", columns=["datetime"])["datetime"].to_list())
    sources = [HERE/"research.py", HERE/"engine.py", HERE/"STUDY.md", HERE/"factor_audit.py",
               HERE.parent/"ashare_strategy.py", HERE.parent/"ashare_backtesting.py",
               HERE.parent/"two_stage_signal.py", HERE.parent/"st_filter.py", HERE.parent/"risk_manager.py"]
    if strict:
        sources.append(HERE/"strict_engine.py")
        sources.append(HERE/"EXECUTION_REVISION.md")
    source_hashes = {str(p.relative_to(HERE.parent)): sha(p) for p in sources}
    if (output/"source_manifest.json").exists():
        if json.loads((output/"source_manifest.json").read_text(encoding="utf-8")) != source_hashes:
            raise ValueError("Source changed; use a new output directory")
        signals = {name: pl.read_parquet(output/f"signal_{name}.parquet")
                   for name in ["combined", "first_stage", "amihud_only", "amount_only", "rebuilt_combined"]}
    else:
        signals = prepare_signals(lab_path, output, calendar)
        save(output/"source_manifest.json", source_hashes)
        for source in sources:
            dest = output/"sources"/source.relative_to(HERE.parent)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    cases = jobs(calendar)
    save(output/"trial_ledger.json", cases)
    periods = require_st_periods(lab_path)
    prepared = {name: filter_st_next_day(frame, periods) for name, frame in signals.items()}
    symbols = filter_boards(sorted(signals["combined"]["vt_symbol"].unique().to_list()), parse_boards("star,bse"))
    history = None
    results = []
    for index, case in enumerate(cases, 1):
        path = output/f"{case['id']}.json"
        if path.exists():
            results.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        if history is None:
            dates = [d for d in calendar if datetime(2019, 1, 1) <= d <= datetime.fromisoformat(END)]
            history = ColumnarHistory(lab, symbols, dates, Interval.DAILY, dates[0], dates[-1])
        start, end = datetime.fromisoformat(case["start"]), datetime.fromisoformat(case["end"])
        require_signal_coverage(signals[case["signal"]], start, end, calendar)
        engine_class = StrictAuditedEngine if strict else AuditedEngine
        engine = engine_class(lab, st_periods=periods, slippage=0.003 if case["stress"] else 0.001,
                               commission_rate=0.0005 if case["stress"] else 0.00025,
                               min_commission=10.0 if case["stress"] else 5.0)
        engine.set_parameters(vt_symbols=symbols, interval=Interval.DAILY, start=start, end=end,
                              capital=50000, annual_days=242)
        engine.add_strategy(BudgetStrategy, dict(BASE_SETTING, top_k=case["count"]), prepared[case["signal"]])
        engine.history_data = history
        engine.dts = {d for d in history.dates if start <= d <= end}
        daily, trace = engine.checked_result()
        st_hits, buys, _ = count_st_buys(engine, periods)
        if st_hits:
            raise ValueError("ST buy found; reject this run")
        result = {**case, **summary(daily), "st_buys": st_hits, "buys": buys,
                  "minimum_cash": float(trace["cash"].min()), "maximum_positions": int(trace["positions"].max()),
                  "halts": engine.strategy.risk.halt_count, "rejects": engine.rejects,
                  "accounting_reconciled": True, "strict_execution": strict,
                  "execution_adjustments": len(getattr(engine, "execution_adjustments", [])),
                  "source_manifest_sha256": sha(output/"source_manifest.json")}
        daily.write_parquet(output/f"{case['id']}_daily.parquet")
        trace.write_parquet(output/f"{case['id']}_account.parquet")
        trades = [{"datetime": t.datetime, "symbol": t.vt_symbol, "direction": t.direction.value,
                   "price": t.price, "quantity_adjusted": t.volume} for t in engine.trades.values()]
        pl.DataFrame(trades).write_parquet(output/f"{case['id']}_trades.parquet")
        save(path, result)
        results.append(result)
        print(f"COMPLETE {index}/{len(cases)}", json.dumps(result, ensure_ascii=True), flush=True)
        del engine, daily, trace
        gc.collect()
    save(output/"all_results.json", results)
    print("ALL COMPLETE", len(results), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", default="D:/WorkSpace/alpha_lab/ashare10y_v2")
    parser.add_argument("--output", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v2"))
    parser.add_argument("--legacy-engine", action="store_true", help="Only for reproducing the archived pre-audit engine")
    args = parser.parse_args()
    logging.getLogger("vnpy.alpha").setLevel(logging.ERROR)
    run(args.lab, args.output, strict=not args.legacy_engine)
