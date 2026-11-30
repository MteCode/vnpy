"""One entry point for the fixed study, resumable artifacts and final integrity gate."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import zipfile
from pathlib import Path

import factor_audit
import execution_audit
import report
import research
import size_audit
import weight_diagnostics


def finish(lab, output):
    ledger = json.loads((output/"trial_ledger.json").read_text(encoding="utf-8"))
    if len(ledger) != 46 or any(not (output/f"{c['id']}.json").exists() for c in ledger):
        raise ValueError("The 46-case research matrix has not completed")
    audit = execution_audit.audit(Path(lab), output)
    if any(audit[key] for key in ["zero_volume_or_missing_fills", "non_round_lot_buy_fills", "t1_violations", "buy_budget_violations", "st_buys"]):
        raise ValueError("Execution integrity gate failed")
    if not (output/"timing_controls/sync_k7.json").exists():
        raise ValueError("Both timing control replays must finish before final report")
    timing_audit = execution_audit.audit(Path(lab), output/"timing_controls")
    if any(timing_audit[key] for key in ["zero_volume_or_missing_fills", "non_round_lot_buy_fills", "t1_violations", "buy_budget_violations", "st_buys"]):
        raise ValueError("Timing control integrity gate failed")
    previous = json.loads((output/"factors/label_data_manifest.json").read_text(encoding="utf-8"))
    changed = []
    for row in previous:
        path = Path(lab)/"daily"/(row["symbol"]+".parquet")
        stat = path.stat()
        if stat.st_size != row["size"] or stat.st_mtime_ns != row["mtime_ns"]:
            changed.append(row["symbol"])
    if changed:
        raise ValueError(f"Daily data changed during the study; replay from a frozen dataset: {changed[:5]}")
    metadata = {"daily_files_checked": len(previous), "daily_files_changed": 0, "python": platform.python_version(),
                "versions": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "polars", "scipy", "bottleneck"]}}
    (output/"environment_and_data_check.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Include every study module and the local implementations it imports.
    sources = list(Path(__file__).parent.glob("*.py")) + list(Path(__file__).parent.glob("*.md"))
    sources += [Path(__file__).parent.parent/name for name in ["compare_signals.py", "download_common.py",
                "factor_library.py", "factor_mining.py", "factor_signal.py", "ashare_dataset.py", "run_walkforward.py"]]
    sources.append(Path(__file__).parent.parent/"qmt_builtin/ashare20w_qmt.py")
    dependencies = {}
    for source in sources:
        relative = source.relative_to(Path(__file__).parent.parent)
        target = output/"sources"/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        dependencies[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    (output/"supplemental_source_manifest.json").write_text(json.dumps(dependencies, indent=2), encoding="utf-8")
    report.report(output)
    bundle = output.parent/(output.name+"_review_bundle.zip")
    files = [p for p in output.rglob("*") if p.is_file() and not (p.name.startswith("signal_") and p.suffix == ".parquet")
             and "__pycache__" not in p.parts]
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, str(path.relative_to(output)))
    with zipfile.ZipFile(bundle) as archive:
        if archive.testzip() is not None:
            raise ValueError("Bundle checksum verification failed")
    print("FINALIZED", output/"REPORT.md", "BUNDLE", bundle, flush=True)


def run(lab, output, finalize_only=False):
    output.mkdir(parents=True, exist_ok=True)
    if not finalize_only:
        factors = output/"factors"
        if not (factors/"factor_report.json").exists():
            factor_audit.run(lab, Path(lab)/"factor_lib/qlib_cn_v3/panel.npz", factors)
        weight_diagnostics.run(factors)
        if not (factors/"size_audit.json").exists():
            size_audit.run(lab, factors)
        research.run(lab, output, strict=True)
        if not (output/"timing_controls/sync_k7.json").exists():
            import timing_control
            timing_control.run(lab, output)
    finish(lab, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", default="D:/WorkSpace/alpha_lab/ashare10y_v2")
    parser.add_argument("--output", type=Path, default=Path("D:/WorkSpace/alpha_lab/ashare10y_v2/research/systematic_5w_v2"))
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    run(args.lab, args.output, args.finalize_only)
