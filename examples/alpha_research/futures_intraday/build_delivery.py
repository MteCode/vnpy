"""Generate self-contained strategy files without account credentials."""
import hashlib
import importlib.util
import json
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
QMT = HERE.parent / "ashare_multi_factor/qmt_builtin"


def build():
    output = HERE / "output/delivery"
    output.mkdir(parents=True, exist_ok=True)
    core = (HERE / "shared_core.py").read_text(encoding="utf-8")
    block = re.search(r"# FUTURES_CORE-BEGIN\n.*?# FUTURES_CORE-END\n", core, re.S).group(0)
    vnpy = (HERE / "vnpy_intraday_channel.py").read_text(encoding="utf-8")
    standalone = re.sub(r"# FUTURES_CORE-BEGIN\n.*?# FUTURES_CORE-END\n", lambda _: block, vnpy, flags=re.S)
    (output / "vnpy_intraday_channel.py").write_text(standalone, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("futures_qmt_copies", QMT / "make_qmt_copies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.make_copies("futures_intraday_qmt.py")
    for name in ["futures_intraday_qmt_gbk.py", "futures_intraday_qmt_paste.py"]:
        (output / name).write_bytes((QMT / name).read_bytes())
    (output / "qmt_settings.template.json").write_bytes((HERE / "qmt_settings.template.json").read_bytes())
    (output / "README.md").write_bytes((HERE / "README.md").read_bytes())
    for source, target in [(HERE / "output/portable_backtest/summary.json", "backtest_summary.json"),
                           (HERE / "data/edb_rb/download_summary.json", "data_coverage.json")]:
        if source.exists():
            (output / target).write_bytes(source.read_bytes())
    manifest = {"core_sha256": hashlib.sha256(block.encode()).hexdigest(),
                "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in output.iterdir() if p.is_file() and p.name != "manifest.json"},
                "accounts_embedded": False, "live_trading_started": False,
                "performance_qualified": False}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    archive = output.parent / "futures_intraday_delivery.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
        for path in output.iterdir():
            if path.is_file():
                package.write(path, path.name)
        bars = HERE / "data/edb_rb/bars.parquet"
        if bars.exists():
            package.write(bars, "data/bars.parquet")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    build()
