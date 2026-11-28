"""Build a standalone native CTA research strategy and its JSON model."""
import argparse
import inspect
import json
import shutil
from pathlib import Path

from regime_model import REGIME_FEATURES, JsonForest, make_regime_features
from train_lgbm import FEATURES, HERE, entry_time_allowed, make_features
from train_ridge import sha, write_json
from vnpy_regime_forest import RegimeForestStrategy


def build(model_directory, output):
    metadata = json.loads((model_directory / "model_metadata.json").read_text(encoding="utf-8"))
    if sha(model_directory / "model.json") != metadata["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    for name, checksum in metadata["source_sha256"].items():
        if sha(HERE / name) != checksum:
            raise ValueError(f"Source differs from training snapshot: {name}")
    output.mkdir(parents=True, exist_ok=True)
    imports = '''import hashlib
import json
import math
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from vnpy.trader.constant import Direction, Offset
from vnpy.trader.utility import BarGenerator
from vnpy_ctastrategy.base import EngineType
from vnpy_ctastrategy.template import CtaTemplate
'''
    code = '# Research only: not qualified for live use. Minute timestamp default: START.\n' + imports
    code += f'\nFEATURES = {FEATURES!r}\nREGIME_FEATURES = {REGIME_FEATURES!r}\n\n'
    for function in [entry_time_allowed, make_features, make_regime_features, JsonForest, RegimeForestStrategy]:
        code += inspect.getsource(function) + '\n\n'
    code = code.replace('str(Path(__file__).parent / "output/regime_forest_v1/model.json")',
                        'str(Path(__file__).with_name("regime_model.json"))')
    code = code.replace('model_sha256 = ""', f'model_sha256 = "{metadata["model_sha256"]}"')
    target = output / "RegimeForestStrategy.py"
    target.write_text(code, encoding="utf-8")
    compile(code, str(target), "exec")
    shutil.copyfile(model_directory / "model.json", output / "regime_model.json")
    shutil.copyfile(model_directory / "model_metadata.json", output / "model_metadata.json")
    settings = {"class_name": "RegimeForestStrategy", "bar_timestamp": "start", "capital": 50000,
                "size": 10, "pricetick": 1, "rate": 0, "slippage": 1,
                "fee_note": "native GUI rate=0 omits fixed commissions; use strict event replay for reported P&L",
                "qualified_for_live": False}
    write_json(output / "backtest_settings.json", settings)
    write_json(output / "manifest.json", {p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != "manifest.json"})
    print("Built standalone research CTA:", target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-directory", type=Path, default=HERE / "output/regime_forest_v1")
    parser.add_argument("--output", type=Path, default=HERE / "output/regime_delivery")
    args = parser.parse_args()
    build(args.model_directory, args.output)
