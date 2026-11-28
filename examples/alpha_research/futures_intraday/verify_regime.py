"""Verify the generated standalone CTA against the final fold batch replay."""
import importlib.util
import json
import numpy as np
import pandas as pd
from vnpy.trader.constant import Interval
from vnpy_ctastrategy.backtesting import BacktestingEngine

from research_engine import FuturesEngine
from round2_research import SPEC
from train_lgbm import HERE, simulate
from train_ridge import sha, write_json


def verify(directory=HERE / "output/regime_forest_v1", delivery=HERE / "output/regime_delivery"):
    module_spec = importlib.util.spec_from_file_location("generated_regime_strategy", delivery / "RegimeForestStrategy.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    metadata = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
    if sha(delivery / "regime_model.json") != metadata["model_sha256"]:
        raise ValueError("Delivered model differs from trained model")
    frame = pd.read_parquet(directory / "walk_forward_predictions.parquet")
    rows = []
    for product, subset in frame[frame.fold.eq(3)].groupby("product"):
        batch_daily, batch_trades = simulate(subset)
        spec = dict(SPEC, sessions=[["09:01", "10:15"], ["10:31", "11:30"], ["13:31", "15:00"]])
        engine = FuturesEngine(subset, {}, spec)
        for bar, row in zip(engine.history_data, subset.itertuples(), strict=True):
            bar.open_interest = row.close_oi
        engine.add_strategy(module.RegimeForestStrategy, {"bar_timestamp": "end"})
        daily, trades = engine.results()
        pd.testing.assert_frame_equal(batch_trades, trades)
        np.testing.assert_allclose(batch_daily.net_pnl, daily.net_pnl, rtol=0, atol=1e-10)
        original = subset.set_index("datetime").prediction_bp
        predictions = pd.DataFrame(engine.strategy.forecasts, columns=["datetime", "streaming_prediction_bp"])
        if predictions.empty:
            raise AssertionError("Streaming predictor was never called")
        predictions["batch_prediction_bp"] = predictions.datetime.map(original)
        np.testing.assert_allclose(predictions.streaming_prediction_bp, predictions.batch_prediction_bp, rtol=0, atol=1e-10)
        predictions.to_parquet(directory / f"streaming_{product}_check.parquet", index=False)
        # Also run the delivered class in the unmodified upstream CTA engine.
        native = BacktestingEngine()
        native.output = lambda message: None
        native.set_parameters(vt_symbol=subset.iloc[0].vt_symbol, interval=Interval.MINUTE,
                              start=subset.datetime.min().to_pydatetime(), end=subset.datetime.max().to_pydatetime(),
                              rate=0, slippage=1, size=10, pricetick=1, capital=50000)
        native.history_data = engine.history_data
        native.add_strategy(module.RegimeForestStrategy, {"bar_timestamp": "end"})
        native.run_backtesting()
        if len(native.strategy.forecasts) != len(engine.strategy.forecasts):
            raise AssertionError("Native CTA engine forecast count differs")
        if native.trades or batch_trades.shape[0]:
            raise AssertionError("Expected the actual unqualified final-fold model to stay flat")
        for (stamp, score), (reference_stamp, reference) in zip(native.strategy.forecasts, engine.strategy.forecasts, strict=True):
            if stamp != reference_stamp or abs(score-reference) > 1e-10:
                raise AssertionError("Native CTA engine forecasts differ")
        rows.append({"product": product, "bars": len(subset), "prediction_checks": len(predictions),
                     "prediction_max_error": float((predictions.streaming_prediction_bp-predictions.batch_prediction_bp).abs().max()),
                     "trades_match": True, "daily_net_pnl_match": True, "native_cta_engine_verified": True})
    result = {"verified_standalone_strategy_sha256": sha(delivery / "RegimeForestStrategy.py"),
              "model_sha256": metadata["model_sha256"], "final_fold_only": True,
              "later_period_evaluated": False, "products": rows}
    write_json(directory / "streaming_verification.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    verify()
