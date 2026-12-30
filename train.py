"""Train and compare next-hour forecasters on a chronological 80/20 split.

Usage: python train.py [path-to-household_power_consumption.txt]
Writes models/energy_model.json (XGBoost, plain-text format) and
results/metrics.json. Random Forest scores a hair better on MAE, but the
shipped model is XGBoost because it serializes to portable JSON instead of
a binary pickle.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from energy import FEATURES, build_features, load_hourly

ROOT = Path(__file__).resolve().parent


def score(y_true, y_pred) -> dict:
    return {
        "mae_kw": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_kw": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main() -> None:
    raw_path = sys.argv[1] if len(sys.argv) > 1 else "household_power_consumption.txt"
    hourly = load_hourly(raw_path)
    frame = build_features(hourly).dropna(subset=["target"])
    split = int(len(frame) * 0.8)
    train, test = frame.iloc[:split], frame.iloc[split:]
    print(f"hourly readings: {len(hourly)}  rows: {len(frame)}  "
          f"train: {len(train)}  test: {len(test)}")
    print(f"test span: {test.index.min()} .. {test.index.max()}")

    results = {"persistence": score(test["target"], test["lag_1h"])}

    forest = RandomForestRegressor(
        n_estimators=100, max_depth=12, min_samples_leaf=2,
        n_jobs=-1, random_state=42,
    )
    forest.fit(train[FEATURES], train["target"])
    results["random_forest"] = score(test["target"], forest.predict(test[FEATURES]))

    boost = XGBRegressor(
        n_estimators=600, learning_rate=0.05, max_depth=6,
        subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1,
    )
    boost.fit(train[FEATURES], train["target"])
    results["xgboost"] = score(test["target"], boost.predict(test[FEATURES]))

    best_name = "xgboost"
    improvement = 100 * (
        1 - results[best_name]["mae_kw"] / results["persistence"]["mae_kw"]
    )

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    boost.save_model(ROOT / "models" / "energy_model.json")
    payload = {
        "dataset": "UCI Individual Household Electric Power Consumption",
        "hourly_readings": int(len(hourly)),
        "split": "chronological 80/20",
        "models": results,
        "shipped_model": best_name,
        "mae_improvement_vs_persistence_pct": round(float(improvement), 1),
    }
    (ROOT / "results" / "metrics.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
