"""Next-hour household power forecasting helpers.

Data: UCI Individual Household Electric Power Consumption
(one house in Sceaux, France, 2006-2010), resampled to hourly means.
Target: mean Global_active_power (kW) in the next hour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
WINDOWS = [6, 24, 72, 168]
FEATURES = (
    [f"lag_{lag}h" for lag in LAGS]
    + [f"roll_mean_{w}h" for w in WINDOWS]
    + [f"roll_std_{w}h" for w in WINDOWS]
    + ["hour", "dayofweek", "month", "is_weekend", "hour_sin", "hour_cos"]
)
HIGH_USAGE_KW = 2.0


def load_hourly(path: str) -> pd.Series:
    """Load the raw UCI minute file and resample to hourly mean kW."""
    raw = pd.read_csv(
        path,
        sep=";",
        usecols=["Date", "Time", "Global_active_power"],
        na_values=["?"],
        low_memory=False,
    )
    stamps = pd.to_datetime(raw["Date"] + " " + raw["Time"], dayfirst=True)
    series = pd.Series(
        pd.to_numeric(raw["Global_active_power"], errors="coerce").to_numpy(),
        index=stamps,
        name="kw",
    ).sort_index()
    hourly = series.resample("h").mean()
    # Keep only the contiguous span with enough coverage; fill short gaps.
    hourly = hourly.interpolate(limit=6).dropna()
    return hourly


def build_features(series: pd.Series) -> pd.DataFrame:
    """Feature frame aligned so row t predicts hour t+1 (no leakage)."""
    frame = pd.DataFrame(index=series.index)
    for lag in LAGS:
        frame[f"lag_{lag}h"] = series.shift(lag - 1)
    shifted = series.shift(0)
    for window in WINDOWS:
        frame[f"roll_mean_{window}h"] = shifted.rolling(window).mean()
        frame[f"roll_std_{window}h"] = shifted.rolling(window).std()
    nxt = series.index + pd.Timedelta(hours=1)
    frame["hour"] = nxt.hour
    frame["dayofweek"] = nxt.dayofweek
    frame["month"] = nxt.month
    frame["is_weekend"] = (nxt.dayofweek >= 5).astype(int)
    frame["hour_sin"] = np.sin(2 * np.pi * nxt.hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * nxt.hour / 24)
    frame["target"] = series.shift(-1)
    # Keep the final row (target unknown yet): it is the live forecast row.
    return frame.dropna(subset=FEATURES)


def features_from_history(history: pd.Series) -> pd.DataFrame:
    """One feature row from an hourly history ending at the last known hour."""
    frame = build_features(history)
    if frame.empty:
        raise ValueError("Need at least 169 hourly readings of history.")
    return frame.iloc[[-1]][FEATURES]


def forecast_next(model, history: pd.Series) -> dict:
    row = features_from_history(history)
    value = float(model.predict(row)[0])
    return {
        "forecast_kw": round(max(value, 0.0), 3),
        "last_hour_kw": round(float(history.iloc[-1]), 3),
        "high_usage_alert": bool(value >= HIGH_USAGE_KW),
        "next_hour": str(history.index[-1] + pd.Timedelta(hours=1)),
    }


def backtest_last_24h(model, history: pd.Series) -> pd.DataFrame:
    """Actual vs one-step forecast for the last 24 hours of history."""
    frame = build_features(history)
    tail = frame.iloc[-25:-1]
    preds = model.predict(tail[FEATURES])
    out = pd.DataFrame(
        {
            "hour": tail.index + pd.Timedelta(hours=1),
            "actual_kw": tail["target"].round(3).to_numpy(),
            "forecast_kw": np.round(np.maximum(preds, 0), 3),
        }
    )
    out["abs_error_kw"] = (out["actual_kw"] - out["forecast_kw"]).abs().round(3)
    out["anomaly"] = out["abs_error_kw"] > 1.0
    return out
