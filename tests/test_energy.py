import numpy as np
import pandas as pd
import pytest

from energy import FEATURES, backtest_last_24h, build_features, forecast_next


@pytest.fixture()
def history():
    idx = pd.date_range("2010-11-01", periods=400, freq="h")
    rng = np.random.default_rng(7)
    daily = 0.8 + 0.5 * np.sin(2 * np.pi * idx.hour / 24)
    return pd.Series(daily + rng.normal(0, 0.05, len(idx)), index=idx, name="kw")


class EchoModel:
    def predict(self, frame):
        return frame["lag_1h"].to_numpy()


def test_features_have_no_target_leakage(history):
    frame = build_features(history)
    assert set(frame.columns) == set(FEATURES + ["target"])
    # lag_1h is the current hour; target is the following hour.
    row = frame.iloc[0]
    stamp = frame.index[0]
    assert row["lag_1h"] == history.loc[stamp]
    assert row["target"] == history.loc[stamp + pd.Timedelta(hours=1)]


def test_forecast_shape(history):
    out = forecast_next(EchoModel(), history)
    assert out["forecast_kw"] == round(float(history.iloc[-1]), 3)
    assert out["high_usage_alert"] is False


def test_backtest_returns_24_rows(history):
    table = backtest_last_24h(EchoModel(), history)
    assert len(table) == 24
    assert {"actual_kw", "forecast_kw", "abs_error_kw", "anomaly"} <= set(table)


def test_short_history_rejected(history):
    with pytest.raises(ValueError):
        forecast_next(EchoModel(), history.iloc[:50])
