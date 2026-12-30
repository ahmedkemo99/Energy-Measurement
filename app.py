"""Gradio demo: typed readings or an uploaded hourly CSV -> next-hour forecast."""
from __future__ import annotations

from pathlib import Path

import gradio as gr
import pandas as pd
from xgboost import XGBRegressor

from energy import backtest_last_24h, forecast_next

ROOT = Path(__file__).resolve().parent
MODEL = XGBRegressor()
MODEL.load_model(ROOT / "models" / "energy_model.json")
SAMPLE = ROOT / "data" / "sample_hourly.csv"


def _history_from_frame(frame: pd.DataFrame) -> pd.Series:
    cols = {c.lower(): c for c in frame.columns}
    time_col = cols.get("timestamp") or cols.get("datetime") or frame.columns[0]
    kw_col = cols.get("kw") or cols.get("global_active_power") or frame.columns[1]
    history = pd.Series(
        pd.to_numeric(frame[kw_col], errors="coerce").to_numpy(),
        index=pd.to_datetime(frame[time_col]),
        name="kw",
    ).sort_index().dropna()
    return history.resample("h").mean().interpolate(limit=6).dropna()


def predict_typed(last_24h: str, same_hour_yesterday: float,
                  same_hour_last_week: float) -> str:
    """Build a 240h history: sample week scaled so its last day matches input."""
    values = [float(v) for v in last_24h.replace(",", " ").split()]
    if len(values) != 24:
        return "Please enter exactly 24 hourly kW values (oldest to newest)."
    base = _history_from_frame(pd.read_csv(SAMPLE))
    history = base.copy()
    history.iloc[-24:] = values
    history.iloc[-48] = same_hour_yesterday
    history.iloc[-168] = same_hour_last_week
    out = forecast_next(MODEL, history)
    alert = "  HIGH-USAGE ALERT" if out["high_usage_alert"] else ""
    return (f"Next hour forecast: {out['forecast_kw']} kW{alert}\n"
            f"Last hour: {out['last_hour_kw']} kW")


def predict_csv(file) -> tuple[str, pd.DataFrame]:
    if file is None:
        return "Upload an hourly CSV with timestamp,kw columns.", pd.DataFrame()
    history = _history_from_frame(pd.read_csv(file.name))
    out = forecast_next(MODEL, history)
    table = backtest_last_24h(MODEL, history)
    anomalies = int(table["anomaly"].sum())
    alert = "  HIGH-USAGE ALERT" if out["high_usage_alert"] else ""
    summary = (f"Next hour ({out['next_hour']}) forecast: "
               f"{out['forecast_kw']} kW{alert}\n"
               f"Last hour: {out['last_hour_kw']} kW | "
               f"anomalous hours in last 24h: {anomalies}")
    return summary, table


with gr.Blocks(title="Energy Measurement") as demo:
    gr.Markdown("# Energy Measurement\nNext-hour household power forecast (kW).")
    with gr.Tab("Type readings"):
        typed = gr.Textbox(
            label="Last 24 hourly readings (kW, oldest to newest)",
            value="0.62 0.58 0.55 0.51 0.49 0.52 0.71 0.95 1.10 0.88 "
                  "0.76 0.82 0.91 0.85 0.79 0.84 0.97 1.15 1.38 1.52 "
                  "1.44 1.31 1.42 1.42",
        )
        yesterday = gr.Number(label="Same hour yesterday (kW)", value=1.28)
        last_week = gr.Number(label="Same hour last week (kW)", value=1.05)
        typed_out = gr.Textbox(label="Forecast")
        gr.Button("Forecast next hour").click(
            predict_typed, [typed, yesterday, last_week], typed_out
        )
    with gr.Tab("Upload CSV"):
        upload = gr.File(label="Hourly CSV (timestamp,kw)", file_types=[".csv"])
        csv_out = gr.Textbox(label="Forecast")
        table_out = gr.Dataframe(label="Last 24h: actual vs forecast")
        gr.Button("Forecast from CSV").click(
            predict_csv, upload, [csv_out, table_out]
        )

if __name__ == "__main__":
    demo.launch()
