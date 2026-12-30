# Energy Measurement — Next-Hour Household Power Forecast

![Type readings](assets/energy_gui_text.png)
![Upload CSV](assets/energy_gui_file.png)

Predicts next hour's mean household power (kW) from lag features
(1–168 hours), rolling averages, and calendar features.

## Data

Real readings, not synthetic: [UCI Individual Household Electric Power
Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
— one house in Sceaux, France, 2006–2010. Minute readings resampled to
**34,211 hourly means**. A 240-hour real sample ships in
`data/sample_hourly.csv`.

## Results (chronological 80/20 split, no shuffling)

| Model | MAE (kW) | RMSE (kW) | R² |
|---|---:|---:|---:|
| Persistence (next hour = last hour) | 0.395 | 0.601 | 0.339 |
| Random Forest | **0.326** | 0.478 | 0.583 |
| XGBoost (shipped) | 0.329 | **0.476** | **0.586** |

Lag features cut forecast error by about **17%** versus repeating the
last hour. Random Forest wins MAE by a hair; XGBoost is shipped because
it serializes to portable JSON (`models/energy_model.json`) instead of a
binary pickle. Full numbers in `results/metrics.json`.

## Run the demo

```bash
pip install -r requirements.txt
python app.py
```

Two input modes: type the last 24 hourly readings (plus same hour
yesterday / last week), or upload an hourly CSV with `timestamp,kw`
columns. Output: next-hour forecast, a high-usage alert at ≥ 2 kW, and
(for CSV) a last-24h actual-vs-forecast backtest with anomaly flags.

Tested locally: typed readings ending at 1.42 kW → forecast **1.121 kW**;
the shipped 240-hour sample CSV → **0.736 kW** for 2010-11-26 22:00,
0 anomalous hours in the last 24h. Unit tests: `pytest tests -q` (4/4).

## Retrain

Download the raw file from UCI, then:

```bash
python train.py household_power_consumption.txt
```

## Honest limits

Trained on one house from 2006–2010. This is a demo forecaster, not a
calibrated meter for another home — retrain on local data before
trusting it elsewhere. The typed-input mode fills the longer history
(48h/168h lags) from the shipped sample week, so treat it as a demo of
the interface; the CSV mode uses only your uploaded history.
