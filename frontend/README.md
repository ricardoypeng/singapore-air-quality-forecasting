# Frontend — Singapore East PM2.5 Forecasting

English | [简体中文](README.zh-CN.md)

A lightweight, dependency-free web frontend powered by the repository's validation-selected best model (`blend_catboost_80_analog_20`: 80% recent-weather CatBoost + 20% analog local-constant regression, Validation MSE `33.9715`).

## Features

1. **Historical Period Forecast (2017–2024, Train / Validation / Test)**
   - Select any start and end datetime across the full 2017–2024 dataset (`66,750` hourly origins spanning train, validation, and test — not limited to the test split).
   - View predicted vs actual PM2.5 curves for any horizon (`+1h` to `+6h`) along with period MSE / RMSE / MAE.
   - Click any point in the range chart to inspect its full 24-hour observed history and 6-hour ahead forecast trajectory.

2. **Custom / Any Future Time Forecast (Outside Dataset)**
   - Pick any arbitrary origin date and time (e.g., today or future dates) and forecast window (`6h` direct, or `12h` / `18h` / `24h` via 6-hour roll-forward holding the configured weather conditions constant).
   - Calendar features are computed dynamically from the selected timestamp, and inputs can be set via scenario presets, input fields, or a custom 24-hour East PM2.5 sequence.

## Quick Start

Run from the repository root using the Python environment that has `requirements.txt` installed (no extra web framework or Node.js packages needed):

```bash
python -B frontend/server.py --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### Optional Arguments / Environment Variables

- `--host` (default `127.0.0.1`)
- `--port` (default `8000`)
- `--checkpoint` or `PM25_CHECKPOINT_PATH`: explicit path to `blend_catboost_80_analog_20.joblib`
- `--matrix` or `PM25_MATRICES_PATH`: explicit path to `matrices.npz`
- `PM25_EXPERIMENT_DIR`: optional experiment root directory used to locate default checkpoints and matrices
