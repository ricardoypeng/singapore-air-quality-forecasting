"""Lightweight HTTP server and inference API for the Singapore PM2.5 frontend.

Serves static frontend assets and exposes JSON endpoints backed by the
validation-selected best model (blend_catboost_80_analog_20).

Run from the repository root with the project's Python environment:
    python -B frontend/server.py --port 8000
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
import threading
import traceback
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np

from source.comparison import Cohort, load_cohort
from source.experiment_features import compact_values
from source.experiment_paths import CHECKPOINTS as DEFAULT_CHECKPOINTS_DIR
from source.experiment_paths import MATRIX as DEFAULT_MATRIX_PATH
from source.features import calendar_features
from source.forecasting import score_forecast
from source.notebook_utils import suppress_accelerate_matmul_warnings

BEST_MODEL_NAME = "blend_catboost_80_analog_20"
MAX_RANGE_ORIGINS = 720  # Up to 30 days of hourly origins per request
MAX_BODY_BYTES = 1_048_576  # 1 MiB JSON request body limit
REQUEST_TIMEOUT_SECONDS = 30.0
STATIC_ALLOWLIST = frozenset({"/index.html", "/styles.css", "/app.js"})

SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "typical_clear": {
        "label": "Typical Clear Day (晴朗常态)",
        "east_current": 14.0,
        "east_trend_24h": 0.0,
        "regional_offset": 0.5,
        "temperature_c": 29.0,
        "humidity_pct": 76.0,
        "wind_speed_ms": 3.2,
        "wind_dir_deg": 120.0,
        "rainfall_mm": 0.0,
    },
    "elevated_haze": {
        "label": "Elevated Regional Haze (区域雾霾升高)",
        "east_current": 48.0,
        "east_trend_24h": 14.0,
        "regional_offset": 6.0,
        "temperature_c": 31.5,
        "humidity_pct": 68.0,
        "wind_speed_ms": 1.6,
        "wind_dir_deg": 220.0,
        "rainfall_mm": 0.0,
    },
    "rainy_monsoon": {
        "label": "Rainy Monsoon (季风降雨)",
        "east_current": 11.0,
        "east_trend_24h": -4.0,
        "regional_offset": -1.0,
        "temperature_c": 26.0,
        "humidity_pct": 91.0,
        "wind_speed_ms": 4.8,
        "wind_dir_deg": 35.0,
        "rainfall_mm": 6.5,
    },
    "calm_night": {
        "label": "Calm Humid Night (静风高湿夜间)",
        "east_current": 22.0,
        "east_trend_24h": 4.0,
        "regional_offset": 2.0,
        "temperature_c": 27.2,
        "humidity_pct": 85.0,
        "wind_speed_ms": 0.9,
        "wind_dir_deg": 180.0,
        "rainfall_mm": 0.0,
    },
}


def _resolve_single_path(
    explicit_arg: Path | None,
    env_var: str,
    default_path: Path,
    missing_default_msg: str,
) -> Path:
    if explicit_arg is not None:
        if not explicit_arg.is_file():
            raise FileNotFoundError(f"Specified file does not exist: {explicit_arg}")
        return explicit_arg.resolve()
    env_val = os.environ.get(env_var)
    if env_val:
        env_path = Path(env_val)
        if not env_path.is_file():
            raise FileNotFoundError(f"{env_var} points to a missing file: {env_path}")
        return env_path.resolve()
    if not default_path.is_file():
        raise FileNotFoundError(missing_default_msg)
    return default_path.resolve()


def _resolve_paths(
    checkpoint_arg: Path | None = None,
    matrix_arg: Path | None = None,
) -> tuple[Path, Path]:
    """Locate the best model checkpoint and aligned experiment matrices."""
    checkpoint = _resolve_single_path(
        checkpoint_arg,
        "PM25_CHECKPOINT_PATH",
        DEFAULT_CHECKPOINTS_DIR / f"{BEST_MODEL_NAME}.joblib",
        (
            f"Could not find {BEST_MODEL_NAME}.joblib. "
            "Pass --checkpoint or set PM25_CHECKPOINT_PATH / PM25_EXPERIMENT_DIR."
        ),
    )
    matrix = _resolve_single_path(
        matrix_arg,
        "PM25_MATRICES_PATH",
        DEFAULT_MATRIX_PATH,
        "Could not find matrices.npz. Pass --matrix or set PM25_MATRICES_PATH / PM25_EXPERIMENT_DIR.",
    )
    return checkpoint, matrix


SGT = timezone(timedelta(hours=8))


class _PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds MAX_BODY_BYTES."""


class _ClientInputError(ValueError):
    """Raised for invalid client-supplied request inputs (maps to HTTP 400)."""


def _parse_iso_hour(value: str) -> np.datetime64:
    """Parse an ISO-8601 date/time string and truncate to whole hour (SGT)."""
    text = value.strip().replace(" ", "T")
    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    if len(text) == 10:
        text = f"{text}T00:00"
    elif len(text) == 13:
        text = f"{text}:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is not None:
            dt = dt.astimezone(SGT)
    except (ValueError, OverflowError) as exc:
        raise _ClientInputError(f"Invalid datetime format: {value!r}") from exc
    dt = dt.replace(minute=0, second=0, microsecond=0, tzinfo=None)
    return np.datetime64(f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}", "h")


def _fmt_hour(ts: Any) -> str:
    return str(np.datetime64(ts, "h"))


def _finite_float(
    payload: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    raw = payload.get(key, default)
    if raw is None or isinstance(raw, bool):
        raise _ClientInputError(f"{key} must be a finite number.")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise _ClientInputError(f"{key} must be a finite number.") from exc
    if not math.isfinite(value):
        raise _ClientInputError(f"{key} must be a finite number.")
    if min_val is not None and value < min_val:
        raise _ClientInputError(f"{key} must be >= {min_val}.")
    if max_val is not None and value > max_val:
        raise _ClientInputError(f"{key} must be <= {max_val}.")
    return value


def _parse_int(raw: Any, name: str) -> int:
    if isinstance(raw, bool) or raw is None:
        raise _ClientInputError(f"{name} must be an integer.")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        try:
            return int(raw.strip())
        except ValueError as exc:
            raise _ClientInputError(f"{name} must be an integer.") from exc
    if isinstance(raw, float) and math.isfinite(raw) and raw.is_integer():
        return int(raw)
    raise _ClientInputError(f"{name} must be an integer.")


def _pm25_band(value: float) -> str:
    if value <= 55.0:
        return "Normal"
    if value <= 150.0:
        return "Elevated"
    if value <= 250.0:
        return "High"
    return "Very High"


class ForecastService:
    """Loads the best model once and serves both historical-range and custom-future forecasts."""

    def __init__(self, checkpoint_path: Path, matrix_path: Path):
        self.checkpoint_path = checkpoint_path
        self.matrix_path = matrix_path

        payload = joblib.load(checkpoint_path)
        self.model = payload["model"]
        self.config = payload["config"]
        self.budget = payload.get("budget")
        self.encoder = payload.get("encoder")
        self.validation_metrics = payload["validation"]
        self.training_origins = int(payload.get("training_origins", 0))
        self.profile = self.config["input_profile"]
        if self.profile not in ("east", "five", "recent", "compact", "recent_compact"):
            raise ValueError(f"Unsupported profile: {self.profile}")
        if self.profile in ("compact", "recent_compact") and self.encoder is None:
            raise ValueError(f"Profile {self.profile!r} requires a fitted compact encoder.")
        self.model_name = str(payload.get("name") or checkpoint_path.stem)
        if self.model_name == BEST_MODEL_NAME:
            self.model_description = (
                "Validation-selected best model: 80% recent-weather CatBoost (500 trees) "
                "+ 20% analog local-constant regression"
            )
        else:
            self.model_description = f"Loaded checkpoint model ({self.model_name}, profile={self.profile})"

        # Combine train + validation + test cohorts into a single chronological index
        cohorts: list[Cohort] = []
        split_labels: list[np.ndarray] = []
        self.split_ranges: dict[str, dict[str, Any]] = {}
        for split in ("train", "validation", "test"):
            cohort = load_cohort(matrix_path, split)
            cohorts.append(cohort)
            split_labels.append(np.full(len(cohort.origins), split, dtype="U10"))
            self.split_ranges[split] = {
                "count": int(len(cohort.origins)),
                "first": _fmt_hour(cohort.origins.min()),
                "last": _fmt_hour(cohort.origins.max()),
            }

        self.base = np.concatenate([c.base for c in cohorts], axis=0)
        self.recent = np.concatenate([c.recent for c in cohorts], axis=0)
        self.origins = np.concatenate([c.origins for c in cohorts], axis=0).astype("datetime64[h]")
        self.actual = np.concatenate([c.actual for c in cohorts], axis=0)
        self.current = np.concatenate([c.current for c in cohorts], axis=0)
        self.splits = np.concatenate(split_labels, axis=0)

        order = np.argsort(self.origins)
        self.base = self.base[order]
        self.recent = self.recent[order]
        self.origins = self.origins[order]
        self.actual = self.actual[order]
        self.current = self.current[order]
        self.splits = self.splits[order]

        self.origin_to_idx: dict[str, int] = {
            _fmt_hour(ts): idx for idx, ts in enumerate(self.origins)
        }
        self._predict_lock = threading.Lock()

    def metadata(self) -> dict[str, Any]:
        first_ts = self.origins[0]
        last_ts = self.origins[-1]
        candidate_periods = [
            {
                "id": "train_haze_2019",
                "label": "2019 Haze Episode (Train)",
                "start": "2019-09-13T00:00",
                "end": "2019-09-16T23:00",
                "split": "train",
            },
            {
                "id": "train_2022_oct",
                "label": "2022 Oct (Train)",
                "start": "2022-10-05T00:00",
                "end": "2022-10-08T00:00",
                "split": "train",
            },
            {
                "id": "val_2023_nov",
                "label": "2023 Nov (Validation)",
                "start": "2023-11-15T00:00",
                "end": "2023-11-18T00:00",
                "split": "validation",
            },
            {
                "id": "test_2024_oct",
                "label": "2024 Oct (Test)",
                "start": "2024-10-10T00:00",
                "end": "2024-10-13T00:00",
                "split": "test",
            },
            {
                "id": "test_2024_end",
                "label": "Latest 72h in Dataset (Test)",
                "start": f"{_fmt_hour(max(first_ts, last_ts - np.timedelta64(71, 'h')))}:00",
                "end": f"{_fmt_hour(last_ts)}:00",
                "split": str(self.splits[-1]),
            },
        ]
        quick_periods = []
        for p in candidate_periods:
            p_start = _parse_iso_hour(p["start"])
            p_end = _parse_iso_hour(p["end"])
            if np.any((self.origins >= p_start) & (self.origins <= p_end)):
                clamped_start = max(first_ts, p_start)
                clamped_end = min(last_ts, p_end)
                quick_periods.append({
                    **p,
                    "start": f"{_fmt_hour(clamped_start)}:00",
                    "end": f"{_fmt_hour(clamped_end)}:00",
                })
        default_period = next(
            (p for p in quick_periods if p["id"] == "val_2023_nov"),
            quick_periods[-1],
        )

        return {
            "model_name": self.model_name,
            "model_description": self.model_description,
            "input_profile": self.profile,
            "training_origins": self.training_origins,
            "validation_mse": round(float(self.validation_metrics["mse"]), 4),
            "validation_rmse": round(float(self.validation_metrics["rmse"]), 4),
            "validation_mae": round(float(self.validation_metrics["mae"]), 4),
            "horizons": [1, 2, 3, 4, 5, 6],
            "timezone": "Asia/Singapore (SGT, UTC+8)",
            "dataset_range": {
                "first": _fmt_hour(first_ts),
                "last": _fmt_hour(last_ts),
                "total_origins": int(len(self.origins)),
            },
            "default_range": {
                "start": default_period["start"],
                "end": default_period["end"],
            },
            "splits": self.split_ranges,
            "presets": SCENARIO_PRESETS,
            "quick_periods": quick_periods,
        }

    def _predict_design(self, base: np.ndarray, recent: np.ndarray) -> np.ndarray:
        if self.profile in ("compact", "recent_compact"):
            if self.encoder is None:
                raise ValueError(f"Profile {self.profile!r} requires a fitted compact encoder.")
            compact = self.encoder.transform(*compact_values(base, recent))
            x = compact if self.profile == "compact" else np.column_stack((base, recent, compact))
        elif self.profile == "recent":
            x = np.column_stack((base, recent))
        elif self.profile == "five":
            x = base
        elif self.profile == "east":
            x = base[:, :186]
        else:
            raise ValueError(f"Unsupported profile: {self.profile}")
        with self._predict_lock, suppress_accelerate_matmul_warnings("source.models"):
            if self.budget is not None:
                pred = np.asarray(self.model.predict(x, budget=self.budget), dtype=np.float64)
            else:
                pred = np.asarray(self.model.predict(x), dtype=np.float64)
        if pred.shape != (len(x), 6) or not np.isfinite(pred).all():
            raise RuntimeError("Model returned invalid or non-finite predictions.")
        return pred

    def _origin_detail(self, idx: int, pred_row: np.ndarray) -> dict[str, Any]:
        origin = self.origins[idx]
        history = self.base[idx, :144].reshape(24, 6)
        regions = self.base[idx, 186:].reshape(24, 4)
        hist_times = [
            _fmt_hour(origin - np.timedelta64(23 - i, "h")) for i in range(24)
        ]
        target_times = [
            _fmt_hour(origin + np.timedelta64(h, "h")) for h in range(1, 7)
        ]
        recent_row = self.recent[idx]
        weather = {
            "wind_u_ms": None if not np.isfinite(recent_row[0]) else round(float(recent_row[0]), 2),
            "wind_v_ms": None if not np.isfinite(recent_row[1]) else round(float(recent_row[1]), 2),
            "rainfall_mm": None if not np.isfinite(recent_row[2]) else round(float(recent_row[2]), 2),
            "temperature_c": None if not np.isfinite(recent_row[3]) else round(float(recent_row[3]), 2),
            "humidity_pct": None if not np.isfinite(recent_row[4]) else round(float(recent_row[4]), 1),
        }
        rounded_pred = [round(float(v), 2) for v in pred_row]
        return {
            "origin": _fmt_hour(origin),
            "split": str(self.splits[idx]),
            "current_east": round(float(self.current[idx]), 2),
            "history_times": hist_times,
            "history_east": [round(float(v), 2) for v in history[:, 0]],
            "regional_current": {
                "east": round(float(self.current[idx]), 2),
                "north": round(float(regions[-1, 0]), 2),
                "south": round(float(regions[-1, 1]), 2),
                "west": round(float(regions[-1, 2]), 2),
                "central": round(float(regions[-1, 3]), 2),
            },
            "weather": weather,
            "target_times": target_times,
            "predicted": rounded_pred,
            "actual": [round(float(v), 2) for v in self.actual[idx]],
            "bands": [_pm25_band(v) for v in rounded_pred],
        }

    def predict_range(self, start_str: str, end_str: str, horizon: int = 1) -> dict[str, Any]:
        if not 1 <= horizon <= 6:
            raise _ClientInputError("Horizon must be an integer between 1 and 6.")
        start_ts = _parse_iso_hour(start_str)
        end_ts = _parse_iso_hour(end_str)
        if end_ts < start_ts:
            raise _ClientInputError("End time must be greater than or equal to start time.")

        mask = (self.origins >= start_ts) & (self.origins <= end_ts)
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            raise _ClientInputError(
                f"No valid dataset origins found between {_fmt_hour(start_ts)} and {_fmt_hour(end_ts)}. "
                f"Dataset spans {_fmt_hour(self.origins[0])} to {_fmt_hour(self.origins[-1])} "
                "(some days with missing sensor records were excluded). "
                "For dates outside 2017-2024, use the 'Custom / Future Time' mode."
            )

        truncated = False
        if indices.size > MAX_RANGE_ORIGINS:
            indices = indices[:MAX_RANGE_ORIGINS]
            truncated = True

        preds = self._predict_design(self.base[indices], self.recent[indices])
        actuals = self.actual[indices]
        currents = self.current[indices]
        metrics = score_forecast(actuals, preds, currents)

        split_counts: dict[str, int] = {}
        for sp in self.splits[indices]:
            key = str(sp)
            split_counts[key] = split_counts.get(key, 0) + 1

        h_idx = horizon - 1
        series = []
        for pos, idx in enumerate(indices):
            origin = self.origins[idx]
            target_ts = origin + np.timedelta64(horizon, "h")
            series.append({
                "origin": _fmt_hour(origin),
                "target_time": _fmt_hour(target_ts),
                "split": str(self.splits[idx]),
                "current": round(float(currents[pos]), 2),
                "predicted": round(float(preds[pos, h_idx]), 2),
                "actual": round(float(actuals[pos, h_idx]), 2),
                "all_predicted": [round(float(v), 2) for v in preds[pos]],
                "all_actual": [round(float(v), 2) for v in actuals[pos]],
            })

        # Default focus origin: last point in selected range
        focus_detail = self._origin_detail(int(indices[-1]), preds[-1])

        return {
            "mode": "historical_range",
            "model_name": self.model_name,
            "requested_start": _fmt_hour(start_ts),
            "requested_end": _fmt_hour(end_ts),
            "horizon": horizon,
            "count": int(indices.size),
            "truncated": truncated,
            "max_origins": MAX_RANGE_ORIGINS,
            "split_counts": split_counts,
            "metrics": {
                "mse": round(float(metrics["mse"]), 4),
                "rmse": round(float(metrics["rmse"]), 4),
                "mae": round(float(metrics["mae"]), 4),
                "per_horizon_mse": [round(float(v), 4) for v in metrics["per_horizon_mse"]],
                "per_horizon_mae": [round(float(v), 4) for v in metrics["per_horizon_mae"]],
            },
            "series": series,
            "focus": focus_detail,
        }

    def predict_origin(self, origin_str: str) -> dict[str, Any]:
        ts = _parse_iso_hour(origin_str)
        idx = self.origin_to_idx.get(_fmt_hour(ts))
        if idx is None:
            raise _ClientInputError(f"Origin {_fmt_hour(ts)} is not in the prepared dataset.")
        pred = self._predict_design(self.base[idx:idx + 1], self.recent[idx:idx + 1])[0]
        return self._origin_detail(idx, pred)

    def predict_custom(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Predict for ANY user-selected timestamp (including future dates outside 2017-2024)."""
        raw_origin = payload.get("origin")
        origin_str = "" if raw_origin is None else str(raw_origin).strip()
        if not origin_str:
            raise _ClientInputError("Please choose a forecast origin date and time.")
        origin_ts = _parse_iso_hour(origin_str)

        raw_hours = payload.get("forecast_hours", 6)
        try:
            forecast_hours = _parse_int(raw_hours, "forecast_hours")
        except ValueError as exc:
            raise _ClientInputError("forecast_hours must be one of 6, 12, 18, or 24.") from exc
        if forecast_hours not in (6, 12, 18, 24):
            raise _ClientInputError("forecast_hours must be one of 6, 12, 18, or 24.")

        # Server-side safety bounds (intentionally wider than the UI form's typical Singapore ranges)
        regional_offset = _finite_float(payload, "regional_offset", 0.0, min_val=-100.0, max_val=100.0)
        temperature_c = _finite_float(payload, "temperature_c", 29.0, min_val=10.0, max_val=50.0)
        humidity_pct = _finite_float(payload, "humidity_pct", 78.0, min_val=0.0, max_val=100.0)
        wind_speed_ms = _finite_float(payload, "wind_speed_ms", 2.5, min_val=0.0, max_val=50.0)
        wind_dir_deg = _finite_float(payload, "wind_dir_deg", 120.0, min_val=0.0, max_val=360.0)
        rainfall_mm = _finite_float(payload, "rainfall_mm", 0.0, min_val=0.0, max_val=300.0)

        # Optional custom 24h East PM2.5 sequence
        custom_seq = payload.get("east_history_24h")
        if custom_seq is not None:
            if (
                not isinstance(custom_seq, list)
                or len(custom_seq) != 24
                or any(isinstance(v, bool) or v is None for v in custom_seq)
            ):
                raise _ClientInputError("east_history_24h must contain exactly 24 numeric values.")
            try:
                east_hist = np.asarray([float(v) for v in custom_seq], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise _ClientInputError("east_history_24h must contain exactly 24 numeric values.") from exc
            if not np.isfinite(east_hist).all() or (east_hist < 0).any() or (east_hist > 500.0).any():
                raise _ClientInputError("east_history_24h values must be finite numbers between 0 and 500.")
        else:
            east_current = _finite_float(payload, "east_current", 15.0, min_val=0.0, max_val=500.0)
            east_trend = _finite_float(payload, "east_trend_24h", 0.0, min_val=-200.0, max_val=200.0)
            # Build a smooth 24h trajectory ending at east_current with subtle diurnal variation
            start_val = min(500.0, max(0.0, east_current - east_trend))
            t = np.linspace(0.0, 1.0, 24)
            origin_hour = int(origin_ts.astype(np.int64) % 24)
            hours_24 = (origin_hour - np.arange(23, -1, -1)) % 24
            diurnal = 1.2 * np.sin(2.0 * np.pi * (hours_24 - 6) / 24.0)
            diurnal = diurnal - diurnal[-1]  # keep exact endpoint = east_current
            east_hist = np.clip(start_val + (east_current - start_val) * t + diurnal, 0.0, 500.0)

        # Convert meteorological wind speed & direction to (u, v) components
        rad = math.radians(wind_dir_deg)
        wind_u = -wind_speed_ms * math.sin(rad)
        wind_v = -wind_speed_ms * math.cos(rad)

        # 24h weather channels: [wind_u, wind_v, rainfall, temperature, humidity]
        weather_24 = np.tile(
            np.array([wind_u, wind_v, max(0.0, rainfall_mm), temperature_c, humidity_pct], dtype=np.float64),
            (24, 1),
        )
        # 24h other regions: [north, south, west, central]
        region_offsets = np.array([0.0, -0.4, 0.6, 0.2], dtype=np.float64) + regional_offset
        regions_24 = np.clip(east_hist[:, None] + region_offsets[None, :], 0.0, 500.0)

        # Latest-hour weather + full sensor coverage (1.0) & zero age (0.0 min)
        recent_vec = np.array(
            [
                wind_u,
                wind_v,
                max(0.0, rainfall_mm),
                temperature_c,
                humidity_pct,
                1.0, 1.0, 1.0, 1.0,
                0.0, 0.0, 0.0, 0.0,
            ],
            dtype=np.float64,
        )[None, :]

        # Direct 6h forecast, optionally extended in 6h blocks via roll-forward
        blocks = forecast_hours // 6
        cur_origin = origin_ts
        cur_east = east_hist.copy()
        cur_regions = regions_24.copy()
        cur_weather = weather_24.copy()

        all_target_times: list[str] = []
        all_preds: list[float] = []
        step_types: list[str] = []

        for block_idx in range(blocks):
            east_weather = np.concatenate((cur_east[:, None], cur_weather), axis=1)
            cal = calendar_features(np.array([cur_origin], dtype="datetime64[h]"))
            base = np.column_stack((
                east_weather.reshape(1, 144),
                cal,
                cur_regions.reshape(1, 96),
            ))
            pred6 = np.clip(self._predict_design(base, recent_vec)[0], 0.0, 500.0)
            mode_tag = "direct" if block_idx == 0 else "roll_forward"
            for h in range(1, 7):
                all_target_times.append(_fmt_hour(cur_origin + np.timedelta64(h, "h")))
                all_preds.append(round(float(pred6[h - 1]), 2))
                step_types.append(mode_tag)

            # Roll state forward by 6 hours if more blocks are requested
            cur_origin = cur_origin + np.timedelta64(6, "h")
            cur_east = np.concatenate((cur_east[6:], pred6))
            next_regions = np.clip(pred6[:, None] + region_offsets[None, :], 0.0, 500.0)
            cur_regions = np.concatenate((cur_regions[6:], next_regions), axis=0)

        hist_times = [
            _fmt_hour(origin_ts - np.timedelta64(23 - i, "h")) for i in range(24)
        ]

        return {
            "mode": "custom_future",
            "model_name": self.model_name,
            "origin": _fmt_hour(origin_ts),
            "forecast_hours": forecast_hours,
            "current_east": round(float(east_hist[-1]), 2),
            "history_times": hist_times,
            "history_east": [round(float(v), 2) for v in east_hist],
            "target_times": all_target_times,
            "predicted": all_preds,
            "step_types": step_types,
            "bands": [_pm25_band(v) for v in all_preds],
            "inputs_used": {
                "temperature_c": round(temperature_c, 1),
                "humidity_pct": round(humidity_pct, 1),
                "wind_speed_ms": round(wind_speed_ms, 1),
                "wind_dir_deg": round(wind_dir_deg, 0),
                "rainfall_mm": round(max(0.0, rainfall_mm), 1),
                "regional_offset": round(regional_offset, 1),
            },
        }


def make_handler(service: ForecastService):
    class FrontendHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

        def setup(self) -> None:
            if hasattr(self.request, "settimeout"):
                self.request.settimeout(REQUEST_TIMEOUT_SECONDS)
            super().setup()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stdout.write(f"[frontend] {self.address_string()} - {format % args}\n")
            sys.stdout.flush()

        def _send_json(self, data: Any, status: int = HTTPStatus.OK, *, head_only: bool = False) -> None:
            raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head_only:
                    self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return

        def _read_json_body(self) -> dict[str, Any]:
            if self.headers.get("Transfer-Encoding"):
                raise _ClientInputError("Transfer-Encoding is not supported; send a fixed Content-Length JSON body.")
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise _ClientInputError("Invalid Content-Length header.") from exc
            if length < 0:
                raise _ClientInputError("Invalid Content-Length header.")
            if length > MAX_BODY_BYTES:
                raise _PayloadTooLargeError(f"Request body exceeds {MAX_BODY_BYTES} bytes.")
            if length == 0:
                return {}
            try:
                body = self.rfile.read(length).decode("utf-8")
                parsed = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _ClientInputError(f"Invalid JSON request body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise _ClientInputError("JSON body must be an object.")
            return parsed

        def _resolve_static_path(self, path: str) -> str | None:
            if path == "/":
                path = "/index.html"
            if path in STATIC_ALLOWLIST:
                return path
            return None

        def _handle_get_or_head(self, *, head_only: bool) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/api/meta":
                    try:
                        self._send_json(service.metadata(), head_only=head_only)
                    except (BrokenPipeError, ConnectionResetError, TimeoutError):
                        return
                    except Exception:  # pragma: no cover - defensive error boundary
                        traceback.print_exc(file=sys.stderr)
                        self._send_json(
                            {"error": "Internal server error."},
                            status=HTTPStatus.INTERNAL_SERVER_ERROR,
                            head_only=head_only,
                        )
                    return
                if path == "/api/health":
                    self._send_json({"status": "ok", "model": service.model_name}, head_only=head_only)
                    return
                if path == "/favicon.ico":
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                    return
                static_path = self._resolve_static_path(path)
                if static_path is None:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND, head_only=head_only)
                    return
                self.path = static_path
                if head_only:
                    super().do_HEAD()
                else:
                    super().do_GET()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return

        def do_HEAD(self) -> None:
            self._handle_get_or_head(head_only=True)

        def do_GET(self) -> None:
            self._handle_get_or_head(head_only=False)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path not in ("/api/predict/range", "/api/predict/origin", "/api/predict/custom"):
                self._send_json({"error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                body = self._read_json_body()
                if path == "/api/predict/range":
                    raw_horizon = body.get("horizon", 1)
                    try:
                        horizon = _parse_int(raw_horizon, "horizon")
                    except ValueError as exc:
                        raise _ClientInputError("Horizon must be an integer between 1 and 6.") from exc
                    raw_start = body.get("start")
                    raw_end = body.get("end")
                    result = service.predict_range(
                        start_str="" if raw_start is None else str(raw_start),
                        end_str="" if raw_end is None else str(raw_end),
                        horizon=horizon,
                    )
                    self._send_json(result)
                    return
                if path == "/api/predict/origin":
                    raw_origin = body.get("origin")
                    result = service.predict_origin("" if raw_origin is None else str(raw_origin))
                    self._send_json(result)
                    return
                result = service.predict_custom(body)
                self._send_json(result)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except _PayloadTooLargeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            except _ClientInputError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception:  # pragma: no cover - defensive error boundary
                traceback.print_exc(file=sys.stderr)
                self._send_json({"error": "Internal server error."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return FrontendHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Singapore PM2.5 forecasting frontend server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to best model .joblib checkpoint")
    parser.add_argument("--matrix", type=Path, default=None, help="Path to matrices.npz")
    args = parser.parse_args()

    checkpoint_path, matrix_path = _resolve_paths(args.checkpoint, args.matrix)
    print(f"Loading model: {checkpoint_path}", flush=True)
    print(f"Loading matrices: {matrix_path}", flush=True)
    service = ForecastService(checkpoint_path, matrix_path)
    print(
        f"Ready! Loaded {service.model_name} "
        f"(Val MSE={service.validation_metrics['mse']:.4f}, "
        f"Dataset={service.origins[0]} to {service.origins[-1]}, "
        f"{len(service.origins):,} origins).",
        flush=True,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    server.daemon_threads = True
    url = f"http://{args.host}:{args.port}"
    print(f"Frontend server listening on {url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
