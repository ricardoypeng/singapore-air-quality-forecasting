"""Unit and HTTP handler tests for frontend/server.py."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from frontend import server
from source.comparison import Cohort
from source.experiment_features import CompactEncoder, compact_values


class _DummyModel:
    def predict(self, x: np.ndarray) -> np.ndarray:
        # Return deterministic non-negative 6-step predictions based on row count
        base = np.full((len(x), 6), 15.0, dtype=np.float64)
        return base + np.arange(6, dtype=np.float64)[None, :]


class _BudgetRecordingModel:
    def __init__(self) -> None:
        self.seen_budgets: list[int | None] = []

    def predict(self, x: np.ndarray, budget: int | None = None) -> np.ndarray:
        self.seen_budgets.append(budget)
        return np.full((len(x), 6), float(budget or 0), dtype=np.float64)


def _build_synthetic_artifacts(tmp_dir: Path) -> tuple[Path, dict[str, Cohort]]:
    rng = np.random.default_rng(42)

    def make_split(start_hour: str, count: int) -> Cohort:
        origins = np.datetime64(start_hour, "h") + np.arange(count).astype("timedelta64[h]")
        base = np.abs(rng.normal(20.0, 3.0, size=(count, 282)))
        recent = np.column_stack((
            rng.normal(0.0, 1.0, size=(count, 2)),
            np.abs(rng.normal(0.5, 0.2, size=(count, 1))),
            rng.normal(29.0, 1.0, size=(count, 1)),
            rng.uniform(60.0, 90.0, size=(count, 1)),
            np.ones((count, 4)),
            np.zeros((count, 4)),
        ))
        actual = np.abs(rng.normal(18.0, 2.0, size=(count, 6)))
        current = base[:, 138].copy()
        return Cohort(base, recent, origins, actual, current, np.ones(count, dtype=bool))

    cohorts = {
        "train": make_split("2024-01-01T00", 6),
        "validation": make_split("2024-01-02T00", 4),
        "test": make_split("2024-01-03T00", 4),
    }

    compact_vals, compact_names = compact_values(cohorts["train"].base, cohorts["train"].recent)
    encoder = CompactEncoder.fit(compact_vals, compact_names)
    ckpt_path = tmp_dir / f"{server.BEST_MODEL_NAME}.joblib"
    joblib.dump(
        {
            "model": _DummyModel(),
            "config": {"input_profile": "recent_compact"},
            "encoder": encoder,
            "validation": {"mse": 33.9715, "rmse": 5.8285, "mae": 3.5},
            "training_origins": 6,
        },
        ckpt_path,
    )
    return ckpt_path, cohorts


def _invoke_handler(handler_cls, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
    raw_headers = dict(headers or {})
    if body is not None and "Content-Length" not in raw_headers:
        raw_headers["Content-Length"] = str(len(body))
    header_lines = "".join(f"{k}: {v}\r\n" for k, v in raw_headers.items())
    raw_req = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n{header_lines}\r\n".encode("utf-8")
    if body:
        raw_req += body

    out = io.BytesIO()

    class _FakeSocket:
        def makefile(self, mode: str, *_args, **_kwargs):
            return io.BytesIO(raw_req) if "r" in mode else out

        def sendall(self, data: bytes) -> None:
            out.write(data)

    with redirect_stdout(io.StringIO()):
        handler_cls(_FakeSocket(), ("127.0.0.1", 12345), None)
    raw_resp = out.getvalue()
    head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    status_line = head.splitlines()[0].decode("latin-1")
    status_code = int(status_line.split()[1])
    return status_code, resp_body


class FrontendServerHelpersTests(unittest.TestCase):
    def test_parse_iso_hour_sgt_and_timezone_conversion(self):
        self.assertEqual(server._parse_iso_hour("2024-10-10T05:30"), np.datetime64("2024-10-10T05", "h"))
        self.assertEqual(server._parse_iso_hour("2024-10-10"), np.datetime64("2024-10-10T00", "h"))
        # UTC midnight converts to 08:00 SGT
        self.assertEqual(server._parse_iso_hour("2024-10-10T00:15:00Z"), np.datetime64("2024-10-10T08", "h"))
        self.assertEqual(server._parse_iso_hour("2024-10-10T00:00+00:00"), np.datetime64("2024-10-10T08", "h"))
        self.assertEqual(server._parse_iso_hour("2024-10-10T08:45+08:00"), np.datetime64("2024-10-10T08", "h"))
        self.assertEqual(server._parse_iso_hour("0999-05-01T08:00"), np.datetime64("0999-05-01T08", "h"))
        for bad_dt in ("not-a-date", "9999-12-31T20:00Z", "0001-01-01T00:00+09:00"):
            with self.assertRaises(ValueError):
                server._parse_iso_hour(bad_dt)

    def test_finite_float_validation(self):
        self.assertEqual(server._finite_float({"x": "12.5"}, "x", 0.0, min_val=0.0, max_val=20.0), 12.5)
        for bad in (float("nan"), float("inf"), True, None, "abc", -1.0, 25.0):
            with self.assertRaises(ValueError):
                server._finite_float({"x": bad}, "x", 0.0, min_val=0.0, max_val=20.0)

    def test_resolve_paths_rejects_missing_explicit_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_ckpt = root / f"{server.BEST_MODEL_NAME}.joblib"
            default_matrix = root / "matrices.npz"
            default_ckpt.write_bytes(b"ckpt")
            default_matrix.write_bytes(b"mat")
            missing = root / "missing.file"

            with (
                patch.object(server, "DEFAULT_CHECKPOINTS_DIR", root),
                patch.object(server, "DEFAULT_MATRIX_PATH", default_matrix),
                patch.dict("os.environ", {}, clear=True),
            ):
                # Default fallback works when nothing explicit is provided
                ckpt, mat = server._resolve_paths()
                self.assertEqual(ckpt, default_ckpt.resolve())
                self.assertEqual(mat, default_matrix.resolve())

                # Explicit CLI args must not silently fall back to defaults
                with self.assertRaises(FileNotFoundError):
                    server._resolve_paths(checkpoint_arg=missing)
                with self.assertRaises(FileNotFoundError):
                    server._resolve_paths(matrix_arg=missing)

            # Explicit env vars must not silently fall back to defaults
            with (
                patch.object(server, "DEFAULT_CHECKPOINTS_DIR", root),
                patch.object(server, "DEFAULT_MATRIX_PATH", default_matrix),
                patch.dict("os.environ", {"PM25_CHECKPOINT_PATH": str(missing)}, clear=True),
            ):
                with self.assertRaises(FileNotFoundError):
                    server._resolve_paths()
            with (
                patch.object(server, "DEFAULT_CHECKPOINTS_DIR", root),
                patch.object(server, "DEFAULT_MATRIX_PATH", default_matrix),
                patch.dict("os.environ", {"PM25_MATRICES_PATH": str(missing)}, clear=True),
            ):
                with self.assertRaises(FileNotFoundError):
                    server._resolve_paths()

            # Whitespace-only env vars fall back to defaults consistently
            with (
                patch.object(server, "DEFAULT_CHECKPOINTS_DIR", root),
                patch.object(server, "DEFAULT_MATRIX_PATH", default_matrix),
                patch.dict(
                    "os.environ",
                    {"PM25_CHECKPOINT_PATH": "   ", "PM25_MATRICES_PATH": " \t "},
                    clear=True,
                ),
            ):
                ckpt, mat = server._resolve_paths()
                self.assertEqual(ckpt, default_ckpt.resolve())
                self.assertEqual(mat, default_matrix.resolve())

    def test_resolve_startup_paths_pins_shared_current_symlink_across_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "model_artifacts"
            rel_a = bundle / "releases" / "20260101T000000Z_aaaa"
            rel_b = bundle / "releases" / "20260102T000000Z_bbbb"
            for rel in (rel_a, rel_b):
                rel.mkdir(parents=True)
                (rel / f"{server.BEST_MODEL_NAME}.joblib").write_bytes(b"ckpt")
                (rel / "matrices.npz").write_bytes(b"mat")
                (rel / "model_manifest.json").write_text('{"model_name": "blend_catboost_80_analog_20"}\n', encoding="utf-8")

            current = bundle / "current"
            current.symlink_to(Path("releases") / rel_a.name)

            orig_resolve_parent = server._resolve_pinned_parent
            switched = False

            def _resolve_and_switch(parent: Path, cache: dict[str, Path]) -> Path:
                nonlocal switched
                resolved = orig_resolve_parent(parent, cache)
                if not switched:
                    switched = True
                    tmp_link = bundle / ".current.swap.tmp"
                    tmp_link.symlink_to(Path("releases") / rel_b.name)
                    tmp_link.replace(current)
                return resolved

            with (
                patch.object(server, "_resolve_pinned_parent", side_effect=_resolve_and_switch),
                patch.dict(
                    "os.environ",
                    {
                        "PM25_CHECKPOINT_PATH": str(current / f"{server.BEST_MODEL_NAME}.joblib"),
                        "PM25_MATRICES_PATH": str(current / "matrices.npz"),
                        "PM25_MANIFEST_PATH": str(current / "model_manifest.json"),
                    },
                    clear=True,
                ),
            ):
                ckpt, mat, manifest = server._resolve_startup_paths()

            self.assertEqual(ckpt.parent, rel_a.resolve())
            self.assertEqual(mat.parent, rel_a.resolve())
            self.assertIsNotNone(manifest)
            self.assertEqual(manifest.parent, rel_a.resolve())

    def test_load_startup_service_holds_shared_release_lock_against_concurrent_pruning(self):
        import threading
        from source import build_release_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "model_artifacts"
            rel_a = bundle / "releases" / "20260101T000000Z_aaaa"
            rel_a.mkdir(parents=True)
            ckpt_a, cohorts = _build_synthetic_artifacts(rel_a)
            mat_a = rel_a / "matrices.npz"
            mat_a.write_bytes(b"synthetic-matrix-a")
            (rel_a / "model_manifest.json").write_text(
                json.dumps({"model_name": server.BEST_MODEL_NAME}),
                encoding="utf-8",
            )
            current = bundle / "current"
            current.symlink_to(Path("releases") / rel_a.name)
            (bundle / ".release.lock").write_text("", encoding="utf-8")

            src_matrix = root / "src_matrices.npz"
            src_matrix.write_bytes(b"synthetic-matrix-b")

            reader_entered = threading.Event()
            allow_reader_finish = threading.Event()
            writer_done = threading.Event()
            writer_errors: list[BaseException] = []

            def _slow_load_cohort(path: Path, split: str) -> Cohort:
                reader_entered.set()
                allow_reader_finish.wait(timeout=5.0)
                # Ensure the pinned release directory and checkpoint still exist while reading
                self.assertTrue(path.is_file())
                self.assertTrue(ckpt_a.is_file())
                return cohorts[split]

            fake_payload = {
                "model": {"weights": [1, 2, 3]},
                "config": {"input_profile": "recent_compact"},
                "encoder": None,
                "budget": 10,
                "training_origins": 100,
                "validation": {"mse": 33.9715, "rmse": 5.8285, "mae": 3.5},
            }

            def _run_writer() -> None:
                try:
                    reader_entered.wait(timeout=5.0)
                    build_release_model.build_release_bundle(
                        src_matrix,
                        bundle,
                        max_val_mse=35.0,
                        git_sha="newsha",
                    )
                except BaseException as exc:  # pragma: no cover - asserted below
                    writer_errors.append(exc)
                finally:
                    writer_done.set()

            with (
                patch.object(server, "load_cohort", side_effect=_slow_load_cohort),
                patch.object(build_release_model, "comparison_configs", return_value={server.BEST_MODEL_NAME: {"algorithm": "blend"}}),
                patch.object(build_release_model, "implementation_hashes", return_value={}),
                patch.object(build_release_model, "load_cohort", side_effect=["train", "valid"]),
                patch.object(build_release_model, "prepare_designs", return_value={}),
                patch.object(build_release_model, "train_candidate", return_value=fake_payload),
                patch.dict(
                    "os.environ",
                    {
                        "PM25_CHECKPOINT_PATH": str(current / f"{server.BEST_MODEL_NAME}.joblib"),
                        "PM25_MATRICES_PATH": str(current / "matrices.npz"),
                        "PM25_MANIFEST_PATH": str(current / "model_manifest.json"),
                    },
                    clear=True,
                ),
            ):
                writer = threading.Thread(target=_run_writer)
                writer.start()

                def _release_reader_later() -> None:
                    reader_entered.wait(timeout=5.0)
                    # Give writer time to reach _release_switch_lock and verify it stays blocked
                    writer_done.wait(timeout=0.25)
                    self.assertFalse(writer_done.is_set(), "Writer should wait for shared reader lock before pruning")
                    self.assertTrue(rel_a.is_dir(), "Old release must not be pruned while reader is loading")
                    allow_reader_finish.set()

                gate = threading.Thread(target=_release_reader_later)
                gate.start()
                with redirect_stdout(io.StringIO()):
                    service, resolved_ckpt, resolved_mat = server._load_startup_service()
                gate.join(timeout=5.0)
                writer.join(timeout=10.0)

            self.assertEqual(writer_errors, [])
            self.assertTrue(writer_done.is_set())
            self.assertEqual(resolved_ckpt.parent, rel_a.resolve())
            self.assertEqual(resolved_mat.parent, rel_a.resolve())
            self.assertEqual(service.model_name, server.BEST_MODEL_NAME)
            self.assertIsNotNone(service.model_manifest)
            # After reader released LOCK_SH, writer switched current and pruned rel_a
            self.assertNotEqual(current.resolve(), rel_a.resolve())
            self.assertFalse(rel_a.exists())


class FrontendServiceAndHandlerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.ckpt_path, cls.cohorts = _build_synthetic_artifacts(Path(cls._tmp.name))
        with patch.object(server, "load_cohort", side_effect=lambda _p, split: cls.cohorts[split]):
            cls.service = server.ForecastService(cls.ckpt_path, Path(cls._tmp.name) / "matrices.npz")
        cls.handler_cls = server.make_handler(cls.service)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_metadata_filters_quick_periods_and_provides_default_range(self):
        meta = self.service.metadata()
        self.assertEqual(meta["dataset_range"]["total_origins"], 14)
        self.assertIn("default_range", meta)
        self.assertTrue(len(meta["quick_periods"]) >= 1)
        # Every quick period must be clamped within [first, last]
        first_ts = server._parse_iso_hour(meta["dataset_range"]["first"])
        last_ts = server._parse_iso_hour(meta["dataset_range"]["last"])
        for period in meta["quick_periods"]:
            self.assertGreaterEqual(server._parse_iso_hour(period["start"]), first_ts)
            self.assertLessEqual(server._parse_iso_hour(period["end"]), last_ts)
        # Default range must be queryable without error
        res = self.service.predict_range(meta["default_range"]["start"], meta["default_range"]["end"], horizon=1)
        self.assertGreater(res["count"], 0)

    def test_predict_custom_direct_roll_and_validation(self):
        res = self.service.predict_custom({
            "origin": "2026-05-01T10:00",
            "forecast_hours": 12,
            "east_current": 18.0,
        })
        self.assertEqual(len(res["predicted"]), 12)
        self.assertEqual(res["step_types"][:6], ["direct"] * 6)
        self.assertEqual(res["step_types"][6:], ["roll_forward"] * 6)

        with self.assertRaises(ValueError):
            self.service.predict_custom({"origin": "2026-05-01T10:00", "forecast_hours": True})
        with self.assertRaises(ValueError):
            self.service.predict_custom({"origin": "2026-05-01T10:00", "forecast_hours": 6.9})
        with self.assertRaises(ValueError):
            self.service.predict_custom({
                "origin": "2026-05-01T10:00",
                "east_history_24h": [True] * 24,
            })
        with self.assertRaises(ValueError):
            self.service.predict_custom({
                "origin": "2026-05-01T10:00",
                "east_history_24h": [{}] * 24,
            })
        with self.assertRaises(ValueError):
            self.service.predict_custom({
                "origin": "2026-05-01T10:00",
                "east_history_24h": [15.0] * 23 + [501.0],
            })
        for bad_seq in ([15.0] * 23, [15.0] * 25, [-1.0] + [15.0] * 23, [float("nan")] + [15.0] * 23):
            with self.assertRaises(ValueError):
                self.service.predict_custom({
                    "origin": "2026-05-01T10:00",
                    "east_history_24h": bad_seq,
                })
        with self.assertRaisesRegex(ValueError, "choose a forecast origin"):
            self.service.predict_custom({"origin": None})

        # Valid 24h custom history sequence (ignores east_current/east_trend_24h)
        seq = [10.0 + i * 0.5 for i in range(24)]
        res_seq = self.service.predict_custom({
            "origin": "2026-05-01T10:00",
            "forecast_hours": 24,
            "east_current": "ignored-when-seq-given",
            "east_history_24h": seq,
        })
        self.assertEqual(res_seq["history_east"], seq)
        self.assertEqual(res_seq["current_east"], seq[-1])
        self.assertEqual(len(res_seq["predicted"]), 24)
        self.assertEqual(res_seq["step_types"][:6], ["direct"] * 6)
        self.assertEqual(res_seq["step_types"][6:], ["roll_forward"] * 18)

        # Zero east_current should not be silently clamped up to 1.0
        res_zero = self.service.predict_custom({
            "origin": "2026-05-01T10:00",
            "forecast_hours": 6,
            "east_current": 0.0,
            "east_trend_24h": 0.0,
        })
        self.assertEqual(res_zero["current_east"], 0.0)

        # High east_current with negative trend clamps start_val symmetrically at 500.0
        res_high = self.service.predict_custom({
            "origin": "2026-05-01T10:00",
            "forecast_hours": 6,
            "east_current": 490.0,
            "east_trend_24h": -50.0,
        })
        self.assertEqual(res_high["current_east"], 490.0)
        self.assertLessEqual(max(res_high["history_east"]), 500.0)
        self.assertLess(res_high["history_east"][12], 500.0)

    def test_predict_custom_wind_vector_convention(self):
        captured: list[tuple[np.ndarray, np.ndarray]] = []
        orig_predict = self.service._predict_design

        def _capture(base: np.ndarray, recent: np.ndarray) -> np.ndarray:
            captured.append((base.copy(), recent.copy()))
            return orig_predict(base, recent)

        with patch.object(self.service, "_predict_design", side_effect=_capture):
            # East wind (from 90 deg) blows westward: u = -speed, v = 0
            self.service.predict_custom({
                "origin": "2026-05-01T10:00",
                "forecast_hours": 6,
                "wind_speed_ms": 4.0,
                "wind_dir_deg": 90.0,
            })
            # South wind (from 180 deg) blows northward: u = 0, v = +speed
            self.service.predict_custom({
                "origin": "2026-05-01T10:00",
                "forecast_hours": 6,
                "wind_speed_ms": 3.0,
                "wind_dir_deg": 180.0,
            })

        self.assertAlmostEqual(float(captured[0][1][0, 0]), -4.0, places=6)
        self.assertAlmostEqual(float(captured[0][1][0, 1]), 0.0, places=6)
        self.assertAlmostEqual(float(captured[1][1][0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(captured[1][1][0, 1]), 3.0, places=6)

    def test_predict_design_supports_non_compact_profile_without_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "recent_model.joblib"
            joblib.dump(
                {
                    "model": _DummyModel(),
                    "config": {"input_profile": "recent"},
                    "encoder": None,
                    "validation": {"mse": 40.0, "rmse": 6.32, "mae": 4.0},
                    "training_origins": 6,
                },
                ckpt_path,
            )
            with patch.object(server, "load_cohort", side_effect=lambda _p, split: self.cohorts[split]):
                recent_service = server.ForecastService(ckpt_path, Path(tmp) / "matrices.npz")
            self.assertEqual(recent_service.model_name, "recent_model")
            self.assertEqual(recent_service.metadata()["model_name"], "recent_model")
            res = recent_service.predict_origin("2024-01-01T00:00")
            self.assertEqual(len(res["predicted"]), 6)
            recent_handler = server.make_handler(recent_service)
            status, body = _invoke_handler(recent_handler, "GET", "/api/health")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["model"], "recent_model")

    def test_predict_design_profiles_and_budget_forwarding(self):
        compact_vals, compact_names = compact_values(self.cohorts["train"].base, self.cohorts["train"].recent)
        encoder = CompactEncoder.fit(compact_vals, compact_names)

        with tempfile.TemporaryDirectory() as tmp:
            for profile, enc, budget in (
                ("compact", encoder, 300),
                ("five", None, 100),
                ("east", None, 50),
            ):
                ckpt_path = Path(tmp) / f"{profile}_model.joblib"
                model = _BudgetRecordingModel()
                joblib.dump(
                    {
                        "model": model,
                        "config": {"input_profile": profile},
                        "budget": budget,
                        "encoder": enc,
                        "validation": {"mse": 40.0, "rmse": 6.32, "mae": 4.0},
                        "training_origins": 6,
                    },
                    ckpt_path,
                )
                with patch.object(server, "load_cohort", side_effect=lambda _p, split: self.cohorts[split]):
                    svc = server.ForecastService(ckpt_path, Path(tmp) / "matrices.npz")
                res = svc.predict_origin("2024-01-01T00:00")
                self.assertEqual(res["predicted"], [float(budget)] * 6)
                self.assertEqual(svc.model.seen_budgets, [budget])

            # Missing encoder for compact profile fails fast at initialization
            bad_ckpt = Path(tmp) / "missing_encoder.joblib"
            joblib.dump(
                {
                    "model": _DummyModel(),
                    "config": {"input_profile": "recent_compact"},
                    "encoder": None,
                    "validation": {"mse": 40.0, "rmse": 6.32, "mae": 4.0},
                },
                bad_ckpt,
            )
            with patch.object(server, "load_cohort", side_effect=lambda _p, split: self.cohorts[split]):
                with self.assertRaises(ValueError):
                    server.ForecastService(bad_ckpt, Path(tmp) / "matrices.npz")

            # Unsupported profile also fails fast at initialization
            bad_profile_ckpt = Path(tmp) / "bad_profile.joblib"
            joblib.dump(
                {
                    "model": _DummyModel(),
                    "config": {"input_profile": "unknown_profile"},
                    "encoder": None,
                    "validation": {"mse": 40.0, "rmse": 6.32, "mae": 4.0},
                },
                bad_profile_ckpt,
            )
            with patch.object(server, "load_cohort", side_effect=lambda _p, split: self.cohorts[split]):
                with self.assertRaises(ValueError):
                    server.ForecastService(bad_profile_ckpt, Path(tmp) / "matrices.npz")

    def test_predict_range_boundaries_and_truncation(self):
        with self.assertRaises(ValueError):
            self.service.predict_range("2024-01-02T00:00", "2024-01-01T00:00", horizon=1)
        with self.assertRaises(ValueError):
            self.service.predict_range("2020-01-01T00:00", "2020-01-02T00:00", horizon=1)
        with self.assertRaises(ValueError):
            self.service.predict_range("2024-01-01T00:00", "2024-01-01T05:00", horizon=0)
        with self.assertRaises(ValueError):
            self.service.predict_range("2024-01-01T00:00", "2024-01-01T05:00", horizon=7)
        with patch.object(server, "MAX_RANGE_ORIGINS", 3):
            res = self.service.predict_range("2024-01-01T00:00", "2024-01-03T23:00", horizon=2)
            self.assertEqual(res["count"], 3)
            self.assertTrue(res["truncated"])
            self.assertEqual(res["max_origins"], 3)

        # Range spanning train + validation + test reports all split_counts and 6-horizon metrics
        res_all = self.service.predict_range("2024-01-01T00:00", "2024-01-03T23:00", horizon=3)
        self.assertEqual(res_all["count"], 14)
        self.assertFalse(res_all["truncated"])
        self.assertEqual(res_all["split_counts"], {"train": 6, "validation": 4, "test": 4})
        self.assertEqual(len(res_all["metrics"]["per_horizon_mse"]), 6)
        self.assertEqual(len(res_all["metrics"]["per_horizon_mae"]), 6)

    def test_http_static_allowlist_and_api_endpoints(self):
        for empty_env in (
            {"PM25_APP_VERSION": "", "PM25_MODEL_VERSION": ""},
            {"PM25_APP_VERSION": "   ", "PM25_MODEL_VERSION": " \t "},
        ):
            with patch.dict("os.environ", empty_env, clear=False):
                status, body = _invoke_handler(self.handler_cls, "GET", "/api/health")
                self.assertEqual(status, 200)
                health = json.loads(body)
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["app_version"], "dev")
                self.assertEqual(health["model_version"], "local")

        with patch.dict(
            "os.environ",
            {"PM25_APP_VERSION": "sha-abcdef123456", "PM25_MODEL_VERSION": "blend-1234"},
            clear=False,
        ):
            status, body = _invoke_handler(self.handler_cls, "GET", "/api/health")
            self.assertEqual(status, 200)
            health = json.loads(body)
            self.assertEqual(health["app_version"], "sha-abcdef123456")
            self.assertEqual(health["model_version"], "blend-1234")

        status, body = _invoke_handler(self.handler_cls, "HEAD", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")

        status, body = _invoke_handler(self.handler_cls, "GET", "/api/meta")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["dataset_range"]["total_origins"], 14)

        status, body = _invoke_handler(self.handler_cls, "HEAD", "/api/meta")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")

        status, body = _invoke_handler(self.handler_cls, "GET", "/favicon.ico")
        self.assertEqual(status, 204)
        self.assertEqual(body, b"")

        status, body = _invoke_handler(self.handler_cls, "HEAD", "/favicon.ico")
        self.assertEqual(status, 204)
        self.assertEqual(body, b"")

        status, _ = _invoke_handler(self.handler_cls, "POST", "/api/unknown", body=b"{}")
        self.assertEqual(status, 404)

        # Unknown POST endpoint returns 404 even if body is malformed JSON
        status, _ = _invoke_handler(self.handler_cls, "POST", "/api/unknown", body=b"{not-json")
        self.assertEqual(status, 404)

        for allowed in ("/", "/index.html", "/styles.css", "/app.js"):
            status, _ = _invoke_handler(self.handler_cls, "GET", allowed)
            self.assertEqual(status, 200, f"Expected GET 200 for {allowed}")
            status, _ = _invoke_handler(self.handler_cls, "HEAD", allowed)
            self.assertEqual(status, 200, f"Expected HEAD 200 for {allowed}")

        for forbidden in ("/server.py", "/README.md", "/../main.py"):
            status, _ = _invoke_handler(self.handler_cls, "GET", forbidden)
            self.assertEqual(status, 404, f"Expected GET 404 for {forbidden}")
            status, _ = _invoke_handler(self.handler_cls, "HEAD", forbidden)
            self.assertEqual(status, 404, f"Expected HEAD 404 for {forbidden}")

        # Valid /api/predict/origin and missing origin 400
        status, body = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/origin",
            body=json.dumps({"origin": "2024-01-01T00:00"}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["origin"], "2024-01-01T00")

        status, _ = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/origin",
            body=json.dumps({"origin": "2020-01-01T00:00"}).encode(),
        )
        self.assertEqual(status, 400)

        # Valid /api/predict/range and /api/predict/custom return 200
        status, body = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/range",
            body=json.dumps({
                "start": "2024-01-01T00:00",
                "end": "2024-01-01T05:00",
                "horizon": 2,
            }).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["count"], 6)

        status, body = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/custom",
            body=json.dumps({
                "origin": "2026-05-01T10:00",
                "forecast_hours": 6,
                "east_current": 15.0,
            }).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["predicted"]), 6)

        # Non-numeric objects in east_history_24h must return 400 (not 500)
        status, _ = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/custom",
            body=json.dumps({
                "origin": "2026-05-01T10:00",
                "east_history_24h": [{}] * 24,
            }).encode(),
        )
        self.assertEqual(status, 400)

        # Malformed JSON, invalid UTF-8, or non-object JSON body returns 400
        for bad_body in (b"{not-json", b"[1, 2, 3]", b"\xff\xfe"):
            status, _ = _invoke_handler(self.handler_cls, "POST", "/api/predict/custom", body=bad_body)
            self.assertEqual(status, 400)

        # Null datetime fields return 400 cleanly
        status, body = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/custom",
            body=json.dumps({"origin": None}).encode(),
        )
        self.assertEqual(status, 400)
        self.assertNotIn("None", json.loads(body)["error"])

        status, _ = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/range",
            body=json.dumps({"start": None, "end": None, "horizon": 1}).encode(),
        )
        self.assertEqual(status, 400)

        status, _ = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/origin",
            body=json.dumps({"origin": None}).encode(),
        )
        self.assertEqual(status, 400)

        status, _ = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/custom",
            body=json.dumps({"origin": "9999-12-31T20:00Z"}).encode(),
        )
        self.assertEqual(status, 400)

        # Invalid Content-Length headers return 400; oversized body returns 413
        for bad_len in ("-1", "abc"):
            status, _ = _invoke_handler(
                self.handler_cls,
                "POST",
                "/api/predict/custom",
                body=b"{}",
                headers={"Content-Length": bad_len},
            )
            self.assertEqual(status, 400)

        status, _ = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/custom",
            body=b"{}",
            headers={"Content-Length": str(server.MAX_BODY_BYTES + 1)},
        )
        self.assertEqual(status, 413)

        # Chunked transfer encoding without fixed Content-Length returns 400
        status, _ = _invoke_handler(
            self.handler_cls,
            "POST",
            "/api/predict/custom",
            body=b"2\r\n{}\r\n0\r\n\r\n",
            headers={"Transfer-Encoding": "chunked"},
        )
        self.assertEqual(status, 400)

        # Reject boolean, non-integer float, and out-of-range horizon with 400
        for bad_horizon in (True, 1.9, 0, 7, "abc"):
            payload = json.dumps({
                "start": "2024-01-01T00:00",
                "end": "2024-01-01T05:00",
                "horizon": bad_horizon,
            }).encode()
            status, _ = _invoke_handler(self.handler_cls, "POST", "/api/predict/range", body=payload)
            self.assertEqual(status, 400)

        # Non-finite or wrong-shape model outputs must raise RuntimeError -> HTTP 500 without leaking details
        for bad_pred in (np.full((1, 6), np.nan), np.full((1, 3), 15.0)):
            with patch.object(self.service.model, "predict", return_value=bad_pred):
                stderr_buf = io.StringIO()
                with redirect_stderr(stderr_buf):
                    status, body = _invoke_handler(
                        self.handler_cls,
                        "POST",
                        "/api/predict/origin",
                        body=json.dumps({"origin": "2024-01-01T00:00"}).encode(),
                    )
            self.assertEqual(status, 500)
            self.assertEqual(json.loads(body)["error"], "Internal server error.")

        # Internal errors (including KeyError/TypeError/ValueError) must return 500 without leaking details
        for exc in (
            RuntimeError("secret-path-details"),
            KeyError("secret-key"),
            TypeError("secret-type"),
            ValueError("secret-internal-value-error"),
        ):
            with patch.object(self.service, "predict_origin", side_effect=exc):
                stderr_buf = io.StringIO()
                with redirect_stderr(stderr_buf):
                    status, body = _invoke_handler(
                        self.handler_cls,
                        "POST",
                        "/api/predict/origin",
                        body=json.dumps({"origin": "2024-01-01T00:00"}).encode(),
                    )
            self.assertEqual(status, 500)
            data = json.loads(body)
            self.assertEqual(data["error"], "Internal server error.")
            self.assertNotIn("secret", data["error"])

        # Non-finite values in response payload fail JSON serialization as 500 (not 400)
        with patch.object(self.service, "predict_origin", return_value={"predicted": [float("nan")]}):
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                status, body = _invoke_handler(
                    self.handler_cls,
                    "POST",
                    "/api/predict/origin",
                    body=json.dumps({"origin": "2024-01-01T00:00"}).encode(),
                )
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(body)["error"], "Internal server error.")

        with patch.object(self.service, "metadata", side_effect=RuntimeError("secret-meta-details")):
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                status, body = _invoke_handler(self.handler_cls, "GET", "/api/meta")
        self.assertEqual(status, 500)
        data = json.loads(body)
        self.assertEqual(data["error"], "Internal server error.")
        self.assertNotIn("secret-meta-details", data["error"])

    def test_handler_timeout_and_broken_pipe_handling(self):
        timeouts: list[float] = []
        raw_req = b"GET /api/health HTTP/1.1\r\nHost: localhost\r\n\r\n"

        class _TimeoutAndBrokenPipeSocket:
            def settimeout(self, value: float) -> None:
                timeouts.append(value)

            def makefile(self, mode: str, *_args, **_kwargs):
                if "r" in mode:
                    return io.BytesIO(raw_req)

                class _BrokenWriter:
                    def write(self, _data: bytes) -> int:
                        raise BrokenPipeError("client disconnected")

                    def flush(self) -> None:
                        return None

                    def close(self) -> None:
                        return None

                return _BrokenWriter()

            def sendall(self, _data: bytes) -> None:
                raise BrokenPipeError("client disconnected")

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.handler_cls(_TimeoutAndBrokenPipeSocket(), ("127.0.0.1", 12345), None)
        self.assertEqual(timeouts, [server.REQUEST_TIMEOUT_SECONDS])

        # Broken pipe during a POST 404 or 400 error response should also exit cleanly
        for raw_post in (
            b"POST /api/unknown HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
            b"POST /api/predict/custom HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\n\r\n{bad",
        ):
            raw_req = raw_post
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.handler_cls(_TimeoutAndBrokenPipeSocket(), ("127.0.0.1", 12345), None)

    def test_split_ranges_handle_unsorted_cohort_origins(self):
        unsorted = {}
        for split, cohort in self.cohorts.items():
            rev = slice(None, None, -1)
            unsorted[split] = Cohort(
                cohort.base[rev],
                cohort.recent[rev],
                cohort.origins[rev],
                cohort.actual[rev],
                cohort.current[rev],
                cohort.original_rows[rev],
            )
        with patch.object(server, "load_cohort", side_effect=lambda _p, split: unsorted[split]):
            svc = server.ForecastService(self.ckpt_path, Path(self._tmp.name) / "matrices.npz")
        self.assertEqual(svc.split_ranges["train"]["first"], "2024-01-01T00")
        self.assertEqual(svc.split_ranges["train"]["last"], "2024-01-01T05")
        self.assertEqual(svc.split_ranges["test"]["first"], "2024-01-03T00")
        self.assertEqual(svc.split_ranges["test"]["last"], "2024-01-03T03")

    def test_origin_detail_bands_match_rounded_predictions(self):
        boundary_preds = np.array([[55.004, 55.006, 150.004, 150.006, 250.004, 250.006]], dtype=np.float64)
        with patch.object(self.service, "_predict_design", return_value=boundary_preds):
            detail = self.service.predict_origin("2024-01-01T00:00")
        self.assertEqual(detail["predicted"], [55.0, 55.01, 150.0, 150.01, 250.0, 250.01])
        self.assertEqual(
            detail["bands"],
            ["Normal", "Elevated", "Elevated", "High", "High", "Very High"],
        )

    def test_latest_72h_quick_period_is_exact_72_hours_inclusive(self):
        rng = np.random.default_rng(7)
        count = 100
        origins = np.datetime64("2024-01-01T00", "h") + np.arange(count).astype("timedelta64[h]")
        base = np.abs(rng.normal(20.0, 3.0, size=(count, 282)))
        recent = np.ones((count, 13), dtype=np.float64)
        actual = np.abs(rng.normal(18.0, 2.0, size=(count, 6)))
        current = base[:, 138].copy()
        cohorts = {
            "train": Cohort(base[:60], recent[:60], origins[:60], actual[:60], current[:60], np.ones(60, dtype=bool)),
            "validation": Cohort(base[60:80], recent[60:80], origins[60:80], actual[60:80], current[60:80], np.ones(20, dtype=bool)),
            "test": Cohort(base[80:], recent[80:], origins[80:], actual[80:], current[80:], np.ones(20, dtype=bool)),
        }
        with patch.object(server, "load_cohort", side_effect=lambda _p, split: cohorts[split]):
            svc = server.ForecastService(self.ckpt_path, Path(self._tmp.name) / "matrices.npz")
        meta = svc.metadata()
        latest = next(p for p in meta["quick_periods"] if p["id"] == "test_2024_end")
        res = svc.predict_range(latest["start"], latest["end"], horizon=1)
        self.assertEqual(res["count"], 72)

    def test_parse_server_args_env_defaults_and_port_validation(self):
        with patch.dict("os.environ", {"PM25_HOST": "0.0.0.0", "PORT": "9090"}, clear=False):
            args = server._parse_server_args([])
            self.assertEqual(args.host, "0.0.0.0")
            self.assertEqual(args.port, 9090)

            override = server._parse_server_args(["--host", "127.0.0.1", "--port", "8081"])
            self.assertEqual(override.host, "127.0.0.1")
            self.assertEqual(override.port, 8081)

        with patch.dict("os.environ", {"PM25_HOST": "   ", "PORT": "   "}, clear=False):
            whitespace_defaults = server._parse_server_args([])
            self.assertEqual(whitespace_defaults.host, "127.0.0.1")
            self.assertEqual(whitespace_defaults.port, 8000)

        for bad_port in ("not-a-port", "0", "-1", "65536"):
            with patch.dict("os.environ", {"PORT": bad_port}, clear=False):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    server._parse_server_args([])

        for bad_cli_port in ("0", "70000"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                server._parse_server_args(["--port", bad_cli_port])

    def test_install_sigterm_handler_triggers_graceful_shutdown_once(self):
        import signal
        import threading

        shutdown_called = threading.Event()
        call_count = 0

        class _FakeServer:
            def shutdown(self) -> None:
                nonlocal call_count
                call_count += 1
                shutdown_called.set()

        registered: dict[int, Any] = {}
        with patch.object(signal, "signal", side_effect=lambda sig, fn: registered.__setitem__(sig, fn)):
            server._install_sigterm_handler(_FakeServer())

        self.assertIn(signal.SIGTERM, registered)
        with redirect_stdout(io.StringIO()), patch.object(
            threading.Thread, "start", side_effect=AssertionError("Signal handler must not spawn threads")
        ):
            registered[signal.SIGTERM](signal.SIGTERM, None)
            registered[signal.SIGTERM](signal.SIGTERM, None)
            self.assertTrue(shutdown_called.wait(timeout=2.0))
        self.assertEqual(call_count, 1)

    def test_optional_manifest_loading_and_metadata_exposure(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "model_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "model_name": "blend_catboost_80_analog_20",
                        "git_sha": "abcdef123456",
                        "built_at_utc": "2026-12-05T12:00:00+00:00",
                        "evaluation_gate": {"max_val_mse": 35.0, "passed": True},
                        "files": {"matrices.npz": "0" * 64},
                        "extra_ignored": "secret",
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.dict("os.environ", {"PM25_MANIFEST_PATH": str(manifest_path)}, clear=False),
                patch.object(server, "load_cohort", side_effect=lambda _p, split: self.cohorts[split]),
            ):
                loaded = server._load_optional_manifest()
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["git_sha"], "abcdef123456")
                self.assertNotIn("extra_ignored", loaded)

                svc = server.ForecastService(self.ckpt_path, Path(self._tmp.name) / "matrices.npz")
                meta = svc.metadata()
                self.assertEqual(meta["model_manifest"]["model_name"], "blend_catboost_80_analog_20")

            for bad_manifest_payload in (
                {"model_name": "other_model", "git_sha": "111111"},
                {"git_sha": "111111"},
            ):
                mismatched = Path(tmp) / "mismatched_manifest.json"
                mismatched.write_text(json.dumps(bad_manifest_payload), encoding="utf-8")
                with (
                    patch.dict("os.environ", {"PM25_MANIFEST_PATH": str(mismatched)}, clear=False),
                    patch.object(server, "load_cohort", side_effect=lambda _p, split: self.cohorts[split]),
                ):
                    err = io.StringIO()
                    with redirect_stderr(err):
                        svc = server.ForecastService(self.ckpt_path, Path(self._tmp.name) / "matrices.npz")
                    self.assertIsNone(svc.model_manifest)
                    self.assertNotIn("model_manifest", svc.metadata())
                    self.assertIn("does not match loaded model", err.getvalue())

            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text("{not-json", encoding="utf-8")
            with patch.dict("os.environ", {"PM25_MANIFEST_PATH": str(bad_json)}, clear=False):
                with redirect_stderr(io.StringIO()):
                    self.assertIsNone(server._load_optional_manifest())

            nan_json = Path(tmp) / "nan.json"
            nan_json.write_text(
                '{"model_name": "blend_catboost_80_analog_20", "evaluation_gate": {"max_val_mse": NaN}}',
                encoding="utf-8",
            )
            with patch.dict("os.environ", {"PM25_MANIFEST_PATH": str(nan_json)}, clear=False):
                with redirect_stderr(io.StringIO()):
                    self.assertIsNone(server._load_optional_manifest())

            bad_utf8 = Path(tmp) / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
            with patch.dict("os.environ", {"PM25_MANIFEST_PATH": str(bad_utf8)}, clear=False):
                with redirect_stderr(io.StringIO()):
                    self.assertIsNone(server._load_optional_manifest())

            non_dict = Path(tmp) / "list.json"
            non_dict.write_text("[]", encoding="utf-8")
            with patch.dict("os.environ", {"PM25_MANIFEST_PATH": str(non_dict)}, clear=False):
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertIsNone(server._load_optional_manifest())
                self.assertIn("JSON object", err.getvalue())

            with patch.dict("os.environ", {"PM25_MANIFEST_PATH": str(Path(tmp) / "missing.json")}, clear=False):
                with redirect_stderr(io.StringIO()):
                    self.assertIsNone(server._load_optional_manifest())

            with patch.dict("os.environ", {"PM25_MANIFEST_PATH": "   "}, clear=False):
                self.assertIsNone(server._load_optional_manifest())

    def test_graceful_server_drains_within_bounded_timeout_when_request_hangs(self):
        import threading
        import time

        started = threading.Event()
        release = threading.Event()

        class _TestServer(server._GracefulThreadingHTTPServer):
            def finish_request(self, request: Any, client_address: Any) -> None:
                started.set()
                release.wait(timeout=10.0)

            def shutdown_request(self, request: Any) -> None:
                return

        httpd = _TestServer(("127.0.0.1", 0), self.handler_cls, drain_timeout=0.15, bind_and_activate=False)
        try:
            httpd.process_request(None, ("127.0.0.1", 12345))
            self.assertTrue(started.wait(timeout=2.0))

            err = io.StringIO()
            t0 = time.monotonic()
            with redirect_stderr(err):
                httpd.server_close()
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 1.0, f"Expected bounded shutdown drain, took {elapsed:.2f}s")
            self.assertIn("shutdown drain window", err.getvalue())
        finally:
            release.set()


if __name__ == "__main__":
    unittest.main()
