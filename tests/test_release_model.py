"""Unit tests for source/build_release_model.py."""

from __future__ import annotations

import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import joblib

from source import build_release_model, verify_release_bundle


class BuildReleaseModelTests(unittest.TestCase):
    def test_gate_passes_and_writes_manifest_and_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            matrix_path = tmp_path / "src" / "matrices.npz"
            matrix_path.parent.mkdir(parents=True)
            matrix_path.write_bytes(b"synthetic-matrix-bytes")
            out_dir = tmp_path / "bundle"
            stale_release = out_dir / "releases" / "20200101T000000Z_old0"
            stale_release.mkdir(parents=True)
            (stale_release / "old_model.joblib").write_bytes(b"stale")
            (out_dir / "current").symlink_to(Path("releases") / stale_release.name)

            fake_payload = {
                "model": {"weights": [1, 2, 3]},
                "config": {"input_profile": "recent_compact"},
                "encoder": None,
                "budget": 10,
                "training_origins": 100,
                "validation": {"mse": 33.9715, "rmse": 5.8285, "mae": 3.5},
            }

            with (
                patch.object(build_release_model, "comparison_configs", return_value={"blend_catboost_80_analog_20": {"algorithm": "blend"}}),
                patch.object(build_release_model, "implementation_hashes", return_value={"source/models/base.py": "abc"}),
                patch.object(build_release_model, "load_cohort", side_effect=["train", "valid"]),
                patch.object(build_release_model, "prepare_designs", return_value={}),
                patch.object(build_release_model, "train_candidate", return_value=fake_payload),
            ):
                manifest = build_release_model.build_release_bundle(
                    matrix_path,
                    out_dir,
                    max_val_mse=35.0,
                    git_sha="deadbeef1234",
                )

            current_dir = out_dir / "current"
            self.assertTrue(current_dir.is_symlink())
            self.assertTrue(manifest["evaluation_gate"]["passed"])
            self.assertEqual(manifest["git_sha"], "deadbeef1234")
            self.assertTrue((current_dir / "blend_catboost_80_analog_20.joblib").is_file())
            self.assertFalse(stale_release.exists())
            saved_payload = joblib.load(current_dir / "blend_catboost_80_analog_20.joblib")
            self.assertEqual(saved_payload["name"], "blend_catboost_80_analog_20")
            self.assertTrue((current_dir / "matrices.npz").is_file())
            self.assertTrue((current_dir / "model_manifest.json").is_file())
            self.assertEqual(list(out_dir.glob(".current.*.tmp")), [])
            self.assertEqual(list((out_dir / "releases").glob(".stage_*")), [])
            self.assertEqual(len(list((out_dir / "releases").iterdir())), 1)

            checksums = (current_dir / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(checksums), 3)
            parsed_checksums = dict(line.split("  ", 1)[::-1] for line in checksums)
            saved_manifest = json.loads((current_dir / "model_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_manifest["files"], manifest["files"])
            expected_checksums = {
                **manifest["files"],
                "model_manifest.json": build_release_model.file_sha256(current_dir / "model_manifest.json"),
            }
            self.assertEqual(parsed_checksums, expected_checksums)
            for filename, expected_sha in expected_checksums.items():
                self.assertEqual(build_release_model.file_sha256(current_dir / filename), expected_sha)
                self.assertEqual(stat.S_IMODE((current_dir / filename).stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(current_dir.resolve().stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE((current_dir / "SHA256SUMS").stat().st_mode), 0o644)

    def test_gate_rejects_model_above_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            matrix_path = tmp_path / "matrices.npz"
            matrix_path.write_bytes(b"synthetic-matrix-bytes")
            out_dir = tmp_path / "bundle"

            fake_payload = {
                "model": {"weights": [1]},
                "budget": 10,
                "training_origins": 100,
                "validation": {"mse": 42.5, "rmse": 6.52, "mae": 4.1},
            }

            with (
                patch.object(build_release_model, "comparison_configs", return_value={"blend_catboost_80_analog_20": {"algorithm": "blend"}}),
                patch.object(build_release_model, "implementation_hashes", return_value={}),
                patch.object(build_release_model, "load_cohort", side_effect=["train", "valid"]),
                patch.object(build_release_model, "prepare_designs", return_value={}),
                patch.object(build_release_model, "train_candidate", return_value=fake_payload),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    build_release_model.build_release_bundle(matrix_path, out_dir, max_val_mse=35.0)

            self.assertIn("Evaluation gate failed", str(ctx.exception))
            self.assertFalse((out_dir / "current").exists())

    def test_non_symlink_current_fails_fast_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            matrix_path = tmp_path / "matrices.npz"
            matrix_path.write_bytes(b"synthetic-matrix-bytes")
            out_dir = tmp_path / "bundle"
            (out_dir / "current").mkdir(parents=True)

            with (
                patch.object(
                    build_release_model,
                    "comparison_configs",
                    return_value={"blend_catboost_80_analog_20": {"algorithm": "blend"}},
                ),
                patch.object(build_release_model, "train_candidate") as mock_train,
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    build_release_model.build_release_bundle(matrix_path, out_dir, max_val_mse=35.0)

            self.assertIn("to be a symlink", str(ctx.exception))
            mock_train.assert_not_called()

    def test_write_failure_preserves_existing_bundle_and_cleans_staging_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            matrix_path = tmp_path / "src" / "matrices.npz"
            matrix_path.parent.mkdir(parents=True)
            matrix_path.write_bytes(b"synthetic-matrix-bytes")
            out_dir = tmp_path / "bundle"
            prev_release = out_dir / "releases" / "20200101T000000Z_prev"
            prev_release.mkdir(parents=True)
            prev_ckpt = prev_release / "old_model.joblib"
            prev_ckpt.write_bytes(b"previous-working-checkpoint")
            prev_matrix = prev_release / "matrices.npz"
            prev_matrix.write_bytes(b"previous-matrix-bytes")
            prev_manifest = prev_release / "model_manifest.json"
            prev_manifest.write_text('{"model_name": "old_model"}\n', encoding="utf-8")
            prev_sums = prev_release / "SHA256SUMS"
            prev_sums.write_text(
                "\n".join(
                    [
                        f"{build_release_model.file_sha256(prev_ckpt)}  old_model.joblib",
                        f"{build_release_model.file_sha256(prev_matrix)}  matrices.npz",
                        f"{build_release_model.file_sha256(prev_manifest)}  model_manifest.json",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            current_link = out_dir / "current"
            current_link.symlink_to(Path("releases") / prev_release.name)

            fake_payload = {
                "model": {"weights": [1, 2, 3]},
                "config": {"input_profile": "recent_compact"},
                "encoder": None,
                "budget": 10,
                "training_origins": 100,
                "validation": {"mse": 33.9715, "rmse": 5.8285, "mae": 3.5},
            }

            # Inject failure both at checkpoint write and at matrix copy after checkpoint write
            for fail_target, fail_attr in (
                (build_release_model.joblib, "dump"),
                (build_release_model.shutil, "copy2"),
            ):
                with (
                    patch.object(build_release_model, "comparison_configs", return_value={"blend_catboost_80_analog_20": {"algorithm": "blend"}}),
                    patch.object(build_release_model, "implementation_hashes", return_value={}),
                    patch.object(build_release_model, "load_cohort", side_effect=["train", "valid"]),
                    patch.object(build_release_model, "prepare_designs", return_value={}),
                    patch.object(build_release_model, "train_candidate", return_value=fake_payload),
                    patch.object(fail_target, fail_attr, side_effect=OSError("simulated io failure")),
                ):
                    with self.assertRaises(OSError):
                        build_release_model.build_release_bundle(matrix_path, out_dir, max_val_mse=35.0)

                self.assertEqual(current_link.resolve(), prev_release.resolve())
                self.assertEqual((current_link / "old_model.joblib").read_bytes(), b"previous-working-checkpoint")
                self.assertEqual((current_link / "matrices.npz").read_bytes(), b"previous-matrix-bytes")
                self.assertEqual((current_link / "model_manifest.json").read_text(encoding="utf-8"), '{"model_name": "old_model"}\n')
                self.assertFalse((current_link / "blend_catboost_80_analog_20.joblib").exists())
                self.assertEqual(list((out_dir / "releases").iterdir()), [prev_release])
                self.assertEqual(list(out_dir.glob(".current.*.tmp")), [])

    def test_concurrent_builds_preserve_valid_current_and_in_progress_staging_dirs(self):
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            matrix_path = tmp_path / "src" / "matrices.npz"
            matrix_path.parent.mkdir(parents=True)
            matrix_path.write_bytes(b"synthetic-matrix-bytes")
            out_dir = tmp_path / "bundle"
            other_stage = out_dir / "releases" / ".stage_concurrent_in_progress"
            other_stage.mkdir(parents=True)
            (other_stage / "partial.tmp").write_bytes(b"in-progress")

            fake_payload = {
                "model": {"weights": [1, 2, 3]},
                "config": {"input_profile": "recent_compact"},
                "encoder": None,
                "budget": 10,
                "training_origins": 100,
                "validation": {"mse": 33.9715, "rmse": 5.8285, "mae": 3.5},
            }

            barrier = threading.Barrier(2)
            errors: list[BaseException] = []

            def _worker(tag: str) -> None:
                try:
                    barrier.wait(timeout=5.0)
                    build_release_model.build_release_bundle(
                        matrix_path,
                        out_dir,
                        max_val_mse=35.0,
                        git_sha=tag,
                    )
                except BaseException as exc:  # pragma: no cover - surfaced in assertion below
                    errors.append(exc)

            with (
                patch.object(build_release_model, "comparison_configs", return_value={"blend_catboost_80_analog_20": {"algorithm": "blend"}}),
                patch.object(build_release_model, "implementation_hashes", return_value={}),
                patch.object(build_release_model, "load_cohort", side_effect=["train", "valid", "train", "valid"]),
                patch.object(build_release_model, "prepare_designs", return_value={}),
                patch.object(build_release_model, "train_candidate", return_value=fake_payload),
            ):
                t1 = threading.Thread(target=_worker, args=("sha-1",))
                t2 = threading.Thread(target=_worker, args=("sha-2",))
                t1.start()
                t2.start()
                t1.join(timeout=10.0)
                t2.join(timeout=10.0)

            self.assertEqual(errors, [])
            current_dir = out_dir / "current"
            self.assertTrue(current_dir.is_symlink())
            self.assertTrue(current_dir.is_dir())
            self.assertTrue((current_dir / "blend_catboost_80_analog_20.joblib").is_file())
            self.assertTrue((current_dir / "matrices.npz").is_file())
            self.assertTrue((current_dir / "model_manifest.json").is_file())
            self.assertTrue((current_dir / "SHA256SUMS").is_file())
            # In-progress sibling staging dir from another builder must not be pruned
            self.assertTrue(other_stage.is_dir())
            # Only the active release directory plus the simulated in-progress staging dir remain
            non_stage_releases = [
                p for p in (out_dir / "releases").iterdir() if not p.name.startswith(".stage_")
            ]
            self.assertEqual(len(non_stage_releases), 1)
            self.assertEqual(non_stage_releases[0].resolve(), current_dir.resolve())

    def test_load_production_config_validates_repo_config_and_rejects_bad_names(self):
        cfg = build_release_model.load_production_config()
        self.assertEqual(cfg["model_name"], "blend_catboost_80_analog_20")
        self.assertGreater(cfg["max_val_mse"], 0)
        self.assertGreaterEqual(cfg["threads"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            for bad_name in ("../escape", None, 123, True, ""):
                bad = Path(tmp) / "bad.json"
                bad.write_text(json.dumps({"model_name": bad_name, "max_val_mse": 35.0}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_release_model.load_production_config(bad)

            missing_mse = Path(tmp) / "missing_mse.json"
            missing_mse.write_text(json.dumps({"model_name": "blend_catboost_80_analog_20"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_release_model.load_production_config(missing_mse)

            for bad_mse in ("NaN", "inf", "-inf", "35.0", None, True, -1.0, 0.0):
                bad_cfg = Path(tmp) / "bad_mse.json"
                bad_cfg.write_text(
                    json.dumps({"model_name": "blend_catboost_80_analog_20", "max_val_mse": bad_mse}),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    build_release_model.load_production_config(bad_cfg)

            for bad_int_fields in ({"seed": -1}, {"seed": 42.5}, {"seed": True}, {"threads": 4.2}, {"threads": "4"}, {"threads": 0}):
                bad_cfg = Path(tmp) / "bad_int.json"
                bad_cfg.write_text(
                    json.dumps({"model_name": "blend_catboost_80_analog_20", "max_val_mse": 35.0, **bad_int_fields}),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    build_release_model.load_production_config(bad_cfg)

    def test_gate_rejects_non_finite_threshold_or_validation_mse(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            matrix_path = tmp_path / "matrices.npz"
            matrix_path.write_bytes(b"synthetic-matrix-bytes")
            out_dir = tmp_path / "bundle"

            for bad_threshold in (float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(ValueError):
                    build_release_model.build_release_bundle(
                        matrix_path, out_dir, max_val_mse=bad_threshold
                    )

            for bad_validation in (
                {"mse": float("nan"), "rmse": float("nan"), "mae": float("nan")},
                {"mse": 30.0, "rmse": float("inf"), "mae": 3.2},
                {"mse": 30.0, "rmse": 5.47, "mae": float("nan")},
            ):
                bad_payload = {
                    "model": {"weights": [1]},
                    "budget": 10,
                    "training_origins": 100,
                    "validation": bad_validation,
                }
                with (
                    patch.object(build_release_model, "comparison_configs", return_value={"blend_catboost_80_analog_20": {"algorithm": "blend"}}),
                    patch.object(build_release_model, "implementation_hashes", return_value={}),
                    patch.object(build_release_model, "load_cohort", side_effect=["train", "valid"]),
                    patch.object(build_release_model, "prepare_designs", return_value={}),
                    patch.object(build_release_model, "train_candidate", return_value=bad_payload),
                ):
                    with self.assertRaises(RuntimeError):
                        build_release_model.build_release_bundle(matrix_path, out_dir, max_val_mse=35.0)
                self.assertFalse((out_dir / "blend_catboost_80_analog_20.joblib").exists())
                self.assertFalse((out_dir / "matrices.npz").exists())

    def test_bundle_rejects_unknown_model_bool_ints_and_handles_empty_git_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            matrix_path = tmp_path / "matrices.npz"
            matrix_path.write_bytes(b"synthetic-matrix-bytes")
            out_dir = tmp_path / "bundle"

            with self.assertRaises(ValueError):
                build_release_model.build_release_bundle(matrix_path, out_dir, seed=True)
            with self.assertRaises(ValueError):
                build_release_model.build_release_bundle(matrix_path, out_dir, seed=-1)
            with self.assertRaises(ValueError):
                build_release_model.build_release_bundle(matrix_path, out_dir, threads=True)

            with patch.object(build_release_model, "comparison_configs", return_value={"known_model": {"algorithm": "blend"}}):
                with self.assertRaises(KeyError):
                    build_release_model.build_release_bundle(matrix_path, out_dir, model_name="unknown_model")

            fake_payload = {
                "model": {"weights": [1]},
                "config": {"input_profile": "recent_compact"},
                "encoder": None,
                "budget": 10,
                "training_origins": 100,
                "validation": {"mse": 30.0, "rmse": 5.47, "mae": 3.2},
            }
            for raw_sha_env, raw_sha_arg in (("", None), ("   ", None), ("", "   ")):
                with (
                    patch.dict("os.environ", {"GITHUB_SHA": raw_sha_env}, clear=False),
                    patch.object(build_release_model, "comparison_configs", return_value={"blend_catboost_80_analog_20": {"algorithm": "blend"}}),
                    patch.object(build_release_model, "implementation_hashes", return_value={}),
                    patch.object(build_release_model, "load_cohort", side_effect=["train", "valid"]),
                    patch.object(build_release_model, "prepare_designs", return_value={}),
                    patch.object(build_release_model, "train_candidate", return_value=fake_payload),
                ):
                    manifest = build_release_model.build_release_bundle(
                        matrix_path, out_dir, max_val_mse=35.0, git_sha=raw_sha_arg
                    )
                self.assertEqual(manifest["git_sha"], "local")

    def test_serving_requirements_stay_pinned_in_sync_with_training_requirements(self):
        repo_root = Path(__file__).resolve().parents[1]

        def _parse_pins(path: Path) -> dict[str, str]:
            pins: dict[str, str] = {}
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                self.assertIn("==", line, f"Expected exact pin in {path.name}: {line}")
                pkg, version = line.split("==", 1)
                pins[pkg.strip().lower()] = version.strip()
            return pins

        train_pins = _parse_pins(repo_root / "requirements.txt")
        serving_pins = _parse_pins(repo_root / "docker" / "requirements-serving.txt")
        self.assertTrue(serving_pins, "docker/requirements-serving.txt must not be empty")
        for pkg, version in serving_pins.items():
            self.assertIn(pkg, train_pins, f"Serving package {pkg!r} missing from requirements.txt")
            self.assertEqual(
                version,
                train_pins[pkg],
                f"Version skew for {pkg!r}: serving={version} vs training={train_pins[pkg]}",
            )

    def test_cli_main_forwards_config_defaults_and_overrides(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "production_model.json"
            cfg_path.write_text(
                json.dumps({"model_name": "base_model", "max_val_mse": 35.0, "seed": 42, "threads": 4}),
                encoding="utf-8",
            )
            matrix_path = tmp_path / "matrices.npz"
            out_dir = tmp_path / "out"

            captured: list[tuple[tuple, dict]] = []

            def _fake_bundle(*args, **kwargs):
                captured.append((args, kwargs))
                return {"validation_metrics": {"mse": 30.0}}

            with patch.object(build_release_model, "build_release_bundle", side_effect=_fake_bundle):
                with patch(
                    "sys.argv",
                    [
                        "build_release_model.py",
                        "--config",
                        str(cfg_path),
                        "--matrix",
                        str(matrix_path),
                        "--output-dir",
                        str(out_dir),
                    ],
                ), redirect_stdout(io.StringIO()):
                    build_release_model.main()

                with patch(
                    "sys.argv",
                    [
                        "build_release_model.py",
                        "--config",
                        str(cfg_path),
                        "--matrix",
                        str(matrix_path),
                        "--output-dir",
                        str(out_dir),
                        "--model-name",
                        "override_model",
                        "--seed",
                        "7",
                        "--threads",
                        "2",
                        "--max-val-mse",
                        "25.5",
                    ],
                ), redirect_stdout(io.StringIO()):
                    build_release_model.main()

            self.assertEqual(len(captured), 2)
            self.assertEqual(
                captured[0][1],
                {"model_name": "base_model", "seed": 42, "threads": 4, "max_val_mse": 35.0},
            )
            self.assertEqual(
                captured[1][1],
                {"model_name": "override_model", "seed": 7, "threads": 2, "max_val_mse": 25.5},
            )

    def test_cd_cache_fingerprint_covers_all_release_training_source_modules(self):
        import importlib
        import re
        import sys

        repo_root = Path(__file__).resolve().parents[1]
        cd_text = (repo_root / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8")
        match = re.search(r"FINGERPRINT:\s*\$\{\{\s*hashFiles\(([^)]+)\)\s*\}\}", cd_text)
        self.assertIsNotNone(match, "Could not locate FINGERPRINT hashFiles(...) in .github/workflows/cd.yml")
        patterns = re.findall(r"'([^']+)'", match.group(1))
        matched_paths = {
            p.relative_to(repo_root).as_posix()
            for pattern in patterns
            for p in repo_root.glob(pattern)
            if p.is_file()
        }

        for mod_name in (
            "source.prepare",
            "source.prepare_recent_weather",
            "source.build_experiment_matrices",
            "source.build_release_model",
        ):
            importlib.import_module(mod_name)
        from source.models import discover_models

        discover_models()

        source_dir = (repo_root / "source").resolve()
        # Exclude package init, reporting (plotting-only), bundle verifier (non-training), and standalone numpy modules
        excluded = {"source/__init__.py", "source/reporting.py", "source/verify_release_bundle.py"}
        missing: list[str] = []
        for name, mod in list(sys.modules.items()):
            if not name.startswith("source.") or name.startswith("source.numpy_"):
                continue
            mod_file = getattr(mod, "__file__", None)
            if not mod_file:
                continue
            resolved = Path(mod_file).resolve()
            try:
                rel = resolved.relative_to(repo_root).as_posix()
            except ValueError:
                continue
            if resolved.is_relative_to(source_dir) and rel not in excluded and rel not in matched_paths:
                missing.append(rel)

        self.assertEqual(
            sorted(missing),
            [],
            f"Modules imported by release training pipeline missing from cd.yml FINGERPRINT hashFiles: {sorted(missing)}",
        )

    def test_dockerfile_and_cd_stage_artifacts_in_real_directory(self):
        repo_root = Path(__file__).resolve().parents[1]
        dockerfile = (repo_root / "docker" / "Dockerfile").read_text(encoding="utf-8")
        dockerignore = (repo_root / "docker" / "Dockerfile.dockerignore").read_text(encoding="utf-8")
        cd_text = (repo_root / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8")

        self.assertNotIn("model_artifacts/current/", dockerfile)
        self.assertIn("--only-binary=:all:", dockerfile)
        self.assertIn('HOME="/tmp"', dockerfile)
        self.assertIn("install -d -m 0755 /app/artifacts", dockerfile)
        self.assertIn("ARG ARTIFACTS_DIR=docker_artifacts", dockerfile)
        self.assertIn("COPY --chmod=0444 ${ARTIFACTS_DIR}/${MODEL_NAME}.joblib", dockerfile)
        self.assertIn("COPY --chmod=0444 ${ARTIFACTS_DIR}/matrices.npz", dockerfile)
        self.assertIn("COPY --chmod=0444 ${ARTIFACTS_DIR}/model_manifest.json", dockerfile)
        self.assertIn("COPY --chmod=0444 production_model.json", dockerfile)
        self.assertIn("model_artifacts/", dockerignore.splitlines())
        self.assertIn("source/verify_release_bundle.py", cd_text)
        self.assertIn("--stage-dir docker_artifacts", cd_text)
        self.assertIn("cosign sign --yes --recursive", cd_text)

    def test_verify_release_bundle_validates_stages_and_rejects_tampering(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            matrix_path = tmp_path / "src" / "matrices.npz"
            matrix_path.parent.mkdir(parents=True)
            matrix_path.write_bytes(b"synthetic-matrix-bytes")
            out_dir = tmp_path / "bundle"
            stage_dir = tmp_path / "docker_artifacts"
            gh_out = tmp_path / "github_output.txt"

            fake_payload = {
                "model": {"weights": [1, 2, 3]},
                "config": {"input_profile": "recent_compact"},
                "encoder": None,
                "budget": 10,
                "training_origins": 100,
                "validation": {"mse": 33.5, "rmse": 5.7879, "mae": 3.4},
            }

            with (
                patch.object(build_release_model, "comparison_configs", return_value={"blend_catboost_80_analog_20": {"algorithm": "blend"}}),
                patch.object(build_release_model, "implementation_hashes", return_value={"source/models/base.py": "abc"}),
                patch.object(build_release_model, "load_cohort", side_effect=["train", "valid"]),
                patch.object(build_release_model, "prepare_designs", return_value={}),
                patch.object(build_release_model, "train_candidate", return_value=fake_payload),
            ):
                build_release_model.build_release_bundle(matrix_path, out_dir, max_val_mse=35.0)

            with redirect_stdout(io.StringIO()):
                verify_release_bundle.main(
                    [
                        "--bundle-dir",
                        str(out_dir / "current"),
                        "--model-name",
                        "blend_catboost_80_analog_20",
                        "--max-val-mse",
                        "35.0",
                        "--stage-dir",
                        str(stage_dir),
                        "--github-output",
                        str(gh_out),
                    ]
                )

            self.assertTrue(stage_dir.is_dir() and not stage_dir.is_symlink())
            self.assertEqual(stat.S_IMODE(stage_dir.stat().st_mode), 0o755)
            for fname in ("blend_catboost_80_analog_20.joblib", "matrices.npz", "model_manifest.json"):
                self.assertTrue((stage_dir / fname).is_file())
                self.assertEqual(stat.S_IMODE((stage_dir / fname).stat().st_mode), 0o644)
            outputs = dict(line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines())
            self.assertEqual(outputs["val_mse"], "33.5000")
            self.assertEqual(outputs["gate_max_val_mse"], "35.0000")

            # Reject stricter configured max_val_mse
            with self.assertRaises(ValueError):
                verify_release_bundle.verify_release_bundle(
                    out_dir / "current",
                    model_name="blend_catboost_80_analog_20",
                    expected_max_val_mse=30.0,
                )

            # Reject tampered artifact checksum
            (out_dir / "current" / "matrices.npz").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                verify_release_bundle.verify_release_bundle(
                    out_dir / "current",
                    model_name="blend_catboost_80_analog_20",
                    expected_max_val_mse=35.0,
                )

    def test_cd_concurrency_and_promotion_rollback_guards(self):
        import re

        repo_root = Path(__file__).resolve().parents[1]
        cd_text = (repo_root / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8")

        # No workflow-level concurrency (so new main pushes cannot cancel queued manual rollbacks)
        self.assertIsNone(re.search(r"^concurrency:", cd_text, flags=re.MULTILINE))

        # Both promote-production and rollback-production share the same job-level queue: max concurrency group
        promote_match = re.search(
            r"^  promote-production:\n(.*?)(?=^  \S|\Z)", cd_text, flags=re.MULTILINE | re.DOTALL
        )
        rollback_match = re.search(
            r"^  rollback-production:\n(.*?)(?=^  \S|\Z)", cd_text, flags=re.MULTILINE | re.DOTALL
        )
        self.assertIsNotNone(promote_match)
        self.assertIsNotNone(rollback_match)
        for job_block in (promote_match.group(1), rollback_match.group(1)):
            self.assertIn("group: cd-production-${{ github.ref }}", job_block)
            self.assertIn("cancel-in-progress: false", job_block)
            self.assertIn("queue: max", job_block)

        promote_body = promote_match.group(1)
        rollback_body = rollback_match.group(1)
        self.assertIn("application/vnd.oci.image.index.v1+json", promote_body)
        self.assertIn('--tag "${IMAGE_REF}:prod"', promote_body)
        self.assertIn('--tag "${IMAGE_REF}:${APP_VERSION}"', promote_body)
        self.assertIn("cosign verify", rollback_body)
        self.assertIn('--tag "${IMAGE_REF}:prod"', rollback_body)

    def test_cd_promotion_and_rollback_with_mock_registry(self):
        import os
        import stat
        import subprocess
        import sys
        import textwrap

        repo_root = Path(__file__).resolve().parents[1]
        cd_text = (repo_root / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8")

        def _extract_step_run(step_name_prefix: str) -> str:
            lines = cd_text.splitlines()
            start = None
            for idx, line in enumerate(lines):
                if f"- name: {step_name_prefix}" in line:
                    start = idx
                    break
            self.assertIsNotNone(start, f"Could not find step starting with {step_name_prefix!r}")
            run_idx = None
            for idx in range(start + 1, len(lines)):
                if lines[idx].strip() == "run: |":
                    run_idx = idx
                    break
            self.assertIsNotNone(run_idx, f"Could not find run block for {step_name_prefix!r}")
            block = []
            for idx in range(run_idx + 1, len(lines)):
                line = lines[idx]
                if line.strip() == "":
                    block.append("")
                    continue
                indent = len(line) - len(line.lstrip(" "))
                if indent < 10:
                    break
                block.append(line[10:])
            return "\n".join(block) + "\n"

        guard_script = _extract_step_run("Guard against overwriting newer :prod with an older commit")
        promote_script = _extract_step_run("Promote signed digest")
        rollback_script = _extract_step_run("Point :prod tag to verified rollback digest")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            git_dir = tmp_path / "repo"
            git_dir.mkdir()

            def _git(*args: str) -> str:
                res = subprocess.run(
                    ["git", *args],
                    cwd=git_dir,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return res.stdout.strip()

            _git("init", "-b", "main")
            _git("config", "user.email", "test@example.com")
            _git("config", "user.name", "Test")

            commits = []
            for idx in range(3):
                (git_dir / "f.txt").write_text(f"v{idx}\n", encoding="utf-8")
                _git("add", "f.txt")
                _git("commit", "-m", f"commit {idx}")
                commits.append(_git("rev-parse", "HEAD"))
            c0, c1, c2 = commits

            d0 = "sha256:" + "0" * 64
            d1 = "sha256:" + "1" * 64
            d1_retrain = "sha256:" + "a" * 64
            d2 = "sha256:" + "2" * 64
            d2_amd64 = "sha256:" + "b" * 64
            d2_arm64 = "sha256:" + "c" * 64

            state_path = tmp_path / "registry.json"
            state_path.write_text(
                json.dumps(
                    {
                        "digests": {d0: c0, d1: c1, d1_retrain: c1, d2_amd64: c2, d2_arm64: c2},
                        "indexes": {
                            d2: [
                                {"digest": d2_arm64, "platform": {"os": "linux", "architecture": "arm64"}},
                                {"digest": d2_amd64, "platform": {"os": "linux", "architecture": "amd64"}},
                            ]
                        },
                        "tags": {},
                    }
                ),
                encoding="utf-8",
            )

            site_dir = tmp_path / "site"
            site_dir.mkdir()
            (site_dir / "sitecustomize.py").write_text(
                textwrap.dedent(
                    """\
                    import email.message
                    import io
                    import json
                    import os
                    import urllib.request
                    import urllib.response

                    STATE_PATH = os.environ["MOCK_REGISTRY_STATE"]

                    def _make_resp(url: str, body: bytes, status: int = 200, headers: dict[str, str] | None = None):
                        msg = email.message.Message()
                        for k, v in (headers or {}).items():
                            msg[k] = v
                        resp = urllib.response.addinfourl(io.BytesIO(body), msg, url, code=status)
                        resp.msg = "OK" if status == 200 else "Redirect" if status == 307 else "Not Found"
                        return resp

                    def _handle_https(req):
                        url = req.full_url
                        with open(STATE_PATH, encoding="utf-8") as fh:
                            state = json.load(fh)
                        if "ghcr.io" in url and "/token?" in url:
                            return _make_resp(url, json.dumps({"token": "mock-bearer"}).encode("utf-8"))
                        if "ghcr.io" in url and "/manifests/" in url:
                            ref = url.rsplit("/manifests/", 1)[1]
                            digest = ref if ref.startswith("sha256:") else state["tags"].get(ref)
                            if digest is None:
                                return _make_resp(url, b"", status=404)
                            if digest in state.get("indexes", {}):
                                return _make_resp(url, json.dumps({"manifests": state["indexes"][digest]}).encode("utf-8"))
                            return _make_resp(url, json.dumps({"config": {"digest": f"cfg:{digest}"}}).encode("utf-8"))
                        if "ghcr.io" in url and "/blobs/cfg:" in url:
                            digest = url.split("/blobs/cfg:", 1)[1]
                            # Simulate GHCR's cross-host 307 redirect to blob storage with SAS query params
                            return _make_resp(
                                url,
                                b"",
                                status=307,
                                headers={"Location": f"https://pkg-containers.githubusercontent.com/ghcr1/blobs/cfg:{digest}?sig=mock"},
                            )
                        if "pkg-containers.githubusercontent.com" in url and "/blobs/cfg:" in url:
                            # Blob storage rejects requests that leak the GHCR Authorization header
                            has_auth = any(k.lower() == "authorization" for k, _ in req.header_items())
                            if has_auth:
                                return _make_resp(url, b"AuthenticationFailed", status=401)
                            digest = url.split("/blobs/cfg:", 1)[1].split("?", 1)[0]
                            rev = state["digests"][digest]
                            cfg = {"config": {"Labels": {"org.opencontainers.image.revision": rev}}}
                            return _make_resp(url, json.dumps(cfg).encode("utf-8"))
                        raise RuntimeError(f"Unexpected URL in mock registry: {url}")

                    _orig_https_open = urllib.request.HTTPSHandler.https_open
                    def _mock_https_open(self, req):
                        url = req.full_url
                        if "ghcr.io" in url or "pkg-containers.githubusercontent.com" in url:
                            return _handle_https(req)
                        return _orig_https_open(self, req)

                    urllib.request.HTTPSHandler.https_open = _mock_https_open
                    """
                ),
                encoding="utf-8",
            )

            bin_dir = tmp_path / "bin"
            bin_dir.mkdir()
            docker_bin = bin_dir / "docker"
            docker_bin.write_text(
                f"#!{sys.executable}\n"
                + textwrap.dedent(
                    """\
                    import json
                    import os
                    import sys

                    args = sys.argv[1:]
                    state_path = os.environ["MOCK_REGISTRY_STATE"]
                    with open(state_path, encoding="utf-8") as fh:
                        state = json.load(fh)

                    if args[:3] == ["buildx", "imagetools", "create"]:
                        tags = []
                        src = None
                        i = 3
                        while i < len(args):
                            if args[i] == "--tag":
                                tags.append(args[i + 1].rsplit(":", 1)[1])
                                i += 2
                            elif args[i].startswith("--"):
                                i += 1
                            else:
                                src = args[i]
                                i += 1
                        digest = src.split("@", 1)[1]
                        for tag in tags:
                            state["tags"][tag] = digest
                        with open(state_path, "w", encoding="utf-8") as fh:
                            json.dump(state, fh)
                        sys.exit(0)

                    if args[:3] == ["buildx", "imagetools", "inspect"]:
                        tag = args[3].rsplit(":", 1)[1]
                        digest = state["tags"].get(tag)
                        if digest is None:
                            sys.exit(1)
                        print(json.dumps(digest))
                        sys.exit(0)

                    sys.exit(1)
                    """
                ),
                encoding="utf-8",
            )
            docker_bin.chmod(docker_bin.stat().st_mode | stat.S_IEXEC)

            def _run_step(script: str, extra_env: dict[str, str]):
                env = os.environ.copy()
                env.update(
                    {
                        "PATH": f"{bin_dir}:{env.get('PATH', '')}",
                        "PYTHONPATH": f"{site_dir}:{env.get('PYTHONPATH', '')}",
                        "MOCK_REGISTRY_STATE": str(state_path),
                        "REPO": "owner/repo",
                        "ACTOR": "tester",
                        "GITHUB_TOKEN": "tok",
                        "IMAGE_REF": "ghcr.io/owner/repo",
                    }
                )
                env.update(extra_env)
                return subprocess.run(
                    ["bash", "-c", script],
                    cwd=git_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                )

            def _tags() -> dict[str, str]:
                return json.loads(state_path.read_text(encoding="utf-8"))["tags"]

            # 1. Initial promotion of c1 (d1)
            res = _run_step(guard_script, {"TARGET_SHA": c1})
            self.assertEqual(res.returncode, 0, res.stderr)
            res = _run_step(promote_script, {"DIGEST": d1, "APP_VERSION": f"sha-{c1[:12]}"})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(_tags()["prod"], d1)

            # 2. Same commit force_retrain (c1 -> d1_retrain) is allowed
            res = _run_step(guard_script, {"TARGET_SHA": c1})
            self.assertEqual(res.returncode, 0, res.stderr)
            res = _run_step(promote_script, {"DIGEST": d1_retrain, "APP_VERSION": f"sha-{c1[:12]}"})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(_tags()["prod"], d1_retrain)

            # 3. Older commit c0 is rejected over c1
            res = _run_step(guard_script, {"TARGET_SHA": c0})
            self.assertNotEqual(res.returncode, 0)

            # 4. Newer multi-arch OCI index c2 (d2) promotes and guard unwraps multi-arch index
            res = _run_step(guard_script, {"TARGET_SHA": c2})
            self.assertEqual(res.returncode, 0, res.stderr)
            res = _run_step(promote_script, {"DIGEST": d2, "APP_VERSION": f"sha-{c2[:12]}"})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(_tags()["prod"], d2)

            # Guard unwraps multi-arch :prod index and rejects older commit c1
            res = _run_step(guard_script, {"TARGET_SHA": c1})
            self.assertNotEqual(res.returncode, 0)

            # 5. Explicit rollback to d1 updates :prod cleanly
            res = _run_step(rollback_script, {"DIGEST": d1})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(_tags()["prod"], d1)


if __name__ == "__main__":
    unittest.main()
