"""Contract tests for the standalone NumPy workflow."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from source import experiment_paths, numpy_paths, numpy_workflow
from source.forecasting import score_forecast
from source.notebook_utils import origin_rows
from source.numpy_workflow import (
    Cohort, discover_configs, file_sha256, load_checkpoint, load_manifest, sample_test, select_configs,
)


class NumpyWorkflowTests(unittest.TestCase):
    def test_cli_rejects_oversize_test_batch_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            argv = ["numpy_main.py", "--test-count", "3819", "--output-dir", str(output)]
            with patch.object(sys, "argv", argv), \
                 patch.object(numpy_workflow, "train_numpy") as train, \
                 self.assertRaises(SystemExit) as error:
                numpy_workflow.main()
            self.assertEqual(error.exception.code, 2)
            train.assert_not_called()
            self.assertFalse(output.exists())

    def test_cli_dry_run_unknown_model_and_stage_argument_validation(self):
        with patch.object(sys, "argv", ["numpy_main.py", "--dry-run", "--models", "bogus"]), \
             self.assertRaises(SystemExit) as error:
            numpy_workflow.main()
        self.assertEqual(error.exception.code, 2)

        for stage in ("test", "report"):
            with self.subTest(stage=stage), \
                 patch.object(sys, "argv", ["numpy_main.py", "--stage", stage, "--models", "numpy_ridge"]), \
                 self.assertRaises(SystemExit) as error:
                numpy_workflow.main()
            self.assertEqual(error.exception.code, 2)

        for stage in ("train", "report"):
            with self.subTest(test_count_stage=stage), \
                 patch.object(sys, "argv", ["numpy_main.py", "--stage", stage, "--test-count", "10"]), \
                 self.assertRaises(SystemExit) as error:
                numpy_workflow.main()
            self.assertEqual(error.exception.code, 2)

        with patch.object(sys, "argv", ["numpy_main.py", "--stage", "report", "--resume"]), \
             self.assertRaises(SystemExit) as error:
            numpy_workflow.main()
        self.assertEqual(error.exception.code, 2)

        with patch.object(sys, "argv", ["numpy_main.py", "--stage", "train", "--scopes", "east", "east"]), \
             patch.object(numpy_workflow, "train_numpy") as train:
            numpy_workflow.main()
        self.assertEqual(train.call_args.kwargs["scopes"], ("east",))

    def test_train_numpy_resumes_interrupted_and_completed_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder) / "run"
            rng = np.random.default_rng(42)
            base_train = rng.normal(size=(24, 282)).astype(np.float32)
            base_valid = rng.normal(size=(8, 282)).astype(np.float32)
            train = Cohort(
                base_train,
                np.arange("2024-01-01T00", "2024-01-02T00", dtype="datetime64[h]"),
                rng.normal(size=(24, 6)),
                base_train[:, numpy_workflow.CURRENT_COLUMN],
                np.ones(24, dtype=bool),
            )
            valid = Cohort(
                base_valid,
                np.arange("2024-02-01T00", "2024-02-01T08", dtype="datetime64[h]"),
                rng.normal(size=(8, 6)),
                base_valid[:, numpy_workflow.CURRENT_COLUMN],
                np.ones(8, dtype=bool),
            )
            real_train = numpy_workflow.train_candidate
            calls = []

            def fail_on_second(config, tr, va, threads):
                calls.append(config["complexity"])
                if len(calls) == 2:
                    raise InterruptedError("Interrupted mid-training")
                return real_train(config, tr, va, threads)

            with patch.object(numpy_workflow, "load_cohort", side_effect=lambda _, split: train if split == "train" else valid), \
                 patch.object(numpy_workflow, "file_sha256", return_value="matrix"), \
                 patch.object(numpy_workflow, "implementation_hashes", return_value={"code": "v1"}):
                with patch.object(numpy_workflow, "train_candidate", side_effect=fail_on_second), \
                     self.assertRaises(InterruptedError):
                    numpy_workflow.train_numpy("matrix.npz", run_dir, seed=42, threads=1,
                                               models=["numpy_ridge"], scopes=("east",))
                self.assertFalse((run_dir / "manifest.json").exists())
                # Leave a partial directory without validation_report.json for the second candidate.
                (run_dir / "numpy_ridge_east_regularized").mkdir(exist_ok=True)
                (run_dir / "numpy_ridge_east_regularized" / "partial.tmp").write_text("x", encoding="utf-8")

                with self.assertRaises(FileExistsError):
                    numpy_workflow.train_numpy("matrix.npz", run_dir, seed=42, threads=1,
                                               models=["numpy_ridge"], scopes=("east",))

                # Resuming must reject changed matrix hash, code hash, or threads before manifest exists.
                with patch.object(numpy_workflow, "file_sha256", return_value="other-matrix"), \
                     self.assertRaisesRegex(ValueError, "does not match"):
                    numpy_workflow.train_numpy("matrix.npz", run_dir, seed=42, threads=1,
                                               models=["numpy_ridge"], scopes=("east",), resume=True)
                with patch.object(numpy_workflow, "implementation_hashes", return_value={"code": "v2"}), \
                     self.assertRaisesRegex(ValueError, "does not match"):
                    numpy_workflow.train_numpy("matrix.npz", run_dir, seed=42, threads=1,
                                               models=["numpy_ridge"], scopes=("east",), resume=True)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    numpy_workflow.train_numpy("matrix.npz", run_dir, seed=42, threads=2,
                                               models=["numpy_ridge"], scopes=("east",), resume=True)

                resumed_calls = []

                def track_resume(config, tr, va, threads):
                    resumed_calls.append(config["complexity"])
                    return real_train(config, tr, va, threads)

                with patch.object(numpy_workflow, "train_candidate", side_effect=track_resume):
                    entries = numpy_workflow.train_numpy(
                        "matrix.npz", run_dir, seed=42, threads=1,
                        models=["numpy_ridge"], scopes=("east",), resume=True,
                    )
                self.assertEqual(resumed_calls, ["regularized"])
                self.assertTrue((run_dir / "manifest.json").is_file())
                self.assertEqual(set(entries), {"numpy_ridge_east_standard", "numpy_ridge_east_regularized"})

                with patch.object(numpy_workflow, "train_candidate", side_effect=AssertionError("Should reuse")):
                    reused = numpy_workflow.train_numpy(
                        "matrix.npz", run_dir, seed=42, threads=1,
                        models=["numpy_ridge"], scopes=("east",), resume=True,
                    )
                self.assertEqual(reused.keys(), entries.keys())

                # Reusing a completed manifest must also verify test batch resume and report integrity.
                base_test = rng.normal(size=(6, 282)).astype(np.float32)
                test = Cohort(
                    base_test,
                    np.arange("2024-03-01T00", "2024-03-01T06", dtype="datetime64[h]"),
                    rng.normal(size=(6, 6)),
                    base_test[:, numpy_workflow.CURRENT_COLUMN],
                    np.ones(6, dtype=bool),
                )
                with patch.object(numpy_workflow, "load_cohort", return_value=test):
                    _, first_preds, first_metrics = numpy_workflow.test_numpy("matrix.npz", run_dir, seed=42)
                    with self.assertRaises(FileExistsError):
                        numpy_workflow.test_numpy("matrix.npz", run_dir, seed=42)
                    with patch.object(numpy_workflow, "_predict", side_effect=AssertionError("Should reuse batch")):
                        _, resumed_preds, resumed_metrics = numpy_workflow.test_numpy(
                            "matrix.npz", run_dir, seed=42, resume=True,
                        )
                    self.assertEqual(resumed_metrics.keys(), first_metrics.keys())
                    for name in first_preds:
                        np.testing.assert_array_equal(resumed_preds[name], first_preds[name])

                (run_dir / "numpy_ridge_east_standard" / "validation_report.json").unlink()
                with self.assertRaisesRegex(FileNotFoundError, "Missing validation report"):
                    numpy_workflow.train_numpy(
                        "matrix.npz", run_dir, seed=42, threads=1,
                        models=["numpy_ridge"], scopes=("east",), resume=True,
                    )

    def test_default_suite_is_ridge_and_boosting(self):
        configs = discover_configs(42)
        self.assertEqual(len(configs), 6)
        self.assertEqual({config["algorithm"] for config in configs.values()},
                         {"numpy_boosting", "numpy_ridge"})

    def test_fixed_catboost_candidate_and_budget(self):
        configs = select_configs(42, scopes=("five",), candidate="numpy_catboost_five_depth6", budget=500)
        self.assertEqual(list(configs), ["numpy_catboost_five_depth6"])
        self.assertEqual(configs["numpy_catboost_five_depth6"]["budgets"], [500])
        self.assertEqual(configs["numpy_catboost_five_depth6"]["training_cap"], 500)
        with self.assertRaisesRegex(ValueError, "declared budget"):
            select_configs(42, scopes=("five",), candidate="numpy_catboost_five_depth6", budget=499)
        with self.assertRaisesRegex(ValueError, "requires an explicit candidate"):
            select_configs(42, budget=500)

    def test_workflow_paths_are_separate_from_original_runs(self):
        self.assertTrue(all(run_dir != experiment_paths.CHECKPOINTS
                            for run_dir in numpy_paths.NUMPY_CATBOOST_RUNS.values()))
        self.assertEqual(numpy_paths.NUMPY_MATRIX, experiment_paths.MATRIX)

    def test_cohort_design_and_sample(self):
        base = np.zeros((5, 282), dtype=np.float32)
        base[:, 138] = np.arange(5)
        cohort = Cohort(base, np.arange(5), np.zeros((5, 6)), np.arange(5), np.ones(5, dtype=bool))
        self.assertEqual(cohort.design("east").shape, (5, 186))
        self.assertEqual(cohort.design("five").shape, (5, 282))
        sampled = sample_test(cohort, 42, 3)
        self.assertEqual(len(sampled.origins), 3)
        self.assertTrue(np.all(np.diff(sampled.origins) > 0))

    def test_origin_rows_validates_whole_hours_and_order(self):
        available = np.array(["2024-06-11T18", "2024-06-11T19", "2024-06-11T20"], dtype="datetime64[h]")
        np.testing.assert_array_equal(
            origin_rows(available, ["2024-06-11T20", "2024-06-11T18"]), [0, 2]
        )
        np.testing.assert_array_equal(
            origin_rows(available, ["2024-06-11T20", "2024-06-11T18"], preserve_order=True), [2, 0]
        )
        with self.assertRaisesRegex(ValueError, "whole-hour"):
            origin_rows(available, ["2024-06-11T18:30"])
        with self.assertRaisesRegex(ValueError, "whole-hour"):
            origin_rows(available, ["2024-06-11T18:00:00.500"])
        with self.assertRaisesRegex(ValueError, "unique"):
            origin_rows(available, ["2024-06-11T18", "2024-06-11T18"])
        with self.assertRaisesRegex(ValueError, "outside"):
            origin_rows(available, ["2024-06-11T21"])

    def test_write_csv_cleans_pending_file_on_error(self):
        def failing_rows():
            yield {"a": 1}
            raise RuntimeError("boom")

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "out.csv"
            with self.assertRaisesRegex(RuntimeError, "boom"):
                numpy_workflow._write_csv(target, ["a"], failing_rows())
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_save_json_cleans_pending_file_on_error(self):
        from source import workflow

        for saver in (numpy_workflow.save_json, workflow.save_json):
            with self.subTest(saver=saver.__module__), tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / "out.json"
                with patch.object(Path, "replace", side_effect=OSError("disk full")), \
                     self.assertRaisesRegex(OSError, "disk full"):
                    saver(target, {"a": 1})
                self.assertEqual(list(Path(folder).iterdir()), [])

    def test_implementation_hashes_exclude_cli_paths_and_unused_models(self):
        from source import comparison, workflow

        ridge_configs = select_configs(42, scopes=("east",), models=["numpy_ridge"])
        numpy_hashes = numpy_workflow.implementation_hashes(ridge_configs)
        self.assertIn("source/numpy_models/numpy_ridge.py", numpy_hashes)
        self.assertIn("source/numpy_models/base.py", numpy_hashes)
        self.assertIn("source/forecasting.py", numpy_hashes)
        self.assertNotIn("source/numpy_models/numpy_catboost.py", numpy_hashes)
        self.assertNotIn("source/numpy_workflow.py", numpy_hashes)
        self.assertNotIn("source/numpy_paths.py", numpy_hashes)
        self.assertNotIn("source/notebook_utils.py", numpy_hashes)

        comp_configs = comparison.comparison_configs(42)
        comp_hashes = comparison.implementation_hashes(comp_configs)
        self.assertIn("source/models/base.py", comp_hashes)
        self.assertIn("source/models/_fixed.py", comp_hashes)
        self.assertNotIn("source/comparison.py", comp_hashes)
        self.assertNotIn("source/workflow.py", comp_hashes)
        self.assertNotIn("source/data.py", comp_hashes)
        self.assertNotIn("source/notebook_utils.py", comp_hashes)

        blend_only = {k: v for k, v in comp_configs.items() if v["algorithm"] == "blend"}
        blend_hashes = comparison.implementation_hashes(blend_only)
        for expected in (
            "source/models/blended_forecast.py",
            "source/models/analog_models.py",
            "source/models/catboost_variants.py",
            "source/models/catboost_forecast.py",
        ):
            self.assertIn(expected, blend_hashes)
        self.assertNotIn("source/models/histogram_boosting.py", blend_hashes)

        wf_config = next(iter(workflow.discover_configs(42).values()))
        wf_hashes = workflow.source_identity(wf_config)
        self.assertNotIn("source/workflow.py", wf_hashes)
        self.assertNotIn("source/notebook_utils.py", wf_hashes)

    def test_manifest_loader_rejects_changed_matrix_seed_or_code(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            self.assertIsNone(load_manifest("matrix.npz", run_dir))
            (run_dir / "manifest.json").write_text(json.dumps({
                "schema_version": numpy_workflow.CHECKPOINT_SCHEMA,
                "seed": 42,
                "scopes": ["east", "five"],
                "models": ["numpy_ridge"],
                "candidate": None,
                "fixed_budget": None,
                "matrix_sha256": "matrix",
                "implementation_sha256": {},
                "candidates": {},
            }), encoding="utf-8")
            with patch.object(numpy_workflow, "file_sha256", return_value="other"):
                with self.assertRaisesRegex(ValueError, "matrix archive"):
                    load_manifest("matrix.npz", run_dir)
            with patch.object(numpy_workflow, "file_sha256", return_value="matrix"), \
                 patch.object(numpy_workflow, "select_configs", return_value={}), \
                 patch.object(numpy_workflow, "implementation_hashes", return_value={}):
                loaded = load_manifest("matrix.npz", run_dir)
                self.assertEqual(loaded["seed"], 42)
                with self.assertRaisesRegex(ValueError, "different seed"):
                    load_manifest("matrix.npz", run_dir, seed=43)
                with patch.object(numpy_workflow, "implementation_hashes", return_value={"x": "1"}):
                    with self.assertRaisesRegex(ValueError, "code changed"):
                        load_manifest("matrix.npz", run_dir)

    def test_manifest_reuse_accepts_matching_suite(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            configs = discover_configs(42)
            manifest = {
                "schema_version": numpy_workflow.CHECKPOINT_SCHEMA,
                "seed": 42,
                "scopes": ["east", "five"],
                "models": ["numpy_boosting", "numpy_ridge"],
                "candidate": None,
                "fixed_budget": None,
                "matrix_sha256": "matrix",
                "implementation_sha256": "code",
                "candidates": {name: {"sha256": "sha", "config": config, "budget": 1}
                               for name, config in configs.items()},
            }
            (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(numpy_workflow, "file_sha256", return_value="matrix"), \
                 patch.object(numpy_workflow, "implementation_hashes", return_value="code"):
                loaded = load_manifest("matrix.npz", run_dir, configs=configs, seed=42)
                self.assertEqual(loaded, manifest)
                altered = {name: dict(config) for name, config in configs.items()}
                first = next(iter(altered))
                altered[first]["budgets"] = [999]
                with self.assertRaisesRegex(ValueError, "code changed"):
                    load_manifest("matrix.npz", run_dir, configs=altered, seed=42)

    def test_checkpoint_hash_and_identity_are_verified(self):
        import joblib

        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            payload = {"model": object(), "config": {"algorithm": "numpy_ridge"}, "budget": 1}
            path = run_dir / "checkpoint.joblib"
            joblib.dump(payload, path)
            entry = {"checkpoint": "checkpoint.joblib", "sha256": file_sha256(path),
                     "config": payload["config"], "budget": 1}
            self.assertIs(load_checkpoint(run_dir, "candidate", entry)["budget"], 1)
            changed = dict(entry, sha256="other")
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                load_checkpoint(run_dir, "candidate", changed)
            changed = dict(entry, config={"algorithm": "numpy_boosting"})
            with self.assertRaisesRegex(ValueError, "identity differs"):
                load_checkpoint(run_dir, "candidate", changed)

    def test_test_batches_keep_full_and_sampled_results_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            origins = np.arange(10)
            sample = Cohort(
                np.zeros((10, 282), dtype=np.float32), origins,
                np.zeros((10, 6)), np.zeros(10), np.ones(10, dtype=bool),
            )
            predictions = {"candidate": np.zeros((10, 6))}
            metrics = {"candidate": {"mse": 1.0}}
            payloads = {"candidate": {"config": {"algorithm": "numpy_ridge"}, "budget": 1}}
            manifest = {"matrix_sha256": "matrix", "implementation_sha256": {"model": "original"}}
            with patch.object(numpy_workflow, "load_cohort", return_value=sample), \
                 patch.object(numpy_workflow, "_predict",
                              return_value=(sample, predictions, metrics, payloads, manifest)), \
                 patch.object(numpy_workflow, "file_sha256", return_value="matrix"), \
                 patch.object(numpy_workflow, "implementation_hashes",
                              return_value=manifest["implementation_sha256"]) as hashes:
                hashes.return_value = {"model": "changed"}
                with self.assertRaisesRegex(ValueError, "changed during testing"):
                    numpy_workflow.test_numpy("matrix.npz", run_dir, seed=42, count=None)
                self.assertEqual(list((run_dir / "test").iterdir()), [])
                hashes.return_value = manifest["implementation_sha256"]
                numpy_workflow.test_numpy("matrix.npz", run_dir, seed=42, count=None)
                numpy_workflow.test_numpy("matrix.npz", run_dir, seed=7, count=4)
            full = json.loads((run_dir / "test" / "seed42_count10" / "batch.json").read_text())
            sampled = json.loads((run_dir / "test" / "seed7_count4" / "batch.json").read_text())
            self.assertTrue(full["full_test"])
            self.assertFalse(sampled["full_test"])
            self.assertEqual(full["count"], 10)
            self.assertEqual(sampled["count"], 4)
            self.assertEqual(full["matrix_sha256"], manifest["matrix_sha256"])
            self.assertEqual(full["implementation_sha256"], manifest["implementation_sha256"])

    def test_report_keeps_test_batch_metadata(self):
        import joblib

        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            config = {"algorithm": "numpy_ridge", "budget": 1}
            candidate = run_dir / "candidate"
            candidate.mkdir()
            payload = {"model": None, "config": config, "budget": 1}
            checkpoint = candidate / "checkpoint.joblib"
            joblib.dump(payload, checkpoint)
            origins = np.array(["2024-01-01T00", "2024-01-01T01"], dtype="datetime64[h]")
            actual = np.zeros((2, 6), dtype=np.float64)
            predicted = np.ones((2, 6), dtype=np.float64)
            current = np.zeros(2, dtype=np.float64)
            np.savez(candidate / "validation_predictions.npz",
                     origins=origins, actual=actual, predicted=predicted, current=current)
            metrics = score_forecast(actual, predicted, current)
            (candidate / "validation_report.json").write_text(json.dumps({
                "config": config, "selected_budget": 1, "validation": metrics,
            }), encoding="utf-8")
            batch = run_dir / "test" / "seed42_count2"
            batch.mkdir(parents=True)
            np.savez(batch / "candidate.npz",
                     origins=origins, actual=actual, predicted=predicted, current=current)
            (batch / "candidate.json").write_text(json.dumps({
                "config": config, "selected_budget": 1, "test": metrics,
                "test_seed": 42, "test_count": 2,
            }), encoding="utf-8")
            (batch / "batch.json").write_text(json.dumps({
                "matrix_sha256": "matrix", "implementation_sha256": "code",
                "seed": 42, "count": 2, "full_test": True,
            }), encoding="utf-8")
            (run_dir / "manifest.json").write_text(json.dumps({
                "schema_version": numpy_workflow.CHECKPOINT_SCHEMA,
                "matrix_sha256": "matrix", "implementation_sha256": "code",
                "seed": 42, "scopes": ["east"], "models": ["numpy_ridge"],
                "candidate": None, "fixed_budget": None,
                "candidates": {"candidate": {
                    "checkpoint": "candidate/checkpoint.joblib",
                    "sha256": file_sha256(checkpoint), "config": config, "budget": 1,
                }},
            }), encoding="utf-8")
            result = numpy_workflow.report_numpy(run_dir, sample_count=1)
            self.assertEqual(result["test_batches"], 1)
            header = (run_dir / "exports" / "comparison.csv").read_text().splitlines()[0]
            self.assertIn("test_seed", header)
            self.assertIn("test_count", header)
            summary = json.loads((run_dir / "exports" / "summary.json").read_text())
            self.assertEqual(summary["training_seed"], 42)
            self.assertEqual(summary["test_batches"][0]["count"], 2)
            samples = json.loads((run_dir / "exports" / "samples.json").read_text())
            self.assertEqual(samples["test_seed"], 42)
            self.assertEqual(samples["test_count"], 2)
            predictions_lines = (run_dir / "exports" / "predictions.csv").read_text().splitlines()
            self.assertEqual(len(predictions_lines), 1 + 2 * 6 * 2)

            bad_manifest = json.loads((run_dir / "manifest.json").read_text())
            bad_manifest["schema_version"] = numpy_workflow.CHECKPOINT_SCHEMA + 1
            (run_dir / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema changed"):
                numpy_workflow.report_numpy(run_dir, sample_count=1)

    def test_test_batch_is_published_only_after_all_files_are_written(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            batch = run_dir / "test" / "seed42_count2"
            target = np.zeros((2, 6))
            cohort = Cohort(np.zeros((2, 282)), np.arange(2), target, np.zeros(2), np.ones(2, dtype=bool))
            manifest = {"matrix_sha256": "matrix", "implementation_sha256": {"model": "original"}}
            result = (cohort, {"ridge": target}, {"ridge": {"mse": 0}},
                      {"ridge": {"config": {}, "budget": 1}}, manifest)
            save_npz = np.savez_compressed

            def interrupt_write(path, **arrays):
                path.write_bytes(b"partial")
                raise InterruptedError("Interrupted while writing predictions")

            with patch.object(numpy_workflow, "load_cohort", return_value=cohort), \
                 patch.object(numpy_workflow, "_predict", return_value=result) as predict, \
                 patch.object(numpy_workflow, "file_sha256", return_value="matrix"), \
                 patch.object(numpy_workflow, "implementation_hashes",
                              return_value=manifest["implementation_sha256"]):
                with patch.object(np, "savez_compressed", side_effect=interrupt_write), \
                     self.assertRaises(InterruptedError):
                    numpy_workflow.test_numpy("matrix.npz", run_dir)
                self.assertEqual(list(batch.parent.iterdir()), [])

                both_writing = Barrier(2, timeout=10)

                def write_concurrently(path, **arrays):
                    both_writing.wait()
                    save_npz(path, **arrays)

                with patch.object(np, "savez_compressed", side_effect=write_concurrently), \
                     ThreadPoolExecutor(max_workers=2) as executor:
                    attempts = [executor.submit(numpy_workflow.test_numpy, "matrix.npz", run_dir)
                                for _ in range(2)]
                    outcomes = [attempt.exception() for attempt in attempts]
                self.assertEqual(sum(outcome is None for outcome in outcomes), 1)
                self.assertEqual(sum(isinstance(outcome, FileExistsError) for outcome in outcomes), 1)
                self.assertEqual(list(batch.parent.iterdir()), [batch])
                saved = {path.name: path.read_bytes() for path in batch.iterdir()}
                self.assertEqual(set(saved), {"ridge.npz", "ridge.json", "batch.json"})

                predict.reset_mock()
                with self.assertRaises(FileExistsError):
                    numpy_workflow.test_numpy("matrix.npz", run_dir)
                predict.assert_not_called()
                self.assertEqual({path.name: path.read_bytes() for path in batch.iterdir()}, saved)
