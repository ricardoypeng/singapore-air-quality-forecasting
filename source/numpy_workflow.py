"""Standalone matrix-based workflow for the hand-written NumPy models.

This runner is deliberately independent from the original ``source.workflow``
and ``source.comparison`` modules. It reuses only the shared prepared matrix,
feature schema and forecasting metric code.
"""
import argparse
import csv
import hashlib
import inspect
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from source.experiment_schema import BASE_COLUMNS
from source.features import input_schema
from source.forecasting import score_forecast
from source.notebook_utils import origin_rows
from source.numpy_models import discover_models
from source.numpy_paths import NUMPY_CLI, NUMPY_MATRIX


CHECKPOINT_SCHEMA = 1
EXPECTED = {"train": 59_601, "validation": 3_331, "test": 3_818}
SCOPES = ("east", "five")
SEED = 42
EAST_COLUMNS = input_schema("east")["total_columns"]
CURRENT_COLUMN = BASE_COLUMNS.index("east_lag0")


@dataclass
class Cohort:
    base: np.ndarray
    origins: np.ndarray
    actual: np.ndarray
    current: np.ndarray
    original_rows: np.ndarray

    def take(self, rows):
        return Cohort(
            self.base[rows],
            self.origins[rows],
            self.actual[rows],
            self.current[rows],
            self.original_rows[rows],
        )

    def design(self, scope):
        if scope == "east":
            return self.base[:, :EAST_COLUMNS]
        if scope == "five":
            return self.base
        raise ValueError(f"Unknown input scope: {scope}")


def load_cohort(path, split):
    expected = EXPECTED[split]
    with np.load(path, allow_pickle=False) as data:
        if "base_names" not in data or not np.array_equal(data["base_names"], BASE_COLUMNS):
            raise ValueError("Matrix column names are missing or out of order: base_names")
        cohort = Cohort(
            data[f"x_{split}"],
            data[f"origins_{split}"],
            data[f"y_{split}"],
            data[f"current_{split}"],
            data["original_train"] if split == "train" else np.ones(expected, dtype=bool),
        )
    if (cohort.base.shape != (expected, len(BASE_COLUMNS))
            or cohort.origins.shape != (expected,)
            or cohort.actual.shape != (expected, 6)
            or cohort.current.shape != (expected,)):
        raise ValueError(f"Unexpected matrix shape in {split}")
    if (cohort.original_rows.shape != (expected,) or cohort.original_rows.dtype != np.bool_
            or (split == "train" and cohort.original_rows.sum() != 25_668)):
        raise ValueError("Invalid mask for original training origins")
    if (np.isnat(cohort.origins).any() or np.any(np.diff(cohort.origins).astype(int) <= 0)
            or not np.isfinite(cohort.actual).all() or not np.isfinite(cohort.current).all()):
        raise ValueError(f"Invalid label or origin in {split}")
    np.testing.assert_array_equal(cohort.current, cohort.base[:, CURRENT_COLUMN])
    return cohort


def sample_test(cohort, seed, count):
    if type(count) is not int or not 1 <= count <= len(cohort.origins):
        raise ValueError("Sample count must be between 1 and the test cohort size")
    indices = np.random.default_rng(seed).choice(len(cohort.origins), count, replace=False)
    return cohort.take(np.sort(indices))


def file_sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.pending")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def discover_configs(seed=SEED, scopes=SCOPES, models=None, include_explicit=False):
    """Return candidates for the hand-written workflow, independent of the old registry."""
    available = discover_models()
    if models is not None:
        unknown = set(models) - set(available)
        if unknown:
            raise ValueError(f"Unknown NumPy models: {sorted(unknown)}")
        selected = sorted(set(models))
    else:
        selected = [name for name, cls in available.items()
                    if include_explicit or not cls.explicit_only]
    configs = {}
    for name in selected:
        cls = available[name]
        for variant, recipe in cls.variants().items():
            for scope in scopes:
                if scope not in SCOPES:
                    raise ValueError(f"Unknown input scope: {scope}")
                key = f"{name}_{scope}_{variant}"
                configs[key] = {
                    "algorithm": name,
                    "budgets": list(recipe["budgets"]),
                    "training_cap": recipe["training_cap"],
                    "model_parameters": dict(recipe["parameters"]),
                    "seed": seed,
                    "scope": scope,
                    "complexity": variant,
                    "input_columns": input_schema(scope)["total_columns"],
                    "shuffle": True,
                }
    return configs


def select_configs(seed=SEED, scopes=SCOPES, models=None, candidate=None, budget=None):
    """Select the default suite, an explicit model list, or one fixed candidate."""
    if candidate is None:
        if budget is not None:
            raise ValueError("A fixed budget requires an explicit candidate")
        return discover_configs(seed, scopes, models=models)
    if budget is not None and type(budget) is not int:
        raise ValueError("A fixed budget must be an integer")
    available = discover_configs(seed, scopes, include_explicit=True)
    if candidate not in available:
        raise ValueError(f"Unknown candidate: {candidate}")
    config = available[candidate]
    if models is not None and config["algorithm"] not in set(models):
        raise ValueError("Candidate is not in the explicit model list")
    if budget is not None:
        if budget not in config["budgets"]:
            raise ValueError("Choose a declared budget for the candidate")
        config = dict(config)
        config.update(budgets=[budget], training_cap=budget)
    return {candidate: config}


def new_model(config, threads):
    cls = discover_models()[config["algorithm"]]
    return cls(seed=config["seed"], threads=threads, **config["model_parameters"])


def forecast(model, x, budget=None):
    predicted = np.asarray(model.predict(x, budget=budget))
    if predicted.ndim != 2 or len(predicted) != len(x) or not np.isfinite(predicted).all():
        raise ValueError("Expected a finite (samples, horizons) prediction matrix")
    return predicted


def implementation_hashes(configs=None):
    """Hash only the model, feature, schema, and scoring code that affects predictions."""
    source = Path(__file__).resolve().parent
    available = discover_models()
    if configs is None:
        algorithms = sorted(available)
    else:
        algorithms = sorted({config["algorithm"] for config in configs.values()})
    model_paths = sorted({
        Path(inspect.getfile(available[name])).resolve()
        for name in algorithms
    })
    paths = [
        source / "features.py",
        source / "forecasting.py",
        source / "experiment_schema.py",
        source / "numpy_models" / "base.py",
        *model_paths,
    ]
    return {
        path.relative_to(source.parent).as_posix() if path.is_relative_to(source.parent) else path.name:
        file_sha256(path)
        for path in paths
    }


def train_candidate(config, train, valid, threads):
    x, y = train.design(config["scope"]), train.actual
    xv = valid.design(config["scope"])
    model = new_model(config, threads)
    with threadpool_limits(limits=threads):
        if config["shuffle"]:
            order = np.random.default_rng(config["seed"]).permutation(len(y))
            x, y = x[order], y[order]
        search_capacity = config["training_cap"]
        model.fit(x, y, search_capacity)
        metrics = {
            budget: score_forecast(valid.actual, forecast(model, xv, budget), valid.current)
            for budget in config["budgets"]
        }
        budget = min(metrics, key=lambda value: (metrics[value]["mse"], value))
        capacity = model.training_capacity(budget, search_capacity)
        if capacity != search_capacity:
            model = new_model(config, threads).fit(x, y, capacity)
        snapshot = model.snapshot(budget)
        predicted = forecast(snapshot, xv)
        validation = score_forecast(valid.actual, predicted, valid.current)
    return {
        "model": snapshot,
        "budget": budget,
        "capacity": capacity,
        "training_origins": len(y),
        "budget_scores": {key: value["mse"] for key, value in metrics.items()},
        "validation": validation,
        "validation_predictions": predicted,
    }


def load_checkpoint(run_dir, name, entry):
    """Verify one checkpoint file and its identity before inference."""
    if not isinstance(entry, dict) or not entry.get("sha256") or "config" not in entry:
        raise ValueError(f"Manifest lacks checkpoint identity for {name}; retrain")
    path = Path(run_dir) / entry["checkpoint"]
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"Checkpoint changed: {name}")
    payload = joblib.load(path)
    if payload.get("config") != entry["config"] or payload.get("budget") != entry["budget"]:
        raise ValueError(f"Checkpoint identity differs from the manifest: {name}")
    return payload


def load_manifest(matrix, run_dir, *, configs=None, seed=None):
    """Return a validated NumPy-workflow manifest, or None when it is absent."""
    path = Path(run_dir) / "manifest.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("NumPy workflow schema changed. Retrain in a fresh RUN_DIR")
    if seed is None and configs:
        seed = next(iter(configs.values())).get("seed")
    if seed is not None and manifest.get("seed") != seed:
        raise ValueError("Checkpoints were trained with a different seed")
    if manifest.get("matrix_sha256") != file_sha256(matrix):
        raise ValueError("Checkpoints require the matrix archive used during training")
    if configs is None:
        configs = select_configs(
            manifest["seed"], scopes=tuple(manifest.get("scopes", SCOPES)),
            models=manifest.get("models"), candidate=manifest.get("candidate"),
            budget=manifest.get("fixed_budget"),
        )
    entries = manifest.get("candidates", {})
    for name, entry in entries.items():
        if not isinstance(entry, dict) or not entry.get("sha256") or "config" not in entry:
            raise ValueError(f"Manifest lacks checkpoint identity for {name}; retrain")
    if (manifest.get("implementation_sha256") != implementation_hashes(configs)
            or entries.keys() != configs.keys()
            or any(entries[name]["config"] != config for name, config in configs.items())):
        raise ValueError("Model or workflow code changed. Retrain in a fresh RUN_DIR")
    return manifest


def _resume_candidate(folder, name, config, train_origins, valid, *,
                      matrix_sha256, implementation_sha256, threads):
    """Validate and reuse a completed candidate directory, or return None if incomplete."""
    report_path = folder / "validation_report.json"
    if not report_path.is_file():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("name") != name or report.get("config") != config
            or report.get("training_origins") != train_origins
            or report.get("matrix_sha256") != matrix_sha256
            or report.get("implementation_sha256") != implementation_sha256
            or report.get("threads") != threads):
        raise ValueError(f"{name}: saved validation report does not match the requested run")
    budget = report.get("selected_budget")
    if budget not in config["budgets"]:
        raise ValueError(f"{name}: saved budget is outside the candidate declaration")
    checkpoint = folder / "checkpoint.joblib"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {name}")
    payload = joblib.load(checkpoint)
    if payload.get("config") != config or payload.get("budget") != budget:
        raise ValueError(f"Checkpoint identity differs from the validation report: {name}")
    predictions_path = folder / "validation_predictions.npz"
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Missing validation predictions for {name}")
    saved = _load_npz(predictions_path)
    for key, expected in (("origins", valid.origins), ("actual", valid.actual), ("current", valid.current)):
        if not np.array_equal(saved[key], expected):
            raise ValueError(f"{name}: saved validation {key} do not match the current matrix")
    metrics = score_forecast(saved["actual"], saved["predicted"], saved["current"])
    if not np.isclose(metrics["mse"], report["validation"]["mse"], rtol=1e-12, atol=1e-12):
        raise ValueError(f"{name}: validation report does not match saved predictions")
    return {
        "checkpoint": f"{name}/checkpoint.joblib",
        "sha256": file_sha256(checkpoint),
        "config": config,
        "budget": budget,
        "training_origins": train_origins,
        "validation_mse": report["validation"]["mse"],
    }


def train_numpy(matrix, run_dir, seed=SEED, threads=4, *, models=None,
                scopes=SCOPES, candidate=None, budget=None, resume=False):
    """Train and validate selected candidates, then publish a fresh manifest."""
    if threads < 1:
        raise ValueError("Use at least one CPU thread")
    run_dir = Path(run_dir)
    configs = select_configs(seed, scopes, models=models, candidate=candidate, budget=budget)
    if run_dir.exists():
        if not resume:
            raise FileExistsError(f"Use a fresh RUN_DIR for NumPy training: {run_dir}")
        manifest = load_manifest(matrix, run_dir, configs=configs, seed=seed)
        if manifest is not None:
            if manifest.get("threads") != threads:
                raise ValueError("Training settings differ from the saved manifest; use a fresh RUN_DIR")
            for name, entry in manifest["candidates"].items():
                load_checkpoint(run_dir, name, entry)
                folder = run_dir / name
                report_path = folder / "validation_report.json"
                predictions_path = folder / "validation_predictions.npz"
                if not report_path.is_file():
                    raise FileNotFoundError(f"Missing validation report for {name}")
                if not predictions_path.is_file():
                    raise FileNotFoundError(f"Missing validation predictions for {name}")
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if (("name" in report and report["name"] != name)
                        or report.get("config") != entry["config"]
                        or report.get("selected_budget") != entry["budget"]):
                    raise ValueError(f"{name}: validation report does not match the manifest")
                saved = _load_npz(predictions_path)
                metrics = score_forecast(saved["actual"], saved["predicted"], saved["current"])
                if not np.isclose(metrics["mse"], report["validation"]["mse"], rtol=1e-12, atol=1e-12):
                    raise ValueError(f"{name}: validation report does not match saved predictions")
            print(f"Reusing {len(manifest['candidates'])} saved checkpoints.", flush=True)
            return manifest["candidates"]
    digest = file_sha256(matrix)
    implementation = implementation_hashes(configs)
    train = load_cohort(matrix, "train")
    valid = load_cohort(matrix, "validation")
    train = train.take(train.original_rows)
    run_dir.mkdir(parents=True, exist_ok=resume)
    entries = {}
    for name, config in configs.items():
        folder = run_dir / name
        if resume and folder.exists():
            reused = _resume_candidate(
                folder, name, config, len(train.origins), valid,
                matrix_sha256=digest, implementation_sha256=implementation, threads=threads,
            )
            if reused is not None:
                entries[name] = reused
                print(f"{name:40s} {reused['validation_mse']:.4f} (resumed)", flush=True)
                continue
            shutil.rmtree(folder)
        payload = train_candidate(config, train, valid, threads)
        folder.mkdir()
        checkpoint = folder / "checkpoint.joblib"
        joblib.dump({"model": payload["model"], "config": config,
                     "budget": payload["budget"]}, checkpoint, compress=3)
        np.savez_compressed(folder / "validation_predictions.npz",
                            origins=valid.origins, actual=valid.actual,
                            predicted=payload["validation_predictions"], current=valid.current)
        save_json(folder / "validation_report.json", {
            "name": name,
            "config": config,
            "matrix_sha256": digest,
            "implementation_sha256": implementation,
            "threads": threads,
            "selected_budget": payload["budget"],
            "training_cap": payload["capacity"],
            "training_origins": payload["training_origins"],
            "budget_scores": payload["budget_scores"],
            "validation": payload["validation"],
            "model_budget": payload["model"].model_budget(),
        })
        entries[name] = {
            "checkpoint": f"{name}/checkpoint.joblib",
            "sha256": file_sha256(checkpoint),
            "config": config,
            "budget": payload["budget"],
            "training_origins": payload["training_origins"],
            "validation_mse": payload["validation"]["mse"],
        }
        print(f"{name:40s} {entries[name]['validation_mse']:.4f}", flush=True)
    if file_sha256(matrix) != digest or implementation_hashes(configs) != implementation:
        raise ValueError("NumPy workflow inputs or code changed during training")
    save_json(run_dir / "manifest.json", {
        "schema_version": CHECKPOINT_SCHEMA,
        "matrix_sha256": digest,
        "implementation_sha256": implementation,
        "seed": seed,
        "scopes": list(scopes),
        "models": sorted({config["algorithm"] for config in configs.values()}),
        "candidate": candidate,
        "fixed_budget": budget,
        "threads": threads,
        "candidates": entries,
    })
    return entries


def _predict(matrix, run_dir, seed, count=None, *, test=None, origins=None):
    manifest = load_manifest(matrix, run_dir)
    if manifest is None:
        raise FileNotFoundError(f"NumPy workflow manifest not found: {Path(run_dir) / 'manifest.json'}")
    if test is None:
        test = load_cohort(matrix, "test")
    if origins is not None:
        sample = test.take(origin_rows(test.origins, origins))
    else:
        if count is None:
            count = len(test.origins)
        sample = sample_test(test, seed, count)
    predictions, metrics, payloads = {}, {}, {}
    with threadpool_limits(limits=manifest["threads"]):
        for name, entry in manifest["candidates"].items():
            payload = load_checkpoint(run_dir, name, entry)
            x = sample.design(payload["config"]["scope"])
            predicted = forecast(payload["model"], x, payload["budget"])
            predictions[name] = predicted
            metrics[name] = score_forecast(sample.actual, predicted, sample.current)
            payloads[name] = payload
    return sample, predictions, metrics, payloads, manifest


def predict_numpy(matrix, run_dir, seed=SEED, count=512, *, origins=None):
    """Load checkpoints and score a seeded or explicit test sample without writing files."""
    sample, predictions, metrics, _, _ = _predict(matrix, run_dir, seed, count, origins=origins)
    return sample, predictions, metrics


def _resume_test_batch(batch_dir, manifest, sample, seed, count, total):
    """Validate and reuse a completed test batch directory."""
    metadata_path = batch_dir / "batch.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Incomplete test batch directory (missing batch.json): {batch_dir}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (metadata.get("schema_version") != 1
            or metadata.get("matrix_sha256") != manifest.get("matrix_sha256")
            or metadata.get("implementation_sha256") != manifest.get("implementation_sha256")
            or metadata.get("seed") != seed
            or metadata.get("count") != count
            or bool(metadata.get("full_test")) != (count == total)
            or set(metadata.get("candidates", {})) != set(manifest["candidates"])):
        raise ValueError(f"Saved test batch does not match the current manifest: {batch_dir.name}")
    predictions, metrics = {}, {}
    for name, entry in manifest["candidates"].items():
        report_path = batch_dir / f"{name}.json"
        predictions_path = batch_dir / f"{name}.npz"
        if not report_path.is_file() or not predictions_path.is_file():
            raise FileNotFoundError(f"Incomplete test batch for {name}: {batch_dir}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("name") != name
                or report.get("config") != entry["config"]
                or report.get("selected_budget") != entry["budget"]
                or report.get("test_seed") != seed
                or report.get("test_count") != count):
            raise ValueError(f"{name}: saved test report does not match batch {batch_dir.name}")
        saved = _load_npz(predictions_path)
        for key, expected in (("origins", sample.origins), ("actual", sample.actual), ("current", sample.current)):
            if not np.array_equal(saved[key], expected):
                raise ValueError(f"{name}: saved test {key} do not match the current test sample")
        score = score_forecast(saved["actual"], saved["predicted"], saved["current"])
        if (not np.isclose(score["mse"], report["test"]["mse"], rtol=1e-12, atol=1e-12)
                or not np.isclose(score["mse"], metadata["candidates"][name], rtol=1e-12, atol=1e-12)):
            raise ValueError(f"{name}: saved test predictions do not match the batch report")
        predictions[name] = saved["predicted"]
        metrics[name] = score
    return sample, predictions, metrics


def test_numpy(matrix, run_dir, seed=SEED, count=None, *, resume=False):
    """Score the full test split (or an explicit subset) into a separate batch."""
    run_dir = Path(run_dir)
    test = load_cohort(matrix, "test")
    total = len(test.origins)
    if count is None:
        count = total
    batch_dir = run_dir / "test" / f"seed{seed}_count{count}"
    if batch_dir.exists():
        if not resume:
            raise FileExistsError(f"Test batch directory already exists: {batch_dir}")
        manifest = load_manifest(matrix, run_dir)
        if manifest is None:
            raise FileNotFoundError(f"NumPy workflow manifest not found: {run_dir / 'manifest.json'}")
        sample = sample_test(test, seed, count)
        result = _resume_test_batch(batch_dir, manifest, sample, seed, count, total)
        print(f"Reusing saved test batch: {batch_dir.name}", flush=True)
        return result
    sample, predictions, metrics, payloads, manifest = _predict(matrix, run_dir, seed, count, test=test)
    batch_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending-", dir=batch_dir.parent) as staging:
        pending = Path(staging)
        for name, predicted in predictions.items():
            np.savez_compressed(pending / f"{name}.npz",
                                origins=sample.origins, actual=sample.actual,
                                predicted=predicted, current=sample.current)
            save_json(pending / f"{name}.json", {
                "name": name,
                "config": payloads[name]["config"],
                "test": metrics[name],
                "selected_budget": payloads[name]["budget"],
                "test_windows": len(sample.origins),
                "test_seed": seed,
                "test_count": count,
                "full_test": count == total,
            })
        save_json(pending / "batch.json", {
            "schema_version": 1,
            "matrix_sha256": manifest["matrix_sha256"],
            "implementation_sha256": manifest["implementation_sha256"],
            "seed": seed,
            "count": count,
            "full_test": count == total,
            "candidates": {name: metrics[name]["mse"] for name in metrics},
        })
        manifest_configs = {name: payload["config"] for name, payload in payloads.items()}
        if (file_sha256(matrix) != manifest["matrix_sha256"]
                or implementation_hashes(manifest_configs) != manifest["implementation_sha256"]):
            raise ValueError("NumPy workflow inputs or code changed during testing")
        # A directory rename publishes the whole batch. A concurrent publisher
        # at this key has a nonempty destination, which rename cannot replace.
        try:
            pending.rename(batch_dir)
        except OSError:
            if batch_dir.exists():
                raise FileExistsError(f"Test batch directory already exists: {batch_dir}") from None
            raise
    return sample, predictions, metrics


def _load_npz(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def _write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.pending")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def report_numpy(run_dir, sample_count=10):
    """Export every saved test batch and its seed/count in the tables."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"NumPy workflow manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("NumPy workflow schema changed. Retrain in a fresh RUN_DIR")
    if sample_count < 1:
        raise ValueError("Sample count must be positive")
    names = list(manifest.get("candidates", {}))
    if not names:
        raise ValueError("No candidates to report")
    for name, entry in manifest["candidates"].items():
        load_checkpoint(run_dir, name, entry)

    batches = []
    for batch_dir in sorted((run_dir / "test").glob("seed*_count*")):
        metadata_path = batch_dir / "batch.json"
        if not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata.get("matrix_sha256") != manifest.get("matrix_sha256")
                or metadata.get("implementation_sha256") != manifest.get("implementation_sha256")):
            raise ValueError(f"Test batch does not match the training manifest: {batch_dir.name}")
        batches.append((batch_dir, metadata))
    if not batches:
        raise ValueError("No test batches found; run --stage test first")

    validations, validation_reports = {}, {}
    validation_reference = None
    for name in names:
        folder = run_dir / name
        validations[name] = _load_npz(folder / "validation_predictions.npz")
        validation_reports[name] = json.loads(
            (folder / "validation_report.json").read_text(encoding="utf-8"))
        entry = manifest["candidates"][name]
        if (("name" in validation_reports[name] and validation_reports[name]["name"] != name)
                or validation_reports[name].get("config") != entry["config"]
                or validation_reports[name].get("selected_budget") != entry["budget"]):
            raise ValueError(f"{name}: validation report does not match the manifest")
        metrics = score_forecast(validations[name]["actual"],
                                 validations[name]["predicted"], validations[name]["current"])
        if not np.isclose(metrics["mse"], validation_reports[name]["validation"]["mse"],
                          rtol=1e-12, atol=1e-12):
            raise ValueError(f"{name}: validation report does not match saved predictions")
        if validation_reference is None:
            validation_reference = validations[name]
        else:
            for key in ("origins", "actual", "current"):
                if not np.array_equal(validations[name][key], validation_reference[key]):
                    raise ValueError(f"{name}: validation {key} do not match the other candidates")

    comparison, horizon_rows = [], []
    for name in names:
        part = validations[name]
        for hour in range(part["actual"].shape[1]):
            errors = part["predicted"][:, hour] - part["actual"][:, hour]
            horizon_rows.append({
                "model": name, "split": "validation", "test_seed": "", "test_count": "",
                "horizon": hour + 1, "mse": float(np.mean(errors ** 2)),
                "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "mae": float(np.mean(np.abs(errors))),
            })

    test_cache = {}
    for batch_dir, metadata in batches:
        seed, count = int(metadata["seed"]), int(metadata["count"])
        arrays = {}
        reference = None
        for name in names:
            entry = manifest["candidates"][name]
            arrays[name] = _load_npz(batch_dir / f"{name}.npz")
            report = json.loads((batch_dir / f"{name}.json").read_text(encoding="utf-8"))
            if (report.get("selected_budget") != entry["budget"]
                    or report.get("config") != entry["config"]
                    or report.get("test_seed") != seed
                    or report.get("test_count") != count):
                raise ValueError(f"{name}: test report does not match batch {batch_dir.name}")
            part = arrays[name]
            if len(part["origins"]) != count:
                raise ValueError(f"{name}: test batch has {len(part['origins'])} origins, expected {count}")
            metrics = score_forecast(part["actual"], part["predicted"], part["current"])
            if not np.isclose(metrics["mse"], report["test"]["mse"], rtol=1e-12, atol=1e-12):
                raise ValueError(f"{name}: test report does not match saved predictions")
            comparison.append({
                "model": name,
                "budget": entry["budget"],
                "validation_mse": validation_reports[name]["validation"]["mse"],
                "test_seed": seed,
                "test_count": count,
                "test_mse": metrics["mse"],
                "test_rmse": metrics["rmse"],
                "test_mae": metrics["mae"],
            })
            for hour in range(part["actual"].shape[1]):
                errors = part["predicted"][:, hour] - part["actual"][:, hour]
                horizon_rows.append({
                    "model": name, "split": "test", "test_seed": seed, "test_count": count,
                    "horizon": hour + 1, "mse": float(np.mean(errors ** 2)),
                    "rmse": float(np.sqrt(np.mean(errors ** 2))),
                    "mae": float(np.mean(np.abs(errors))),
                })
            if reference is None:
                reference = part
            else:
                for key in ("origins", "actual", "current"):
                    if not np.array_equal(part[key], reference[key]):
                        raise ValueError(f"{name}: test {key} in {batch_dir.name} do not match the other candidates")
        test_cache[batch_dir.name] = (metadata, arrays)

    _, (sample_meta, sample_arrays) = max(
        test_cache.items(),
        key=lambda item: (bool(item[1][0].get("full_test")), int(item[1][0]["count"]),
                          int(item[1][0]["seed"])),
    )
    reference = sample_arrays[names[0]]
    rows = np.unique(np.linspace(0, len(reference["origins"]) - 1,
                                 min(sample_count, len(reference["origins"])), dtype=int))
    samples = []
    for row in rows:
        samples.append({
            "index": int(row),
            "origin": str(reference["origins"][row]),
            "actual": reference["actual"][row].tolist(),
            "predictions": {name: sample_arrays[name]["predicted"][row].tolist() for name in names},
        })

    def iter_prediction_rows():
        for name in names:
            part = validations[name]
            for index, origin in enumerate(part["origins"]):
                for hour in range(part["actual"].shape[1]):
                    actual = float(part["actual"][index, hour])
                    predicted = float(part["predicted"][index, hour])
                    yield {
                        "model": name, "split": "validation", "test_seed": "", "test_count": "",
                        "origin": str(origin), "horizon": hour + 1, "actual": actual,
                        "predicted": predicted, "squared_error": (predicted - actual) ** 2,
                    }
        for batch_dir, metadata in batches:
            seed, count = int(metadata["seed"]), int(metadata["count"])
            _, arrays = test_cache[batch_dir.name]
            for name in names:
                part = arrays[name]
                for index, origin in enumerate(part["origins"]):
                    for hour in range(part["actual"].shape[1]):
                        actual = float(part["actual"][index, hour])
                        predicted = float(part["predicted"][index, hour])
                        yield {
                            "model": name, "split": "test", "test_seed": seed, "test_count": count,
                            "origin": str(origin), "horizon": hour + 1, "actual": actual,
                            "predicted": predicted, "squared_error": (predicted - actual) ** 2,
                        }

    exports = run_dir / "exports"
    _write_csv(exports / "comparison.csv", list(comparison[0]), comparison)
    _write_csv(exports / "per_horizon.csv", list(horizon_rows[0]), horizon_rows)
    prediction_fields = [
        "model", "split", "test_seed", "test_count",
        "origin", "horizon", "actual", "predicted", "squared_error",
    ]
    _write_csv(exports / "predictions.csv", prediction_fields, iter_prediction_rows())
    save_json(exports / "samples.json", {
        "test_seed": int(sample_meta["seed"]),
        "test_count": int(sample_meta["count"]),
        "samples": samples,
    })
    save_json(exports / "summary.json", {
        "training_seed": manifest["seed"],
        "test_batches": [
            {"seed": int(metadata["seed"]), "count": int(metadata["count"]),
             "full_test": bool(metadata.get("full_test"))}
            for _, metadata in batches
        ],
        "samples_batch": {"seed": int(sample_meta["seed"]), "count": int(sample_meta["count"])},
        "candidates": comparison,
    })
    return {"models": len(names), "samples": len(samples), "test_batches": len(batches),
            "exports": str(exports)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Explicit NumPy model names; defaults to current models")
    parser.add_argument("--scopes", nargs="+", choices=SCOPES, default=None)
    parser.add_argument("--candidate", help="Train one discovered candidate")
    parser.add_argument("--budget", type=int, help="Fixed budget for --candidate")
    parser.add_argument("--matrix", type=Path, default=NUMPY_MATRIX)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stage", choices=("all", "train", "test", "report"), default="all")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--test-count", type=int, help="Optional test subset; default: all test origins")
    parser.add_argument("--sample-count", type=int, default=10, help="Examples exported by --stage report")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an interrupted run or reuse matching manifest/test batches")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.sample_count < 1:
        parser.error("threads and sample count must be positive")
    if args.test_count is not None and not 1 <= args.test_count <= EXPECTED["test"]:
        parser.error(f"--test-count must be between 1 and {EXPECTED['test']}")
    if args.candidate and args.models:
        parser.error("Use either --candidate or --models, not both")
    if args.budget is not None and args.candidate is None:
        parser.error("--budget requires --candidate")
    if (not args.list_models and not args.dry_run
            and args.stage in ("test", "report")
            and any((args.models, args.candidate, args.budget is not None, args.scopes is not None))):
        parser.error("--models, --scopes, --candidate, and --budget apply only to training stages")
    if not args.list_models and not args.dry_run and args.stage == "report" and args.resume:
        parser.error("--resume applies only to train, test, or all stages")
    if not args.list_models and not args.dry_run and args.stage in ("train", "report") and args.test_count is not None:
        parser.error("--test-count applies only to test stages")
    scopes = tuple(dict.fromkeys(args.scopes)) if args.scopes is not None else SCOPES
    args.output_dir = (args.output_dir or NUMPY_CLI).resolve()
    try:
        if args.list_models or args.dry_run:
            configs = select_configs(args.seed, scopes, models=args.models,
                                     candidate=args.candidate, budget=args.budget)
            print(json.dumps({
                "models": {name: f"{cls.__module__}.{cls.__name__}"
                           for name, cls in discover_models().items()},
                "candidates": configs,
                "stages": ["train", "test", "report"],
            }, indent=2))
            return
        if args.stage in ("all", "train"):
            train_numpy(args.matrix, args.output_dir, seed=args.seed, threads=args.threads,
                        models=args.models, scopes=scopes,
                        candidate=args.candidate, budget=args.budget, resume=args.resume)
        if args.stage in ("all", "test"):
            test_numpy(args.matrix, args.output_dir, seed=args.seed, count=args.test_count,
                       resume=args.resume)
        if args.stage in ("all", "report"):
            print(json.dumps(report_numpy(args.output_dir, args.sample_count), indent=2))
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
