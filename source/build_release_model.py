"""Train and package the configured production serving model with an evaluation gate.

Reads the target model configuration from production_model.json (unless overridden
via CLI flags) and writes a self-contained bundle containing:
- <model_name>.joblib
- matrices.npz
- model_manifest.json
- SHA256SUMS
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import tempfile
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import joblib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.comparison import (
    CHECKPOINT_SCHEMA,
    comparison_configs,
    file_sha256,
    implementation_hashes,
    load_cohort,
    prepare_designs,
    train_candidate,
)
from source.experiment_paths import MATRIX as DEFAULT_MATRIX_PATH
from source.workflow import save_json

DEFAULT_CONFIG_PATH = ROOT / "production_model.json"
DEFAULT_MODEL_NAME = "blend_catboost_80_analog_20"
DEFAULT_MAX_VAL_MSE = 35.0
MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


@contextmanager
def _release_switch_lock(output_dir: Path):
    """Serialize current-pointer switches and stale-release pruning per output_dir.

    Readers (e.g., frontend/server.py) acquire LOCK_SH on output_dir/.release.lock
    while resolving and loading a release bundle; writers acquire LOCK_EX here so
    a release directory is never pruned while a reader is still loading it.
    """
    lock_path = output_dir / ".release.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _validate_bundle_params(
    *,
    model_name: Any,
    max_val_mse: Any,
    seed: Any,
    threads: Any,
    source_label: str | None = None,
) -> dict[str, Any]:
    """Validate and normalize model release parameters."""
    loc = f" in {source_label}" if source_label else ""
    if not isinstance(model_name, str):
        raise ValueError(f"Invalid model_name{loc}: {model_name!r}")
    normalized_name = model_name.strip()
    if not MODEL_NAME_RE.match(normalized_name):
        raise ValueError(f"Invalid model_name{loc}: {normalized_name!r}")

    if isinstance(max_val_mse, bool) or not isinstance(max_val_mse, (int, float)):
        raise ValueError("max_val_mse must be a finite positive number")
    normalized_mse = float(max_val_mse)
    if not math.isfinite(normalized_mse) or normalized_mse <= 0:
        raise ValueError("max_val_mse must be a finite positive number")

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or isinstance(threads, bool)
        or not isinstance(threads, int)
    ):
        raise ValueError("seed and threads must be integers")
    if seed < 0:
        raise ValueError("seed must be >= 0")
    if threads < 1:
        raise ValueError("threads must be >= 1")

    return {
        "model_name": normalized_name,
        "max_val_mse": normalized_mse,
        "seed": seed,
        "threads": threads,
    }


def load_production_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate production_model.json."""
    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing production model config: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Production model config must be a JSON object")

    return _validate_bundle_params(
        model_name=raw.get("model_name"),
        max_val_mse=raw.get("max_val_mse"),
        seed=raw.get("seed", 42),
        threads=raw.get("threads", 4),
        source_label=str(path),
    )


def build_release_bundle(
    matrix_path: Path,
    output_dir: Path,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    seed: int = 42,
    threads: int = 4,
    max_val_mse: float = DEFAULT_MAX_VAL_MSE,
    git_sha: str | None = None,
) -> dict[str, Any]:
    """Train the configured production model, enforce the MSE gate, and write checksums."""
    matrix_path = Path(matrix_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not matrix_path.is_file():
        raise FileNotFoundError(f"Missing matrices archive: {matrix_path}")

    params = _validate_bundle_params(
        model_name=model_name,
        max_val_mse=max_val_mse,
        seed=seed,
        threads=threads,
    )
    model_name = params["model_name"]
    max_val_mse = params["max_val_mse"]
    seed = params["seed"]
    threads = params["threads"]

    configs = comparison_configs(seed)
    if model_name not in configs:
        available = ", ".join(sorted(configs))
        raise KeyError(f"Unknown model name: {model_name!r}. Available: {available}")
    selected_configs = {model_name: configs[model_name]}

    current_link = output_dir / "current"
    if current_link.exists() and not current_link.is_symlink():
        raise RuntimeError(f"Expected {current_link} to be a symlink, found non-symlink path")

    matrix_sha = file_sha256(matrix_path)
    impl_hashes = implementation_hashes(selected_configs)
    train = load_cohort(matrix_path, "train")
    valid = load_cohort(matrix_path, "validation")
    designs = prepare_designs(selected_configs, train, valid)

    print(f"Training production model {model_name} (seed={seed}, threads={threads})...", flush=True)
    payload = train_candidate(selected_configs[model_name], designs, valid, threads)
    validation = payload["validation"]
    val_mse = float(validation["mse"])
    val_rmse = float(validation["rmse"])
    val_mae = float(validation["mae"])
    print(f"Validation MSE for {model_name}: {val_mse:.4f} (gate <= {max_val_mse:.4f})", flush=True)

    if not all(math.isfinite(metric) for metric in (val_mse, val_rmse, val_mae)) or val_mse > max_val_mse:
        raise RuntimeError(
            f"Evaluation gate failed: {model_name} validation metrics "
            f"(mse={val_mse:.4f}, rmse={val_rmse:.4f}, mae={val_mae:.4f}) "
            f"failed finite/threshold gate (<= {max_val_mse:.4f})"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    releases_dir = output_dir / "releases"
    releases_dir.mkdir(parents=True, exist_ok=True)
    if current_link.exists() and not current_link.is_symlink():
        raise RuntimeError(f"Expected {current_link} to be a symlink, found non-symlink path")

    checkpoint_name = f"{model_name}.joblib"
    release_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(4)}"
    stage_dir = Path(tempfile.mkdtemp(prefix=f".stage_{release_id}_", dir=releases_dir))
    os.chmod(stage_dir, 0o755)
    release_dir = releases_dir / release_id
    tmp_link = output_dir / f".current.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    promoted = False
    try:
        staged_checkpoint = stage_dir / checkpoint_name
        joblib.dump({**payload, "name": model_name}, staged_checkpoint, compress=3)
        os.chmod(staged_checkpoint, 0o644)

        staged_matrix = stage_dir / "matrices.npz"
        shutil.copy2(matrix_path, staged_matrix)
        os.chmod(staged_matrix, 0o644)

        checkpoint_sha = file_sha256(staged_checkpoint)
        copied_matrix_sha = file_sha256(staged_matrix)
        if copied_matrix_sha != matrix_sha:
            raise RuntimeError("Matrix archive checksum changed during bundling")

        manifest = {
            "schema_version": CHECKPOINT_SCHEMA,
            "model_name": model_name,
            "git_sha": (git_sha or "").strip() or (os.environ.get("GITHUB_SHA") or "").strip() or "local",
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "threads": threads,
            "evaluation_gate": {
                "max_val_mse": max_val_mse,
                "passed": True,
            },
            "validation_metrics": payload["validation"],
            "budget": payload["budget"],
            "training_origins": payload["training_origins"],
            "implementation_sha256": impl_hashes,
            "files": {
                checkpoint_name: checkpoint_sha,
                "matrices.npz": copied_matrix_sha,
            },
        }
        staged_manifest = stage_dir / "model_manifest.json"
        save_json(staged_manifest, manifest)
        os.chmod(staged_manifest, 0o644)
        manifest_sha = file_sha256(staged_manifest)

        checksum_lines = [
            f"{checkpoint_sha}  {checkpoint_name}",
            f"{copied_matrix_sha}  matrices.npz",
            f"{manifest_sha}  model_manifest.json",
        ]
        staged_sums = stage_dir / "SHA256SUMS"
        staged_sums.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
        os.chmod(staged_sums, 0o644)

        # Serialize release finalization, pointer switch, and stale-release pruning per output_dir.
        with _release_switch_lock(output_dir):
            if current_link.exists() and not current_link.is_symlink():
                raise RuntimeError(f"Expected {current_link} to be a symlink, found non-symlink path")
            stage_dir.replace(release_dir)
            os.symlink(Path("releases") / release_id, tmp_link)
            tmp_link.replace(current_link)
            promoted = True

            active_dir = current_link.resolve()
            for entry in releases_dir.iterdir():
                if entry.name.startswith(".stage_"):
                    continue
                if entry.resolve() == active_dir:
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
    finally:
        tmp_link.unlink(missing_ok=True)
        shutil.rmtree(stage_dir, ignore_errors=True)
        if not promoted:
            shutil.rmtree(release_dir, ignore_errors=True)
    print(f"Release bundle written to {current_link} -> releases/{release_id}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to production_model.json",
    )
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX_PATH, help="Path to matrices.npz")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for release bundle artifacts")
    parser.add_argument("--model-name", default=None, help="Override model_name from config")
    parser.add_argument("--seed", type=int, default=None, help="Override seed from config")
    parser.add_argument("--threads", type=int, default=None, help="Override threads from config")
    parser.add_argument("--max-val-mse", type=float, default=None, help="Override max_val_mse from config")
    args = parser.parse_args()

    cfg = load_production_config(args.config)
    manifest = build_release_bundle(
        args.matrix,
        args.output_dir,
        model_name=args.model_name if args.model_name is not None else cfg["model_name"],
        seed=args.seed if args.seed is not None else cfg["seed"],
        threads=args.threads if args.threads is not None else cfg["threads"],
        max_val_mse=args.max_val_mse if args.max_val_mse is not None else cfg["max_val_mse"],
    )
    print(json.dumps(manifest["validation_metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
