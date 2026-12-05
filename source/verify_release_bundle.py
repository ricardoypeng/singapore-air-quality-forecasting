"""Pure-stdlib verifier and Docker stager for production release model bundles.

Designed to run before Python dependencies are installed (e.g. during GitHub
Actions cache verification) as well as right before Docker image builds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

SHA256SUM_LINE_RE = re.compile(r"([0-9a-f]{64})  (.+)")


def _reject_non_finite(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {constant}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_release_bundle(
    bundle_dir: Path,
    *,
    model_name: str,
    expected_max_val_mse: float,
    require_sums_file: bool = True,
) -> dict[str, Any]:
    """Verify release bundle files, SHA-256 integrity, and evaluation MSE gate."""
    if not isinstance(expected_max_val_mse, (int, float)) or isinstance(expected_max_val_mse, bool):
        raise ValueError(f"expected_max_val_mse must be a finite positive number, got: {expected_max_val_mse!r}")
    expected_max_val_mse = float(expected_max_val_mse)
    if not math.isfinite(expected_max_val_mse) or expected_max_val_mse <= 0:
        raise ValueError(f"expected_max_val_mse must be a finite positive number, got: {expected_max_val_mse!r}")

    artifacts = Path(bundle_dir).resolve()
    if not artifacts.is_dir():
        raise FileNotFoundError(f"Resolved bundle directory does not exist: {artifacts}")

    ckpt_name = f"{model_name}.joblib"
    expected_files = {ckpt_name, "matrices.npz", "model_manifest.json"}
    for fname in sorted(expected_files):
        if not (artifacts / fname).is_file():
            raise FileNotFoundError(f"Missing release artifact: {artifacts / fname}")

    sums_map: dict[str, str] | None = None
    sums_file = artifacts / "SHA256SUMS"
    if require_sums_file or sums_file.is_file():
        if not sums_file.is_file():
            raise FileNotFoundError(f"Missing release checksum file: {sums_file}")
        sums_map = {}
        for line in sums_file.read_text(encoding="utf-8").splitlines():
            match = SHA256SUM_LINE_RE.fullmatch(line)
            if not match or match.group(2) in sums_map:
                raise ValueError(f"Invalid or duplicate SHA256SUMS entry: {line!r}")
            sums_map[match.group(2)] = match.group(1)
        if set(sums_map) != expected_files:
            raise ValueError(
                f"SHA256SUMS file set mismatch: got {sorted(sums_map)}, expected {sorted(expected_files)}"
            )

    manifest_path = artifacts / "model_manifest.json"
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite,
    )
    if not isinstance(manifest, dict) or manifest.get("model_name") != model_name:
        raise ValueError(
            f"Manifest model_name mismatch: {manifest.get('model_name') if isinstance(manifest, dict) else manifest!r} != {model_name!r}"
        )

    metrics = manifest.get("validation_metrics")
    gate = manifest.get("evaluation_gate")
    files = manifest.get("files")
    if not isinstance(metrics, dict) or not isinstance(gate, dict) or not isinstance(files, dict):
        raise ValueError("Manifest missing required dict sections: validation_metrics, evaluation_gate, files")

    try:
        raw_vals = (metrics["mse"], metrics["rmse"], metrics["mae"], gate["max_val_mse"])
    except KeyError as exc:
        raise ValueError(f"Manifest missing required metric/gate key: {exc}") from exc
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_vals):
        raise ValueError(f"Manifest evaluation metrics must be numeric (non-bool): {raw_vals!r}")

    val_mse, val_rmse, val_mae, gate_max_mse = (float(v) for v in raw_vals)
    if (
        gate.get("passed") is not True
        or not all(math.isfinite(v) for v in (val_mse, val_rmse, val_mae, gate_max_mse))
        or val_mse > gate_max_mse
        or val_mse > expected_max_val_mse
    ):
        raise ValueError(
            f"Manifest evaluation gate check failed: passed={gate.get('passed')!r}, "
            f"val_mse={val_mse!r}, val_rmse={val_rmse!r}, val_mae={val_mae!r}, "
            f"gate_max_val_mse={gate_max_mse!r}, configured_max_val_mse={expected_max_val_mse!r}"
        )

    actual_hashes = {fname: _sha256_file(artifacts / fname) for fname in sorted(expected_files)}
    for fname in (ckpt_name, "matrices.npz"):
        expected_sha = files.get(fname)
        if not isinstance(expected_sha, str) or actual_hashes[fname] != expected_sha:
            raise ValueError(
                f"Manifest SHA-256 mismatch for {fname}: manifest={expected_sha!r}, disk={actual_hashes[fname]!r}"
            )

    if sums_map is not None:
        for fname, expected_sha in sums_map.items():
            if actual_hashes[fname] != expected_sha:
                raise ValueError(
                    f"SHA256SUMS mismatch for {fname}: sums={expected_sha!r}, disk={actual_hashes[fname]!r}"
                )

    return {
        "bundle_dir": artifacts,
        "model_name": model_name,
        "val_mse": val_mse,
        "val_rmse": val_rmse,
        "val_mae": val_mae,
        "gate_max_val_mse": gate_max_mse,
        "checkpoint_sha256": actual_hashes[ckpt_name],
        "matrices_sha256": actual_hashes["matrices.npz"],
        "manifest_sha256": actual_hashes["model_manifest.json"],
    }


def stage_verified_bundle(
    verified: dict[str, Any],
    stage_dir: Path,
) -> Path:
    """Copy verified release artifacts into a real (non-symlink) Docker staging directory."""
    stage_path = Path(stage_dir)
    if stage_path.exists() or stage_path.is_symlink():
        if stage_path.is_dir() and not stage_path.is_symlink():
            shutil.rmtree(stage_path)
        else:
            stage_path.unlink()
    stage_path.mkdir(parents=True, exist_ok=True)
    os.chmod(stage_path, 0o755)

    artifacts: Path = verified["bundle_dir"]
    ckpt_name = f"{verified['model_name']}.joblib"
    expected_hashes = {
        ckpt_name: verified["checkpoint_sha256"],
        "matrices.npz": verified["matrices_sha256"],
        "model_manifest.json": verified["manifest_sha256"],
    }
    for fname, expected_sha in expected_hashes.items():
        dst = stage_path / fname
        shutil.copy2(artifacts / fname, dst)
        os.chmod(dst, 0o644)
        actual_sha = _sha256_file(dst)
        if actual_sha != expected_sha:
            raise ValueError(f"Staged artifact checksum changed for {fname}: {actual_sha!r} != {expected_sha!r}")
    return stage_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True, help="Path to release bundle (e.g. model_artifacts/current)")
    parser.add_argument("--model-name", required=True, help="Expected model_name")
    parser.add_argument("--max-val-mse", type=float, required=True, help="Configured maximum allowed validation MSE")
    parser.add_argument("--stage-dir", type=Path, default=None, help="Optional real directory to stage artifacts for Docker build")
    parser.add_argument("--github-output", type=Path, default=None, help="Optional GITHUB_OUTPUT file to append verified metadata")
    args = parser.parse_args(argv)

    verified = verify_release_bundle(
        args.bundle_dir,
        model_name=args.model_name,
        expected_max_val_mse=args.max_val_mse,
        require_sums_file=True,
    )
    if args.stage_dir is not None:
        stage_verified_bundle(verified, args.stage_dir)

    if args.github_output is not None:
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(f"val_mse={verified['val_mse']:.4f}\n")
            fh.write(f"val_rmse={verified['val_rmse']:.4f}\n")
            fh.write(f"val_mae={verified['val_mae']:.4f}\n")
            fh.write(f"gate_max_val_mse={verified['gate_max_val_mse']:.4f}\n")
            fh.write(f"checkpoint_sha256={verified['checkpoint_sha256']}\n")
            fh.write(f"matrices_sha256={verified['matrices_sha256']}\n")
            fh.write(f"manifest_sha256={verified['manifest_sha256']}\n")

    msg = f"Manifest verified: val_mse={verified['val_mse']:.4f} <= {verified['gate_max_val_mse']:.4f}"
    if args.stage_dir is not None:
        msg += f" (staged in {args.stage_dir})"
    print(msg, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Release bundle verification failed: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
