"""Notebook and evaluation helpers isolated from model implementation hashes."""

from contextlib import contextmanager
import platform
import sys
import warnings

import numpy as np


def origin_rows(available: np.ndarray, selected, *, preserve_order: bool = False) -> np.ndarray:
    """Resolve unique whole-hour Singapore timestamps to row indices in ``available``."""
    parsed = np.asarray(selected, dtype="datetime64[ns]")
    if (parsed.ndim != 1 or not parsed.size or np.isnat(parsed).any()
            or np.any(parsed != parsed.astype("datetime64[h]"))):
        raise ValueError("Enter one or more whole-hour Singapore timestamps, such as 2024-06-11T18.")
    requested = parsed.astype("datetime64[s]")
    if len(np.unique(requested)) != len(requested):
        raise ValueError("Selected origins must be unique.")
    available_seconds = np.asarray(available, dtype="datetime64[s]")
    missing = requested[~np.isin(requested, available_seconds)]
    if missing.size:
        raise ValueError(f"Origins outside the available selection: {', '.join(map(str, missing))}")
    if preserve_order:
        lookup = {origin: index for index, origin in enumerate(available_seconds)}
        return np.asarray([lookup[origin] for origin in requested], dtype=np.intp)
    return np.flatnonzero(np.isin(available_seconds, requested))


@contextmanager
def suppress_accelerate_matmul_warnings(module: str = ""):
    """Suppress NumPy 2.2.6 Apple Silicon Accelerate spurious matmul RuntimeWarnings."""
    with warnings.catch_warnings():
        blas = (np.show_config(mode="dicts")
                .get("Build Dependencies", {})
                .get("blas", {})
                .get("name"))
        if (sys.platform == "darwin" and platform.machine() == "arm64"
                and np.__version__ == "2.2.6" and blas == "accelerate"):
            # NumPy #28687: Accelerate can report spurious floating-point flags on matmul.
            # Finite-value checks still reject non-finite forecasts and targets.
            warnings.filterwarnings(
                "ignore",
                message=r"^(divide by zero|overflow|invalid value) encountered in matmul$",
                category=RuntimeWarning,
                module=module,
            )
        yield
