"""Paths for the standalone NumPy workflow, separate from the original runs."""

from source.experiment_paths import MATRIX, OUTPUT

NUMPY_MATRIX = MATRIX
NUMPY_OUTPUT = OUTPUT / "numpy-workflow"
NUMPY_CLI = NUMPY_OUTPUT / "cli"
NUMPY_CATBOOST_RUNS = {
    "catboost_five_depth6": NUMPY_OUTPUT / "catboost-library",
    "numpy_catboost_five_depth6": NUMPY_OUTPUT / "catboost-handwritten",
}
