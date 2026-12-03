# Standalone NumPy workflow

English | [简体中文](NUMPY_WORKFLOW.zh-CN.md)

This is a separate hand-written workflow. It does **not** change the original
sklearn/CatBoost entry point, registry, notebooks, requirements or checkpoints.

- Original workflow: [main.py](main.py), [source/workflow.py](source/workflow.py), [source/comparison.py](source/comparison.py)
- NumPy workflow: [numpy_main.py](numpy_main.py), [source/numpy_workflow.py](source/numpy_workflow.py), [source/numpy_models](source/numpy_models/)

The two workflows share only prepared data, the matrix/feature schema and
forecasting metrics. The NumPy workflow has its own model registry, runner,
run directories, manifest schema and notebooks.

## Install

```bash
python -m pip install -r requirements-numpy.txt
python -B -m source.prepare
python -B -m source.prepare_recent_weather
python -B -m source.build_experiment_matrices
```

`requirements-numpy.txt` does not install sklearn, scipy or catboost. The
library CatBoost comparison notebook uses the original [requirements.txt](requirements.txt)
because it intentionally runs the third-party library.

## Run

```bash
# inspect the independent registry and candidates
python -B numpy_main.py --list-models
python -B numpy_main.py --dry-run

# default Ridge + histogram boosting suite
python -B numpy_main.py --output-dir tmp/_project/numpy-cli

# one explicit model, including the hand-written CatBoost variant
python -B numpy_main.py --models numpy_catboost --scopes five \
  --output-dir tmp/_project/numpy-catboost

# one fixed candidate/budget
python -B numpy_main.py --candidate numpy_catboost_five_depth6 --budget 500 \
  --scopes five --output-dir tmp/_project/numpy-catboost-500

# incremental stages: train, test, report
python -B numpy_main.py --stage train --output-dir tmp/_project/numpy-cli --resume
python -B numpy_main.py --stage test --output-dir tmp/_project/numpy-cli
# a sampled batch is kept separately from the full batch
python -B numpy_main.py --stage test --output-dir tmp/_project/numpy-cli --test-count 512 --seed 7
python -B numpy_main.py --stage report --output-dir tmp/_project/numpy-cli --sample-count 10
```

Pass `--resume` to continue an interrupted run (completed candidates are
verified and reused; incomplete candidate directories without a validation
report are cleaned and retrained; matching finished manifests and test batches
are verified and reused). Without `--resume`, an existing `--output-dir` or
test batch is rejected. `--threads` controls BLAS / `threadpoolctl` limits
rather than Python-level parallelism inside the pure-NumPy tree loops.

The default output is `OUTPUT/numpy-workflow/cli`. The two CatBoost comparison
notebooks write to `OUTPUT/numpy-workflow/catboost-handwritten` and
`OUTPUT/numpy-workflow/catboost-library`. All of them are separate from the
original `checkpoints-v2` runs. `OUTPUT` follows the shared
`source/experiment_paths.py` matrix location.

## What a run does

1. Loads the shared `x_train`/`y_train`, validation and test cohorts.
2. Restricts training to the 25,668 original training origins.
3. Fits each candidate at its declared `training_cap`, scores every declared
   budget on validation and keeps the lowest-MSE budget.
4. Refits only when a model's capacity policy requires it, snapshots the
   selected budget, and writes an independent checkpoint per candidate.
5. Scores the full test split by default (`--test-count` selects a subset).
   Each seed and count pair gets a `test/seed{seed}_count{count}/` batch.
   The runner publishes the batch after writing all candidate arrays and reports
   and rejects a test request if that batch directory already exists.
   Use `--stage report` to export saved batches. `--sample-count` controls the
   number of examples in that export.
6. `--stage report` exports every saved test batch:
   `exports/comparison.csv`, `per_horizon.csv`, `predictions.csv`,
   `samples.json` and `summary.json`. The tables carry `test_seed` and
   `test_count`; `summary.json` separates `training_seed` from
   `test_batches`, and `samples.json` names the batch used for examples.

Checkpoints are stored with a SHA-256 in the manifest together with their
candidate config and budget. Test/report stages verify the file hash and the
checkpoint payload identity before inference, so swapping a same-width
checkpoint from another candidate fails. Reusing a manifest without checkpoint
identity requires a fresh retrain.

The NumPy workflow selects budgets on validation, not with the original
workflow's chronological CV. This keeps the standalone runner small; the
CatBoost comparison notebooks instead train one fixed 500-tree budget.

## Notebooks

| Language | Training | Test comparison |
| --- | --- | --- |
| English | [Train and save checkpoints](numpy_model_training.ipynb) | [Test and plot comparisons](numpy_model_test_comparison.ipynb) |
| 简体中文 | [训练并保存 checkpoint](numpy_model_training.zh-CN.ipynb) | [测试与对照出图](numpy_model_test_comparison.zh-CN.ipynb) |

Both language pairs use the same NumPy run directory by default. Training selects all registered hand-written models and both input scopes. Test loads the saved checkpoints and uses the same 512 origins for every model by default. Set `SAMPLE_COUNT` and `TEST_SEED` to change the sample, or list specific Singapore-time test origins in `TEST_ORIGINS`. The forecast examples show the 24-hour observed East PM2.5 input alongside six hours of actual and predicted values. Use `PLOT_ORIGINS` to choose which scored origins appear in the examples. The CatBoost configurations can take time to train.

### CatBoost parity notebooks

| Language | Hand-written NumPy | Library reference |
| --- | --- | --- |
| English | [Hand-written CatBoost](numpy_catboost_handwritten.ipynb) | [Library CatBoost + JSON check](numpy_catboost_library.ipynb) |
| 简体中文 | [手写版 CatBoost](numpy_catboost_handwritten.zh-CN.ipynb) | [第三方库版 CatBoost 与 JSON 校验](numpy_catboost_library.zh-CN.ipynb) |

Both notebooks train the same five-region, depth-6, 500-tree, seed-42 configuration and score the full 3,818-origin test set in separate run directories.
The library notebook checks CatBoost's native inference against NumPy inference
from the same exported JSON. Its export includes a manifest with the matrix
hash, training settings and model hash. The handwritten notebook compares the
independently trained models only when the reference export passes these
checks. Rerun the library notebook to create a manifest for an older export.

## Independence guarantees

- Adding/removing a NumPy model does not change the original `source.models` discovery.
- The NumPy manifest has its own `schema_version`; the original comparison
  manifest is not read.
- The NumPy requirements and run directories are separate.
- The hand-written CatBoost JSON importer lives in `source/numpy_models` and is
  exercised by the library reference notebook.
