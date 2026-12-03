# Standalone NumPy model contract

This package is discovered only by [the NumPy workflow](../numpy_workflow.py).
The original `source/models` registry is not imported or modified.

## Models

| Name | Variants | Default suite | Notes |
| --- | --- | --- | --- |
| `numpy_ridge` | `standard` (alpha 100), `regularized` (alpha 1000) | yes | six-output standardized Ridge |
| `numpy_boosting` | `standard` (30/60 rounds) | yes | one tree per round with six shared outputs and independently chosen node splits |
| `numpy_catboost` | `depth4`, `depth6` (200/500 trees) | no, `explicit_only` | numeric CatBoost 1.2.10 reproduction; 500 trees is slow |

Each class implements the same compact contract used by the original models:
`name`, `variants()`, `fit`, `predict`, `snapshot`, `training_capacity` and
`model_budget`. The NumPy workflow passes `seed`, `threads` and the declared
variant parameters to the constructor.

## Adding a model

Add a module in this package with a concrete `ForecastModel` subclass defined
in that module. The workflow discovers it automatically:

```bash
python -B numpy_main.py --list-models
python -B numpy_main.py --dry-run
```

Set `explicit_only = True` when a model should be run only by explicit
`--models`/`--candidate` selection, as `numpy_catboost` does.

## Tests

```bash
python -B -m unittest discover -s tests -p 'test_numpy*.py' -v
```
