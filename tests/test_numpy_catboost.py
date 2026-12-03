"""Regression checks for the numeric symmetric-tree reproduction."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import catboost
    from catboost import CatBoostRegressor
except ImportError:  # Standalone NumPy environments omit catboost.
    catboost = None
    CatBoostRegressor = None

from source.numpy_models.numpy_catboost import (
    NumpyCatBoostForecast, _TrainingRandom, _parallel_uniform, greedy_log_sum_borders,
)


class NumpyCatBoostTests(unittest.TestCase):
    def test_batched_pcg_draws_match_single_streams_with_warmup(self):
        for offset, draws in enumerate(_parallel_uniform(42, 3, 64)):
            stream = _TrainingRandom(42 + offset)
            stream.advance(10)
            np.testing.assert_array_equal(draws, [stream.uniform() for _ in range(64)])

    def test_greedy_borders_use_distinct_float32_neighbors(self):
        x = np.repeat([0, 2, 4, 8], [1, 4, 4, 1])
        np.testing.assert_array_equal(greedy_log_sum_borders(x, 1), [3])
        np.testing.assert_array_equal(greedy_log_sum_borders(x, 3), [1, 3, 6])
        self.assertEqual(greedy_log_sum_borders(np.ones(3), 3).size, 0)

    def test_independent_training_uses_vector_leaves_and_regularized_updates(self):
        x = np.repeat([[0.0], [1.0]], 4, axis=0)
        y = np.arange(1, 7) * np.repeat([[0.0], [4.0]], 4, axis=0)
        settings = dict(depth=1, border_count=2, l2_leaf_reg=1, learning_rate=1,
                        bagging_temperature=0, random_strength=0)
        model = NumpyCatBoostForecast(**settings).fit(x, y, 2)
        self.assertEqual(model.trees[0].splits, ((0, 0.5),))
        expected = np.arange(1, 7) * np.repeat([[0.4], [3.6]], 4, axis=0)
        np.testing.assert_allclose(model.predict(x, 1), expected)
        snapshot = model.snapshot(1)
        np.testing.assert_array_equal(snapshot.predict(x), model.predict(x, 1))
        np.testing.assert_array_equal(
            NumpyCatBoostForecast(**settings).fit(x, y, 1).predict(x), model.predict(x, 1))
        self.assertEqual(model.model_budget()["actual_trained_iterations"], 2)
        self.assertEqual(snapshot.model_budget()["actual_trained_iterations"], 2)
        self.assertEqual(snapshot.model_budget()["retained_trees"], 1)

    def test_json_inference_uses_split_order_float32_scale_bias_and_prefix(self):
        fixture = {
            "features_info": {"float_features": [
                {"feature_index": 0, "flat_feature_index": 1},
                {"feature_index": 1, "flat_feature_index": 0},
            ]},
            "scale_and_bias": [2.0, list(range(6))],
            "oblivious_trees": [
                {"splits": [
                    {"split_type": "FloatFeature", "float_feature_index": f, "border": 1.0}
                    for f in (0, 1)
                ], "leaf_values": np.repeat([0, 1, 2, 3], 6).tolist()},
                {"splits": None, "leaf_values": [7] * 6},
            ],
        }
        with patch("pathlib.Path.read_text", return_value=json.dumps(fixture)):
            model = NumpyCatBoostForecast.from_catboost_json("export.json")

        x = np.array([[0, 0], [0, 2], [2, 0], [2, 2], [0, 1 + 1e-9]])
        expected = np.array([0, 2, 4, 6, 0])[:, None] + np.arange(6)
        np.testing.assert_array_equal(model.predict(x, 1), expected)
        np.testing.assert_array_equal(model.predict(x), expected + 14)

        fixture["oblivious_trees"][0]["splits"][0]["border"] = float("nan")
        with patch("pathlib.Path.read_text", return_value=json.dumps(fixture)):
            with self.assertRaisesRegex(ValueError, "finite split borders"):
                NumpyCatBoostForecast.from_catboost_json("export.json")

    @unittest.skipIf(catboost is None or getattr(catboost, "__version__", None) != "1.2.10",
                     "Requires CatBoost 1.2.10 for library parity check")
    def test_handwritten_and_json_inference_match_catboost_1_2_10(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(48, 4)).astype(np.float32)
        weights = np.linspace(0.5, 2.0, 6)
        y = (2.0 * x[:, :1] - x[:, 1:2] + 0.5 * x[:, 2:3] ** 2) * weights + rng.normal(scale=0.1, size=(48, 6))
        params = dict(depth=3, learning_rate=0.1, l2_leaf_reg=10.0,
                      bagging_temperature=1.0, random_strength=1.0)
        handwritten = NumpyCatBoostForecast(seed=42, threads=1, **params).fit(x, y, 5)
        library = CatBoostRegressor(
            iterations=5, loss_function="MultiRMSE", eval_metric="MultiRMSE",
            boosting_type="Plain", grow_policy="SymmetricTree", bootstrap_type="Bayesian",
            has_time=False, use_best_model=False, task_type="CPU",
            allow_writing_files=False, thread_count=1, random_seed=42, verbose=False,
            **params,
        )
        library.fit(x, y)
        lib_pred = library.predict(x)
        np.testing.assert_allclose(handwritten.predict(x), lib_pred, rtol=1e-9, atol=1e-9)
        with tempfile.TemporaryDirectory() as folder:
            export = Path(folder) / "catboost.json"
            library.save_model(str(export), format="json")
            imported = NumpyCatBoostForecast.from_catboost_json(export, n_features=4)
            np.testing.assert_allclose(imported.predict(x), lib_pred, rtol=1e-12, atol=1e-12)
