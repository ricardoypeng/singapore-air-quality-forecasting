"""Check the standalone hand-written estimators on small known problems."""

import unittest

import numpy as np

from source.numpy_models.numpy_boosting import NumpyBoostingForecast
from source.numpy_models.numpy_ridge import NumpyRidgeForecast
from source.numpy_workflow import discover_configs


class NumpyModelTests(unittest.TestCase):
    def test_default_suite_and_explicit_catboost(self):
        current = discover_configs(42)
        self.assertEqual({config["algorithm"] for config in current.values()},
                         {"numpy_boosting", "numpy_ridge"})
        explicit = discover_configs(42, models=["numpy_catboost"], scopes=("five",))
        self.assertEqual({config["algorithm"] for config in explicit.values()},
                         {"numpy_catboost"})
        self.assertEqual(len(explicit), 2)

    def test_ridge_satisfies_normal_equations_with_constant_feature(self):
        x = np.column_stack((np.arange(12), np.ones(12), np.arange(12)**2))
        y = 4 + x[:, :1] * np.arange(1, 7) + x[:, 2:] / 5
        model = NumpyRidgeForecast(alpha=2.0).fit(x, y, 1)
        prediction = model.predict(x)
        z = (x - model.center) / model.scale
        np.testing.assert_allclose((prediction - y).mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(z.T @ (y - prediction), 2 * model.coefficients, atol=1e-12)
        np.testing.assert_array_equal(model.coefficients[1], np.zeros(6))

    def test_boosting_splits_and_applies_regularized_vector_leaf_updates(self):
        x = np.repeat([[0.0], [1.0]], 4, axis=0)
        y = np.arange(1, 7) * np.repeat([[0.0], [4.0]], 4, axis=0)
        settings = dict(depth=1, min_leaf=2, bin_count=2, l2=1.0, learning_rate=1.0)
        model = NumpyBoostingForecast(**settings).fit(x, y, 2)
        expected = np.arange(1, 7) * np.repeat([[0.4], [3.6]], 4, axis=0)
        np.testing.assert_allclose(model.predict(x, 1), expected)
        snapshot = model.snapshot(1)
        np.testing.assert_array_equal(snapshot.predict(x), model.predict(x, 1))
        np.testing.assert_array_equal(
            NumpyBoostingForecast(**settings).fit(x, y, 1).predict(x), snapshot.predict(x))
        self.assertLess(np.mean((model.predict(x) - y)**2), np.mean((expected - y)**2))
        self.assertEqual(len(snapshot.trees), 1)
        self.assertEqual(len(model.trees), 2)
        with self.assertRaises(ValueError):
            snapshot.predict(x, 2)
        with self.assertRaises(ValueError):
            model.snapshot(True)
