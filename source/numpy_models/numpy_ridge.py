"""Direct six-output Ridge regression using NumPy linear algebra."""

import numpy as np

from .base import ForecastModel


class NumpyRidgeForecast(ForecastModel):
    name = "numpy_ridge"

    def __init__(self, seed=42, threads=4, alpha=100.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Ridge alpha must be positive and finite")
        self.alpha = alpha

    @classmethod
    def variants(cls):
        return {name: {"parameters": {"alpha": alpha}, "budgets": [1], "training_cap": 1}
                for name, alpha in (("standard", 100.0), ("regularized", 1000.0))}

    def fit(self, x, y, budget):
        values = np.asarray(x, dtype=np.float64)
        targets = np.asarray(y, dtype=np.float64)
        if type(budget) is not int or budget != 1 or self.budget:
            raise ValueError("Use a fresh model and budget 1")
        if (values.ndim != 2 or not values.size or targets.shape != (len(values), 6)
                or not np.isfinite(values).all() or not np.isfinite(targets).all()):
            raise ValueError("Expected finite features and six targets per training row")

        self.center = values.mean(axis=0)
        scale = values.std(axis=0)
        self.scale = np.where(scale > 1e-12, scale, 1.0)
        self.intercept = targets.mean(axis=0)
        standardized = (values - self.center) / self.scale
        gram = np.dot(standardized.T, standardized)
        gram.flat[::len(gram) + 1] += self.alpha
        cross = np.dot(standardized.T, targets - self.intercept)
        self.coefficients = np.linalg.solve(gram, cross)
        self.budget = 1
        return self

    def predict(self, x, budget=None):
        if not self.budget or (budget is not None and (type(budget) is not int or budget != 1)):
            raise ValueError("Prediction requires a fitted Ridge model and budget 1")
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.center) or not np.isfinite(values).all():
            raise ValueError("Expected finite predictors with the fitted width")
        standardized = (values - self.center) / self.scale
        return self.intercept + np.dot(standardized, self.coefficients)

    def model_budget(self):
        return {"outputs": 6, "alpha": self.alpha, "prediction_budget": self.budget}
