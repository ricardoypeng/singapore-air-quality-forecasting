"""Multi-output histogram gradient boosting with explicit split and leaf fitting."""

from dataclasses import dataclass

import numpy as np

from .base import ForecastModel


@dataclass
class TreeNode:
    value: np.ndarray
    feature: int = -1
    split_bin: int = -1
    left: int = -1
    right: int = -1


def best_split(encoded, residual, bin_count, min_leaf, l2):
    """Score a common split across all outputs using cumulative residual histograms."""
    size = encoded.shape[0] * bin_count
    cells = encoded.ravel()
    counts = np.bincount(cells, minlength=size).reshape(-1, bin_count)
    sums = np.stack([
        np.bincount(cells, weights=np.tile(column, len(encoded)), minlength=size)
        .reshape(-1, bin_count)
        for column in residual.T
    ], axis=-1)
    left_count = counts.cumsum(axis=1)[:, :-1]
    right_count = len(residual) - left_count
    left_sum = sums.cumsum(axis=1)[:, :-1]
    total = residual.sum(axis=0)
    right_sum = total - left_sum
    gain = ((left_sum**2).sum(axis=-1) / (left_count + l2)
            + (right_sum**2).sum(axis=-1) / (right_count + l2)
            - np.dot(total, total) / (len(residual) + l2))
    gain[(left_count < min_leaf) | (right_count < min_leaf)] = -np.inf
    feature, boundary = np.unravel_index(gain.argmax(), gain.shape)
    if gain[feature, boundary] > 0.0:
        return feature, boundary
    return None


class NumpyBoostingForecast(ForecastModel):
    name = "numpy_boosting"

    def __init__(self, seed=42, threads=4, depth=3, min_leaf=30,
                 bin_count=32, feature_count=16, l2=10.0, learning_rate=0.12):
        if (type(depth) is not int or depth < 1
                or type(min_leaf) is not int or min_leaf < 1
                or type(bin_count) is not int or not 2 <= bin_count <= 256
                or type(feature_count) is not int or feature_count < 1
                or not np.isfinite(l2) or l2 <= 0 or not 0 < learning_rate <= 1):
            raise ValueError("Invalid tree or boosting parameters")
        self.seed = seed
        self.depth = depth
        self.min_leaf = min_leaf
        self.bin_count = bin_count
        self.feature_count = feature_count
        self.l2 = l2
        self.learning_rate = learning_rate
        self.trees = []

    @classmethod
    def variants(cls):
        return {"standard": {"parameters": {}, "budgets": [30, 60], "training_cap": 60}}

    def _bin(self, values):
        return np.stack([
            np.searchsorted(edges, column, side="left")
            for edges, column in zip(self.edges, values.T)
        ]).astype(np.uint8)

    def _fit_tree(self, binned, features, residual):
        codes = binned[features].astype(np.int32)
        codes += np.arange(len(features), dtype=np.int32)[:, None] * self.bin_count
        nodes = []

        def grow(rows, depth):
            errors = residual[rows]
            value = self.learning_rate * errors.sum(axis=0) / (len(rows) + self.l2)
            node = TreeNode(value)
            index = len(nodes)
            nodes.append(node)
            if depth < self.depth and len(rows) >= 2 * self.min_leaf:
                split = best_split(codes[:, rows], errors, self.bin_count, self.min_leaf, self.l2)
                if split is not None:
                    feature, boundary = split
                    node.feature = int(features[feature])
                    node.split_bin = int(boundary)
                    left = binned[node.feature, rows] <= boundary
                    node.left = grow(rows[left], depth + 1)
                    node.right = grow(rows[~left], depth + 1)
            return index

        grow(np.arange(len(residual)), 0)
        return nodes

    @staticmethod
    def _predict_tree(nodes, binned):
        output = np.empty((binned.shape[1], 6))
        pending = [(0, np.arange(binned.shape[1]))]
        while pending:
            index, rows = pending.pop()
            node = nodes[index]
            if node.feature == -1:
                output[rows] = node.value
            else:
                left = binned[node.feature, rows] <= node.split_bin
                pending.extend(((node.left, rows[left]), (node.right, rows[~left])))
        return output

    def fit(self, x, y, budget):
        values = np.asarray(x, dtype=np.float64)
        targets = np.asarray(y, dtype=np.float64)
        if type(budget) is not int or budget < 1 or self.budget:
            raise ValueError("Use a fresh model and a positive tree budget")
        if (values.ndim != 2 or not values.size or targets.shape != (len(values), 6)
                or not np.isfinite(values).all() or not np.isfinite(targets).all()):
            raise ValueError("Expected finite features and six targets per training row")
        cuts = np.arange(1, self.bin_count) / self.bin_count
        self.edges = np.quantile(values, cuts, axis=0).T.copy()
        binned = self._bin(values)
        self.intercept = targets.mean(axis=0)
        residual = targets - self.intercept
        generator = np.random.default_rng(self.seed)
        width = values.shape[1]
        trees = []
        for _ in range(budget):
            features = np.sort(generator.choice(width, min(self.feature_count, width), replace=False))
            tree = self._fit_tree(binned, features, residual)
            residual -= self._predict_tree(tree, binned)
            trees.append(tree)
        self.trees = trees
        self.budget = budget
        return self

    def predict(self, x, budget=None):
        end = self.budget if budget is None else budget
        if type(end) is not int or not 1 <= end <= self.budget:
            raise ValueError("Prediction prefix must be within the fitted budget")
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.edges) or not np.isfinite(values).all():
            raise ValueError("Expected finite predictors with the fitted width")
        binned = self._bin(values)
        output = np.broadcast_to(self.intercept, (len(values), 6)).copy()
        for tree in self.trees[:end]:
            output += self._predict_tree(tree, binned)
        return output

    def snapshot(self, budget):
        result = super().snapshot(budget)
        result.trees = result.trees[:budget]
        return result

    def model_budget(self):
        return {"outputs": 6, "shared_tree_structure": True, "retained_trees": self.budget}
