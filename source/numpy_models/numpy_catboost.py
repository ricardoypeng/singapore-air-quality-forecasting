"""Numeric, symmetric-tree boosting and CatBoost JSON inference in NumPy."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from .base import ForecastModel


# CatBoost v1.2.10 util/random/fast.h derives two PCG32 streams from one seed.
_PCG_MULTIPLIER = 6364136223846793005
_UINT64_MASK = (1 << 64) - 1
_UINT32_MASK = (1 << 32) - 1
_UNIFORM_SCALE = 1 / ((1 << 53) - 1)
_BOOTSTRAP_BLOCK = 1000


def _pcg_output(state):
    value = (((state >> 18) ^ state) >> 27) & _UINT32_MASK
    rotation = state >> 59
    return ((value >> rotation) | (value << ((32 - rotation) & 31))) & _UINT32_MASK


def _pcg_pair(seed):
    state = seed
    draws = []
    for _ in range(6):
        state = (state * _PCG_MULTIPLIER + 1) & _UINT64_MASK
        draws.append(_pcg_output(state))
    first_sequence, second_sequence = draws[2], draws[5]
    if (first_sequence & 0x7fffffff) == (second_sequence & 0x7fffffff):
        second_sequence ^= _UINT32_MASK
    return (draws[0] | (draws[1] << 32), draws[3] | (draws[4] << 32),
            (first_sequence << 1) | 1, (second_sequence << 1) | 1)


class _TrainingRandom:
    def __init__(self, seed):
        self.first, self.second, self.first_step, self.second_step = _pcg_pair(seed)

    def uint64(self):
        self.first = (self.first * _PCG_MULTIPLIER + self.first_step) & _UINT64_MASK
        self.second = (self.second * _PCG_MULTIPLIER + self.second_step) & _UINT64_MASK
        return (_pcg_output(self.first) << 32) | _pcg_output(self.second)

    def advance(self, count):
        for _ in range(count):
            self.uint64()

    def uniform(self):
        return (self.uint64() >> 11) * _UNIFORM_SCALE

    def normal(self):
        while True:
            x = 2 * self.uniform() - 1
            y = 2 * self.uniform() - 1
            radius = x * x + y * y
            if 0 < radius <= 1:
                return x * math.sqrt(-2 * math.log(radius) / radius)


def _parallel_uniform(seed, stream_count, count):
    """Generate consecutive PCG draws for each stream after the ten-draw warmup."""
    params = np.asarray([_pcg_pair((seed + i) & _UINT64_MASK)
                         for i in range(stream_count)], dtype=np.uint64)
    power, offset = 1, 0
    factors, offsets = [], []
    for index in range(count + 10):
        power = (power * _PCG_MULTIPLIER) & _UINT64_MASK
        offset = (offset * _PCG_MULTIPLIER + 1) & _UINT64_MASK
        if index >= 10:
            factors.append(power)
            offsets.append(offset)
    factors, offsets = np.asarray(factors, dtype=np.uint64), np.asarray(offsets, dtype=np.uint64)
    first = _pcg_output(params[:, 0, None] * factors + params[:, 2, None] * offsets)
    second = _pcg_output(params[:, 1, None] * factors + params[:, 3, None] * offsets)
    return (((first << 32) | second) >> 11) * _UNIFORM_SCALE


def _threshold_noise(seed, border_counts):
    # The polar transform discards pairs outside the unit circle.
    pairs = max(border_counts) * 2 + 24
    uniform = _parallel_uniform(seed, len(border_counts), 2 * pairs)
    x, y = (2 * uniform[:, ::2] - 1), (2 * uniform[:, 1::2] - 1)
    radius = x * x + y * y
    result = []
    for i, count in enumerate(border_counts):
        valid = (radius[i] > 0) & (radius[i] <= 1)
        selected = radius[i, valid][:count]
        draws = x[i, valid][:count] * np.sqrt(-2 * np.log(selected) / selected)
        if len(draws) < count:
            rng = _TrainingRandom((seed + i) & _UINT64_MASK)
            rng.advance(10 + 2 * pairs)
            draws = np.r_[draws, [rng.normal() for _ in range(count - len(draws))]]
        result.append(draws)
    return result


def _bayesian_weights(seed, size, temperature):
    blocks = (size + _BOOTSTRAP_BLOCK - 1) // _BOOTSTRAP_BLOCK
    uniform = _parallel_uniform(seed, blocks, _BOOTSTRAP_BLOCK).ravel()[:size].astype(np.float32)
    # The CPU bootstrap uses the fastapprox logarithm. See LICENSE-fastapprox.
    # Use its float32 mantissa approximation to match split scoring.
    bits = uniform.view(np.uint32)
    mantissa = ((bits & 0x007fffff) | 0x3f000000).view(np.float32)
    exponent = bits.astype(np.float32) * np.float32(2 ** -23)
    log2 = (exponent - np.float32(124.22551499) - np.float32(1.498030302) * mantissa
            - np.float32(1.72587999) / (np.float32(0.3520887068) + mantissa))
    return np.power(-np.float32(0.69314718) * log2, temperature)

@dataclass
class SymmetricTree:
    """A threshold per depth and one vector per combination of decisions."""

    splits: tuple[tuple[int, float], ...]
    leaves: np.ndarray

    def predict(self, x):
        leaf = np.zeros(len(x), dtype=np.intp)
        for level, (feature, border) in enumerate(self.splits):
            leaf |= (x[:, feature] > border).astype(np.intp) << level
        return self.leaves[leaf]



class _BorderQueue:
    """Match CatBoost's macOS max-heap ordering when bin gains are equal."""

    def __init__(self):
        self.entries = []

    def __bool__(self):
        return bool(self.entries)

    def _sift_up(self, index, entry):
        while index:
            parent = (index - 1) // 2
            if self.entries[parent][0] >= entry[0]:
                break
            self.entries[index] = self.entries[parent]
            index = parent
        self.entries[index] = entry

    def push(self, entry):
        self.entries.append(entry)
        self._sift_up(len(self.entries) - 1, entry)

    def pop(self):
        top = self.entries[0]
        index = 0
        while 2 * index + 1 < len(self.entries):
            child = 2 * index + 1
            if child + 1 < len(self.entries) and self.entries[child + 1][0] > self.entries[child][0]:
                child += 1
            self.entries[index] = self.entries[child]
            index = child
        last = self.entries.pop()
        if index < len(self.entries):
            self._sift_up(index, last)
        return top


def greedy_log_sum_borders(column, limit):
    """Recursively split the bin with the largest increase in log bin mass."""
    ordered = np.sort(np.asarray(column, dtype=np.float32))
    values, counts = np.unique(ordered, return_counts=True)
    endpoints = np.r_[0, counts.cumsum()]
    bins = _BorderQueue()

    def enqueue(start, stop):
        if stop - start < 2:
            return
        first, last = endpoints[start], endpoints[stop]
        mid_value = ordered[(first + last) // 2]
        mid = int(np.searchsorted(values, mid_value))
        best_gain, boundary = -math.inf, -1
        for split in (mid, mid + 1):
            if start < split < stop:
                left = endpoints[split] - first
                right = last - endpoints[split]
                gain = math.log(left + 1e-8) + math.log(right + 1e-8) - math.log(last - first + 1e-8)
                if gain > best_gain:
                    best_gain, boundary = gain, split
        bins.push((best_gain, start, stop, boundary))

    enqueue(0, len(values))
    borders = []
    for _ in range(limit):
        if not bins:
            break
        _, start, stop, boundary = bins.pop()
        border = np.float32(0.5) * values[boundary - 1] + np.float32(0.5) * values[boundary]
        borders.append(border)
        enqueue(start, boundary)
        enqueue(boundary, stop)
    return np.unique(np.asarray(borders, dtype=np.float32))


def split_scores(bins, count, leaf_ids, leaf_count, weights, weighted_errors, l2):
    """Aggregate regularized cosine scores over both candidate children and all outputs."""
    stride = count + 1
    cells = leaf_ids * stride + bins
    histogram = np.stack([
        np.bincount(cells, weights=values, minlength=leaf_count * stride)
        for values in (weights, *weighted_errors)
    ]).reshape(7, leaf_count, stride).cumsum(axis=-1)
    left = histogram[:, :, :-1]
    right = histogram[:, :, -1:] - left
    left_mean = left[1:] / (left[0] + l2)
    right_mean = right[1:] / (right[0] + l2)
    numerator = (left_mean * left[1:] + right_mean * right[1:]).sum(axis=(0, 1))
    denominator = (left_mean**2 * left[0] + right_mean**2 * right[0]).sum(axis=(0, 1))
    return numerator / np.sqrt(np.maximum(denominator, 1e-100))


class NumpyCatBoostForecast(ForecastModel):
    """Recreate the project's numeric Plain/MultiRMSE model from training data."""

    name = "numpy_catboost"
    explicit_only = True

    def __init__(self, seed=42, threads=4, depth=6, learning_rate=0.05, l2_leaf_reg=10.0,
                 border_count=254, bagging_temperature=1.0, random_strength=1.0):
        if (type(depth) is not int or not 1 <= depth <= 6
                or type(border_count) is not int or not 1 <= border_count <= 254
                or type(threads) is not int or threads < 1
                or type(seed) is not int or not 0 <= seed <= _UINT64_MASK
                or not np.isfinite([learning_rate, l2_leaf_reg, bagging_temperature, random_strength]).all()
                or not 0 < learning_rate <= 1 or l2_leaf_reg <= 0
                or bagging_temperature < 0 or random_strength < 0):
            raise ValueError("Invalid symmetric boosting configuration")
        self.seed = seed
        self.threads = threads
        self.depth = depth
        self.learning_rate = float(np.float32(learning_rate))
        self.l2 = l2_leaf_reg
        self.border_count = border_count
        self.bagging_temperature = bagging_temperature
        self.random_strength = random_strength
        self.scale = 1.0
        self.bias = np.zeros(6)
        self.trees = []
        self.training_budget = 0

    @classmethod
    def variants(cls):
        return {f"depth{depth}": {"parameters": {"depth": depth}, "budgets": [200, 500],
                                 "training_cap": 500} for depth in (4, 6)}

    def training_capacity(self, selected_budget, search_capacity):
        return search_capacity

    def fit(self, x, y, budget):
        values = np.asarray(x, dtype=np.float32)
        targets = np.asarray(y, dtype=np.float32).astype(np.float64)
        if (self.budget or type(budget) is not int or budget < 1 or values.ndim != 2
                or not values.size or targets.shape != (len(values), 6)
                or not np.isfinite(values).all() or not np.isfinite(targets).all()):
            raise ValueError("Expected a fresh model, finite X and six targets, and a positive budget")
        self.n_features = values.shape[1]
        self.borders = tuple(greedy_log_sum_borders(column, self.border_count) for column in values.T)
        binned = np.asarray([
            np.searchsorted(edges, column, side="left")
            for edges, column in zip(self.borders, values.T)
        ], dtype=np.uint8)
        candidates = [(feature, len(edges)) for feature, edges in enumerate(self.borders) if len(edges)]
        self.bias = targets.mean(axis=0).astype(np.float32).astype(np.float64)
        residual = targets - self.bias
        rng = _TrainingRandom(self.seed)
        border_counts = [count for _, count in candidates]
        trees = []
        for iteration in range(budget):
            # The CPU trainer consumes a fold draw and a derivative seed each round.
            rng.advance(2)
            if self.bagging_temperature:
                weights = _bayesian_weights(rng.uint64(), len(values), self.bagging_temperature)
            else:
                weights = np.ones(len(values))
            weighted_errors = (residual * weights[:, None]).T.copy()
            noise = (self.random_strength * np.sqrt(np.square(residual).sum() / len(values))
                     / (1 + np.exp(min(iteration * self.learning_rate - np.log(len(values)), 700))))
            leaf = np.zeros(len(values), dtype=np.intp)
            splits = []
            for level in range(self.depth):
                if not candidates:
                    break
                # RSM=1 still consumes a draw for each candidate feature.
                rng.advance(len(candidates))
                split_seed = rng.uint64()
                perturbations = _threshold_noise(split_seed, border_counts) if noise else None
                best_score, best = -np.inf, None
                for i, (feature, count) in enumerate(candidates):
                    scores = split_scores(binned[feature], count, leaf, 1 << level,
                                          weights, weighted_errors, self.l2)
                    border = int((scores + noise * perturbations[i]).argmax()) if noise else int(scores.argmax())
                    final = scores[border] + noise * rng.normal()
                    if final > best_score:
                        best_score, best = final, (feature, border)
                if best is None:
                    break
                feature, border = best
                leaf |= (binned[feature] > border).astype(np.intp) << level
                splits.append(best)
                leaf_numbers = np.arange(1 << len(splits))
                occupied = np.bincount(leaf, minlength=len(leaf_numbers)) > 0
                for index in range(len(splits)):
                    bit = 1 << index
                    if not np.any(occupied & occupied[leaf_numbers ^ bit]):
                        del splits[index]
                        leaf = (leaf & (bit - 1)) | ((leaf >> (index + 1)) << index)
                        break
                if len(splits) < level + 1:
                    break
            rng.advance(1)  # Seed for the library's per-fold approximation update.
            leaf_count = 1 << len(splits)
            counts = np.bincount(leaf, minlength=leaf_count)
            sums = np.column_stack([
                np.bincount(leaf, weights=column, minlength=leaf_count) for column in residual.T
            ])
            leaves = self.learning_rate * sums / (counts[:, None] + self.l2)
            tree = SymmetricTree(tuple((feature, float(self.borders[feature][border]))
                                       for feature, border in splits), leaves)
            residual -= leaves[leaf]
            trees.append(tree)
        self.trees = trees
        self.budget = budget
        self.training_budget = budget
        return self

    @classmethod
    def from_catboost_json(cls, path, n_features=None):
        """Import only numeric symmetric trees, without loading CatBoost at runtime."""
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        trees = []
        columns = {feature["feature_index"]: feature["flat_feature_index"]
                   for feature in model["features_info"]["float_features"]}
        if not columns or not model.get("oblivious_trees"):
            raise ValueError("Expected a numeric symmetric CatBoost model")
        result = cls()
        minimum_width = max(columns.values()) + 1
        result.n_features = minimum_width if n_features is None else n_features
        if result.n_features < minimum_width:
            raise ValueError("Input width is smaller than the exported feature schema")
        scale, bias = model["scale_and_bias"]
        result.scale, result.bias = float(scale), np.asarray(bias, dtype=np.float64)
        if result.bias.shape != (6,) or not np.isfinite(result.bias).all() or not np.isfinite(result.scale):
            raise ValueError("Expected a finite scale and six biases")
        for tree in model["oblivious_trees"]:
            splits = []
            for split in tree["splits"] or []:
                if split["split_type"] != "FloatFeature":
                    raise ValueError("Only numeric splits are supported")
                border = float(split["border"])
                if not math.isfinite(border):
                    raise ValueError("Expected finite split borders")
                splits.append((columns[split["float_feature_index"]], border))
            leaves = np.asarray(tree["leaf_values"], dtype=np.float64)
            if leaves.size != 6 * (1 << len(splits)) or not np.isfinite(leaves).all():
                raise ValueError("Expected six outputs per leaf")
            trees.append(SymmetricTree(tuple(splits), leaves.reshape(-1, 6)))
        result.trees, result.budget = trees, len(trees)
        result.training_budget = len(trees)
        return result

    def predict(self, x, budget=None):
        end = self.budget if budget is None else budget
        if type(end) is not int or not 1 <= end <= self.budget:
            raise ValueError("Prediction prefix must be within the fitted tree count")
        values = np.asarray(x, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.n_features or not np.isfinite(values).all():
            raise ValueError("Expected finite predictors with the fitted width")
        predicted = np.zeros((len(values), 6))
        for tree in self.trees[:end]:
            predicted += tree.predict(values)
        return self.scale * predicted + self.bias

    def snapshot(self, budget):
        result = super().snapshot(budget)
        result.trees = result.trees[:budget]
        return result

    def model_budget(self):
        return {"outputs": 6, "shared_tree_structure": True,
                "actual_trained_iterations": self.training_budget,
                "retained_trees": self.budget, "prediction_budget": self.budget}
