"""Utilities for the tests of scikit-lr."""

import importlib
import inspect
import pkgutil
import re

import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

import sklr
from sklr.base import (
    LabelRankerMixin,
    PartialLabelRankerMixin,
    is_label_ranker,
    is_partial_label_ranker,
)
from sklr.utils._ranking import _validate_data


def public_modules(module=sklr):
    """Yield `module` and its public submodules, recursively."""
    yield module
    # Only a package has a __path__ in which to look for submodules
    path = getattr(module, "__path__", [])
    for module_info in pkgutil.iter_modules(path, f"{module.__name__}."):
        name = module_info.name.rpartition(".")[2]
        if not name.startswith("_") and name not in {"conftest", "tests"}:
            yield from public_modules(importlib.import_module(module_info.name))


def all_rankers():
    """Return the public label rankers and partial label rankers, sorted by name."""
    rankers = {
        obj
        for module in public_modules()
        for name, obj in inspect.getmembers(module, inspect.isclass)
        if not name.startswith("_")
        and obj.__module__.partition(".")[0] == "sklr"
        and issubclass(obj, BaseEstimator)
        and (is_label_ranker(obj()) or is_partial_label_ranker(obj()))
    }
    return sorted(rankers, key=lambda ranker: ranker.__name__)


def ranker_id(ranker):
    """Name a ranker in the identifier of a test, as the common checks do."""
    return re.sub(r"\s", "", str(ranker))


def _remove_labels(y, missing, rng):
    """Leave each label of `y` unranked with probability `missing`.

    The positions of the ranked labels of each ranking are made dense from one
    again.
    """
    y[rng.rand(*y.shape) < missing] = np.nan
    # Older versions of SciPy return integers when no label is left unranked
    return rankdata(y, method="dense", axis=1, nan_policy="omit").astype(np.float64)


def random_rankings(n_samples, n_labels, *, ties=False, missing=0.0, random_state=None):
    """Draw random rankings, with ties if `ties` is ``True``, possibly incomplete.

    Each label is unranked with probability `missing`. Without ties, the rankings
    are uniformly distributed, and with them, the positions of the labels are drawn
    independently before they are made dense.
    """
    rng = check_random_state(random_state)
    if ties:
        y = rng.randint(1, n_labels + 1, size=(n_samples, n_labels))
    else:
        y = np.argsort(rng.rand(n_samples, n_labels), axis=1).argsort(axis=1) + 1
    return _remove_labels(y.astype(np.float64), missing, rng)


def random_ranking_problem(
    n_samples,
    n_labels,
    *,
    n_features=2,
    ties=False,
    missing=0.0,
    random_state=None,
):
    """Draw samples and rankings that depend on their features, possibly incomplete.

    The labels are ranked by decreasing score, a linear function of the features
    plus noise. With ties, the scores are rounded, so that close labels are tied.
    Each label is unranked with probability `missing`. Returns ``(X, y)``.
    """
    rng = check_random_state(random_state)
    X = rng.normal(size=(n_samples, n_features))
    scores = X @ rng.normal(size=(n_features, n_labels))
    scores += rng.normal(size=(n_samples, n_labels))
    if ties:
        y = rankdata(-np.round(scores), method="dense", axis=1)
    else:
        y = rankdata(-scores, method="ordinal", axis=1)
    return X, _remove_labels(y.astype(np.float64), missing, rng)


def naive_kneighbors_weights(X_train, X_test, n_neighbors, weights):
    """Find and weigh the nearest neighbors of each query one by one.

    The neighbors are found by brute force with the Euclidean distance, and weighed
    as the docstrings of the nearest neighbors rankers describe. Returns, for each
    query, the indices of its neighbors and their weights.
    """
    neighbors = []
    for x in X_test:
        dist = [np.sqrt(np.sum((x - x_train) ** 2)) for x_train in X_train]
        indices = sorted(range(len(X_train)), key=dist.__getitem__)[:n_neighbors]
        dist = [dist[i] for i in indices]
        if weights == "uniform":
            neighbor_weights = [1.0] * len(dist)
        elif weights == "distance":
            neighbor_weights = [1 / d for d in dist]
        elif dist[-1] == dist[0]:
            neighbor_weights = [1.0] * len(dist)
        else:
            neighbor_weights = [(dist[-1] - d) / (dist[-1] - dist[0]) for d in dist]
        neighbors.append((indices, np.array(neighbor_weights)))
    return neighbors


class ClassifierSpy(ClassifierMixin, BaseEstimator):
    """Classifier that keeps its training data and predicts the prior of its classes.

    The prior is the frequency of each class in the training data, regardless of
    the sample weights.
    """

    def fit(self, X, y, sample_weight=None):
        self.X_, self.y_, self.sample_weight_ = X, y, sample_weight
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_prior_ = counts / counts.sum()
        return self

    def predict_proba(self, X):
        return np.tile(self.class_prior_, (len(X), 1))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _ConsensusRanker(BaseEstimator):
    """Predict for every sample the ranking of the labels by their mean position."""

    def fit(self, X, y):
        allow_ties = is_partial_label_ranker(self)
        X, y = _validate_data(self, X, y, allow_ties=allow_ties)
        # The mean position of a label is taken over the rankings that rank it,
        # and the labels that no ranking ranks go last
        is_ranked = ~np.isnan(y)
        n_ranked = is_ranked.sum(axis=0)
        positions = np.where(is_ranked, y, 0).sum(axis=0)
        mean_positions = np.full(y.shape[1], np.inf)
        np.divide(positions, n_ranked, out=mean_positions, where=n_ranked > 0)
        # The partial ranker ties the labels with the same mean position
        method = "dense" if allow_ties else "ordinal"
        self.ranking_ = rankdata(mean_positions, method=method).astype(np.intp)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return np.tile(self.ranking_, (X.shape[0], 1))


class ConsensusLabelRanker(LabelRankerMixin, _ConsensusRanker):
    """Label ranker that predicts the ranking of the labels by their mean position."""


class ConsensusPartialLabelRanker(PartialLabelRankerMixin, _ConsensusRanker):
    """Partial label ranker that predicts the bucket order of the mean positions."""
