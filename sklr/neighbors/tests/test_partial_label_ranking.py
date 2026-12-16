import dataclasses

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklr._aggregation.tests import _oracles
from sklr.dummy import DummyPartialLabelRanker
from sklr.metrics import get_scorer
from sklr.neighbors import KNeighborsPartialLabelRanker
from sklr.utils._estimator_checks import (
    _expected_failed_checks,
    parametrize_with_checks,
)
from sklr.utils._testing import (
    naive_kneighbors_weights,
    random_ranking_problem,
    random_rankings,
)

# The example of the docstring, with the partial rankings of four samples of one
# feature
X_EXAMPLE = [[0], [1], [2], [3]]
Y_EXAMPLE = [[1, 2, 2], [1, 1, 2], [1, 2, 3], [2, 1, 3]]


@parametrize_with_checks(
    [
        KNeighborsPartialLabelRanker(n_neighbors=2),
        KNeighborsPartialLabelRanker(n_neighbors=2, weights="dudani"),
        KNeighborsPartialLabelRanker(metric="precomputed"),
    ],
    expected_failed_checks=_expected_failed_checks,
)
def test_estimators(estimator, check):
    check(estimator)


def _check_predict_oracle(X_train, X_test, y, n_neighbors, weights):
    """Check the predictions of a ranker against the naive implementations."""
    ranker = KNeighborsPartialLabelRanker(n_neighbors, weights=weights)
    y_pred = ranker.fit(X_train, y).predict(X_test)

    neighbors = naive_kneighbors_weights(X_train, X_test, n_neighbors, weights)
    for ranking, (ind, w) in zip(y_pred, neighbors, strict=True):
        assert_array_equal(ranking, _oracles.aggregate_rankings(y[ind], w))


@pytest.mark.parametrize("weights", ["uniform", "distance", "dudani"])
@pytest.mark.parametrize("missing", [0, 0.3])
def test_predict_oracle(weights, missing):
    """Check the predictions against brute-force neighbors and the exact consensus.

    The consensus of each query is found by the implementation of the Bucket Pivot
    Algorithm in exact arithmetic.
    """
    rng = np.random.RandomState(0)
    n_neighbors, n_labels = 7, 5
    X_train = rng.rand(40, 3)
    X_test = rng.rand(15, 3)
    y = random_rankings(
        len(X_train), n_labels, ties=True, missing=missing, random_state=rng
    )

    _check_predict_oracle(X_train, X_test, y, n_neighbors, weights)


@pytest.mark.parametrize("weights", ["uniform", "distance", "dudani"])
def test_predict_oracle_tied_distances(weights):
    """Check the predictions when all the neighbors are at the same distance."""
    X_train = [[1, 0], [-1, 0], [0, 1], [0, -1], [5, 5]]
    y = random_rankings(len(X_train), 4, ties=True, random_state=0)
    _check_predict_oracle(np.array(X_train), [[0, 0]], y, 4, weights)


@pytest.mark.parametrize(
    "weights, expected",
    [
        # The neighbors of the first query rank the first label ahead of the second
        # one in two rankings and tie them in the other, so the entry of the pair
        # order matrix is 5/6, above 3/4. Those of the second query rank them in
        # both orders and tie them once, an entry of 1/2
        ("uniform", [[1, 2, 3], [1, 1, 2]]),
        # The Dudani weights are 1, 0.2 and 0 for the first query, which make the
        # entry 0.7/1.2, below 3/4
        ("dudani", [[1, 1, 2], [1, 1, 2]]),
    ],
)
def test_predict_examples(weights, expected):
    """Check the predictions of small examples computed by hand."""
    ranker = KNeighborsPartialLabelRanker(n_neighbors=3, weights=weights)
    y_pred = ranker.fit(X_EXAMPLE, Y_EXAMPLE).predict([[0.9], [2.2]])
    assert_array_equal(y_pred, expected)
    assert y_pred.dtype == np.intp


@pytest.mark.parametrize(
    "y, expected",
    [
        # A complete ranking, with or without ties, is predicted as it is
        ([2, 1, 2], [2, 1, 2]),
        ([3, 1, 2], [3, 1, 2]),
        # The labels that the ranking does not rank are tied in a last bucket
        ([1, np.nan, 2], [1, 3, 2]),
        ([np.nan, 1, np.nan], [1, 1, 1]),
        ([np.nan, np.nan, np.nan], [1, 1, 1]),
    ],
)
def test_one_neighbor(y, expected):
    """Check that a single training sample predicts its own bucket order."""
    ranker = KNeighborsPartialLabelRanker(1).fit([[0]], [y])
    assert_array_equal(ranker.predict([[0], [5]]), [expected] * 2)


@pytest.mark.parametrize("weights", ["uniform", "distance", "dudani"])
# A ranking without ties is a partial ranking too
@pytest.mark.parametrize("ranking", [[2, 1, 3, 2, 1], [3, 1, 2, 5, 4]])
def test_predict_same_bucket_order(weights, ranking):
    """Check that the bucket order of neighbors that agree is predicted."""
    rng = np.random.RandomState(0)
    X = rng.rand(10, 2)
    y = np.tile(ranking, (len(X), 1))
    ranker = KNeighborsPartialLabelRanker(4, weights=weights).fit(X, y)
    assert_array_equal(ranker.predict(rng.rand(5, 2)), y[:5])


def test_predict_zero_weights():
    """Check the predictions when the neighbors of positive weight rank no label.

    With the Dudani weights, the farthest neighbor gets a zero weight, so if the
    nearest one ranks no label, all the labels tie. A callable that gives zero
    weights to all the neighbors falls back on equal weights.
    """
    X = [[0], [1]]
    y = [[np.nan, np.nan, np.nan], [3, 1, 2]]
    ranker = KNeighborsPartialLabelRanker(2, weights="dudani").fit(X, y)
    assert_array_equal(ranker.predict([[0]]), [[1, 1, 1]])
    ranker.set_params(weights=np.zeros_like)
    assert_array_equal(ranker.predict([[0]]), [[3, 1, 2]])


def test_predict_unhashable_callable():
    """Check that the weights may be given by a callable that cannot be hashed."""

    # A dataclass that compares by value cannot be hashed
    @dataclasses.dataclass
    class InverseDistance:
        """Weigh the neighbors by the inverse of their distances."""

        def __call__(self, dist):
            return 1 / dist

    rng = np.random.RandomState(0)
    X = rng.rand(20, 2)
    y = random_rankings(len(X), 4, ties=True, missing=0.2, random_state=rng)
    X_test = rng.rand(5, 2)
    ranker = KNeighborsPartialLabelRanker(5, weights="distance").fit(X, y)
    expected = ranker.predict(X_test)
    ranker.set_params(weights=InverseDistance())
    assert_array_equal(ranker.predict(X_test), expected)


def test_predict_no_ranked_pairs():
    """Check that all the labels tie without ranked pairs in the neighbors."""
    X = [[0], [1], [5]]
    y = [[1, np.nan, np.nan], [np.nan, np.nan, 1], [3, 2, 1]]
    ranker = KNeighborsPartialLabelRanker(2).fit(X, y)
    assert_array_equal(ranker.predict([[0]]), [[1, 1, 1]])


@pytest.mark.parametrize("weights", ["uniform", "dudani"])
@pytest.mark.parametrize("n_jobs", [2, -1])
def test_n_jobs(weights, n_jobs):
    """Check that the predictions do not depend on the number of jobs."""
    rng = np.random.RandomState(0)
    X = rng.rand(60, 4)
    y = random_rankings(len(X), 5, ties=True, missing=0.3, random_state=rng)
    ranker = KNeighborsPartialLabelRanker(10, weights=weights)
    expected = ranker.fit(X, y).predict(X)
    ranker.set_params(n_jobs=n_jobs)
    assert_array_equal(ranker.fit(X, y).predict(X), expected)


def test_predict_invariances():
    """Check that the predictions ignore the order of the samples and their scale.

    The training samples are at different distances from each query, and the
    weights are scaled by a callable.
    """
    rng = np.random.RandomState(0)
    X = rng.rand(30, 2)
    y = random_rankings(len(X), 4, ties=True, missing=0.2, random_state=rng)
    X_test = rng.rand(10, 2)
    ranker = KNeighborsPartialLabelRanker(5, weights="dudani")
    y_pred = ranker.fit(X, y).predict(X_test)

    permutation = rng.permutation(len(X))
    assert_array_equal(
        ranker.fit(X[permutation], y[permutation]).predict(X_test), y_pred
    )
    ranker.set_params(weights=lambda dist: 1 / dist)
    expected = ranker.predict(X_test)
    ranker.set_params(weights=lambda dist: 1000 / dist)
    assert_array_equal(ranker.predict(X_test), expected)


def test_predict_none():
    """Check that without queries each sample is predicted from the others."""
    rng = np.random.RandomState(0)
    X = rng.rand(20, 2)
    y = random_rankings(len(X), 3, ties=True, missing=0.2, random_state=rng)
    y_pred = KNeighborsPartialLabelRanker(4).fit(X, y).predict(None)
    for i in range(len(X)):
        others = np.delete(np.arange(len(X)), i)
        ranker = KNeighborsPartialLabelRanker(4).fit(X[others], y[others])
        assert_array_equal(y_pred[i], ranker.predict(X[[i]])[0])


def test_precomputed():
    """Check that precomputed distances give the predictions of the features."""
    rng = np.random.RandomState(0)
    X = rng.rand(20, 3)
    X_test = rng.rand(5, 3)
    y = random_rankings(len(X), 4, ties=True, missing=0.2, random_state=rng)
    ranker = KNeighborsPartialLabelRanker(5, weights="dudani")
    expected = ranker.fit(X, y).predict(X_test)

    dist = np.sqrt(((X[:, np.newaxis] - X) ** 2).sum(axis=2))
    dist_test = np.sqrt(((X_test[:, np.newaxis] - X) ** 2).sum(axis=2))
    ranker.set_params(metric="precomputed")
    assert_array_equal(ranker.fit(dist, y).predict(dist_test), expected)


def test_dtypes():
    """Check that integer and float rankings give the same predictions."""
    y_int = np.array(Y_EXAMPLE)
    y_float = y_int.astype(np.float64)
    ranker = KNeighborsPartialLabelRanker(3)
    assert_array_equal(
        ranker.fit(X_EXAMPLE, y_int).predict(X_EXAMPLE),
        ranker.fit(X_EXAMPLE, y_float).predict(X_EXAMPLE),
    )


def test_learns_rankings():
    """Check that the bucket orders of a linear model of the features are learned."""
    X, y = random_ranking_problem(400, 5, ties=True, random_state=0)
    ranker = KNeighborsPartialLabelRanker(10).fit(X[:300], y[:300])
    baseline = DummyPartialLabelRanker().fit(X[:300], y[:300])
    # The neighbors score about 0.2 better than the consensus of all the rankings,
    # which ignores the features, so half of that leaves room for other seeds
    assert ranker.score(X[300:], y[300:]) > baseline.score(X[300:], y[300:]) + 0.1


def test_predict_too_many_neighbors():
    """Check that more neighbors than training samples are rejected."""
    ranker = KNeighborsPartialLabelRanker(5).fit(X_EXAMPLE, Y_EXAMPLE)
    err_msg = "Expected n_neighbors <= n_samples_fit, but n_neighbors = 5"
    with pytest.raises(ValueError, match=err_msg):
        ranker.predict(X_EXAMPLE)


def test_model_selection():
    """Check the tuning of the neighbors in a pipeline with a scorer of scikit-lr."""
    rng = np.random.RandomState(0)
    X = rng.rand(40, 3)
    y = random_rankings(len(X), 4, ties=True, random_state=rng)
    pipeline = make_pipeline(StandardScaler(), KNeighborsPartialLabelRanker())
    search = GridSearchCV(
        pipeline,
        {"kneighborspartiallabelranker__n_neighbors": [3, 5]},
        scoring=get_scorer("tau_x"),
        cv=3,
    )
    search.fit(X, y)
    assert search.best_params_["kneighborspartiallabelranker__n_neighbors"] in {3, 5}
    assert -1 <= search.score(X, y) <= 1
