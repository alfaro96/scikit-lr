import re

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklr._distributions.tests import _oracles
from sklr.dummy import DummyLabelRanker
from sklr.metrics import get_scorer
from sklr.neighbors import KNeighborsLabelRanker
from sklr.neighbors._base import _dudani_weights
from sklr.utils._estimator_checks import (
    _expected_failed_checks,
    parametrize_with_checks,
)
from sklr.utils._testing import (
    naive_kneighbors_weights,
    random_ranking_problem,
    random_rankings,
)

MODELS = ["mallows", "plackett_luce"]

# The example of the docstring, with the rankings of four samples of one feature
X_EXAMPLE = [[0], [1], [2], [3]]
Y_EXAMPLE = [[1, 2, 3], [2, 1, 3], [1, 2, 3], [3, 1, 2]]


@parametrize_with_checks(
    [
        KNeighborsLabelRanker(n_neighbors=2),
        KNeighborsLabelRanker(n_neighbors=2, model="plackett_luce", weights="dudani"),
        KNeighborsLabelRanker(metric="precomputed"),
    ],
    expected_failed_checks=_expected_failed_checks,
)
def test_estimators(estimator, check):
    check(estimator)


def _check_predict_oracle(X_train, X_test, y, n_neighbors, model, weights):
    """Check the predictions of a ranker against the naive implementations.

    With the Mallows model, the weight of each neighbor is multiplied by the
    fraction of labels that it ranks, or replaced by that fraction if no neighbor
    is left with a positive weight, as the docstring describes.
    """
    ranker = KNeighborsLabelRanker(n_neighbors, model=model, weights=weights)
    y_pred = ranker.fit(X_train, y).predict(X_test)

    neighbors = naive_kneighbors_weights(X_train, X_test, n_neighbors, weights)
    for ranking, (ind, w) in zip(y_pred, neighbors, strict=True):
        y_neigh = y[ind]
        if model == "mallows":
            completeness = np.mean(~np.isnan(y_neigh), axis=1)
            w = w * completeness
            if not np.any(w > 0):
                w = completeness
            expected, _ = _oracles.estimate_center(y_neigh, w)
        else:
            parameters, _, _ = _oracles.estimate_parameters(
                y_neigh, w, tol=1e-6, max_iter=1000
            )
            expected = rankdata(-parameters, method="ordinal")
        assert_array_equal(ranking, expected)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("weights", ["uniform", "distance", "dudani"])
@pytest.mark.parametrize("missing", [0, 0.4])
# The estimation of the Plackett-Luce model may not converge when the rankings of
# the neighbors agree, but the oracle runs the same iterations
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_predict_oracle(model, weights, missing):
    """Check the predictions against brute-force neighbors and naive models."""
    rng = np.random.RandomState(0)
    n_neighbors, n_labels = 7, 4
    X_train = rng.rand(40, 3)
    X_test = rng.rand(15, 3)
    y = random_rankings(len(X_train), n_labels, missing=missing, random_state=rng)

    _check_predict_oracle(X_train, X_test, y, n_neighbors, model, weights)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("weights", ["uniform", "distance", "dudani"])
def test_predict_oracle_degenerate(model, weights):
    """Check the predictions of neighbors at equal distances or without rankings."""
    # Each query has its four neighbors in a group far from the others, all of
    # them at the same distance for the first query. Only the nearest neighbor of
    # the second query has a positive Dudani weight, and it ranks no label, so the
    # Mallows model falls back on the fraction of ranked labels, which predicts
    # [1, 2, 3] where equal weights would predict [1, 3, 2]. With the Plackett-Luce
    # model and the Dudani weights, no ranked label weighs, which its naive
    # estimation does not support, and test_predict_zero_weights checks that case
    X_train = [[1, 0], [-1, 0], [0, 1], [0, -1]]
    X_train += [[21, 0], [23, 0], [20, 3], [20, -3]]
    X_test = [[0, 0], [20, 0]]
    if model == "plackett_luce" and weights == "dudani":
        X_test = X_test[:1]
    y = random_rankings(4, 3, random_state=0)
    y = np.vstack([y, [[np.nan] * 3, [1, 2, 3], [1, 2, np.nan], [1, 2, np.nan]]])
    _check_predict_oracle(np.array(X_train), X_test, y, 4, model, weights)


@pytest.mark.parametrize(
    "model, weights, expected",
    [
        # The Borda totals are 8, 7 and 3 for the first query and 6, 8 and 4 for
        # the second one
        ("mallows", "uniform", [[1, 2, 3], [2, 1, 3]]),
        # The Dudani weights are 1, 0.2 and 0 for the first query, giving the votes
        # 2.6, 3.4 and 1.2, and 1, 0.4 and 0 for the second one, giving 3.4, 3.2
        # and 1.8
        ("mallows", "dudani", [[2, 1, 3], [1, 2, 3]]),
        # The third label is never ranked above another one by the neighbors of
        # the first query, so its parameter is zero
        ("plackett_luce", "uniform", [[1, 2, 3], [2, 1, 3]]),
    ],
)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_predict_examples(model, weights, expected):
    """Check the predictions of small examples computed by hand."""
    ranker = KNeighborsLabelRanker(n_neighbors=3, model=model, weights=weights)
    y_pred = ranker.fit(X_EXAMPLE, Y_EXAMPLE).predict([[1.1], [2.2]])
    assert_array_equal(y_pred, expected)
    assert y_pred.dtype == np.intp


@pytest.mark.parametrize(
    "dist, expected",
    [
        ([[0.1, 0.9, 1.1]], [[1, 0.2, 0]]),
        # Neighbors at the same distance, or a single one, all get one
        ([[0.5, 0.5, 0.5]], [[1, 1, 1]]),
        ([[0.3]], [[1]]),
    ],
)
def test_dudani_weights(dist, expected):
    """Check the Dudani weights of small examples computed by hand."""
    assert_allclose(_dudani_weights(np.array(dist)), expected)


@pytest.mark.parametrize("model", MODELS)
def test_predict_zero_weights(model):
    """Check the prediction when the only neighbor of positive weight ranks no label.

    With the Dudani weights, the farthest neighbor gets a zero weight and the
    nearest one ranks no label, so the Mallows model falls back on the fraction of
    ranked labels and predicts the ranking of the farthest neighbor. The
    Plackett-Luce model does not use that fraction, so the nearest neighbor gets a
    positive weight and the uninformative ranking predicts the identity.
    """
    X = [[0], [1]]
    y = [[np.nan, np.nan, np.nan], [3, 2, 1]]
    ranker = KNeighborsLabelRanker(2, model=model, weights="dudani").fit(X, y)
    expected = [3, 2, 1] if model == "mallows" else [1, 2, 3]
    assert_array_equal(ranker.predict([[0]]), [expected])


@pytest.mark.parametrize("model", MODELS)
def test_predict_zero_weights_callable(model):
    """Check that a callable that gives zero weights falls back on equal weights.

    The Mallows model falls back on the fraction of ranked labels instead.
    """
    X = [[0], [1], [2]]
    y = [[1, 2, 3], [3, 2, 1], [np.nan, 1, 2]]
    expected = KNeighborsLabelRanker(3, model=model).fit(X, y).predict([[0]])
    ranker = KNeighborsLabelRanker(3, model=model, weights=np.zeros_like)
    assert_array_equal(ranker.fit(X, y).predict([[0]]), expected)


@pytest.mark.parametrize("model", MODELS)
def test_predict_no_ranked_labels(model):
    """Check that the identity is predicted without ranked labels in the neighbors."""
    X = [[0], [1], [5]]
    y = [[np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan], [3, 2, 1]]
    ranker = KNeighborsLabelRanker(2, model=model, weights="dudani").fit(X, y)
    assert_array_equal(ranker.predict([[0]]), [[1, 2, 3]])


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("weights", ["uniform", "dudani"])
@pytest.mark.parametrize("n_jobs", [2, -1])
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_n_jobs(model, weights, n_jobs):
    """Check that the predictions do not depend on the number of jobs."""
    rng = np.random.RandomState(0)
    X = rng.rand(60, 4)
    y = random_rankings(len(X), 5, missing=0.3, random_state=rng)
    ranker = KNeighborsLabelRanker(10, model=model, weights=weights)
    expected = ranker.fit(X, y).predict(X)
    ranker.set_params(n_jobs=n_jobs)
    assert_array_equal(ranker.fit(X, y).predict(X), expected)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_predict_invariances(model):
    """Check that the predictions ignore the order of the samples and of the labels.

    The training samples are at different distances from each query. Reversing
    the labels would change how exact ties are broken, but the Dudani weights of
    these random samples leave none.
    """
    rng = np.random.RandomState(0)
    X = rng.rand(30, 2)
    y = random_rankings(len(X), 4, missing=0.2, random_state=rng)
    X_test = rng.rand(10, 2)
    ranker = KNeighborsLabelRanker(5, model=model, weights="dudani")
    y_pred = ranker.fit(X, y).predict(X_test)

    permutation = rng.permutation(len(X))
    assert_array_equal(
        ranker.fit(X[permutation], y[permutation]).predict(X_test), y_pred
    )
    labels = np.arange(y.shape[1])[::-1]
    y_pred_reversed = ranker.fit(X, y[:, labels]).predict(X_test)
    assert_array_equal(y_pred_reversed, y_pred[:, labels])


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_predict_none(model):
    """Check that without queries each sample is predicted from the others."""
    rng = np.random.RandomState(0)
    X = rng.rand(20, 2)
    y = random_rankings(len(X), 3, random_state=rng)
    y_pred = KNeighborsLabelRanker(4, model=model).fit(X, y).predict(None)
    for i in range(len(X)):
        others = np.delete(np.arange(len(X)), i)
        ranker = KNeighborsLabelRanker(4, model=model).fit(X[others], y[others])
        assert_array_equal(y_pred[i], ranker.predict(X[[i]])[0])


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_precomputed(model):
    """Check that precomputed distances give the predictions of the features."""
    rng = np.random.RandomState(0)
    X = rng.rand(20, 3)
    X_test = rng.rand(5, 3)
    y = random_rankings(len(X), 4, missing=0.2, random_state=rng)
    ranker = KNeighborsLabelRanker(5, model=model, weights="dudani")
    expected = ranker.fit(X, y).predict(X_test)

    dist = np.sqrt(((X[:, np.newaxis] - X) ** 2).sum(axis=2))
    dist_test = np.sqrt(((X_test[:, np.newaxis] - X) ** 2).sum(axis=2))
    ranker.set_params(metric="precomputed")
    assert_array_equal(ranker.fit(dist, y).predict(dist_test), expected)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_dtypes(model):
    """Check that integer and float rankings give the same predictions."""
    y_int = np.array(Y_EXAMPLE)
    y_float = y_int.astype(np.float64)
    ranker = KNeighborsLabelRanker(3, model=model)
    assert_array_equal(
        ranker.fit(X_EXAMPLE, y_int).predict(X_EXAMPLE),
        ranker.fit(X_EXAMPLE, y_float).predict(X_EXAMPLE),
    )


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_one_neighbor(model):
    """Check that a single neighbor predicts its own ranking.

    A single training sample is the neighbor of every query, also with two labels.
    """
    ranker = KNeighborsLabelRanker(1, model=model)
    assert_array_equal(ranker.fit(X_EXAMPLE, Y_EXAMPLE).predict(X_EXAMPLE), Y_EXAMPLE)
    assert_array_equal(ranker.fit([[0]], [[2, 1]]).predict([[0], [5]]), [[2, 1]] * 2)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_learns_rankings(model):
    """Check that the rankings of a linear model of the features are learned."""
    X, y = random_ranking_problem(400, 5, random_state=0)
    ranker = KNeighborsLabelRanker(10, model=model).fit(X[:300], y[:300])
    baseline = DummyLabelRanker(model=model).fit(X[:300], y[:300])
    # The neighbors score about 0.4 better than the consensus of all the rankings,
    # which ignores the features, so half of that leaves room for other seeds
    assert ranker.score(X[300:], y[300:]) > baseline.score(X[300:], y[300:]) + 0.2


def test_rankings_with_ties():
    """Check that rankings with ties are rejected."""
    err_msg = "Expected rankings without ties in y, got y[0] = [1 1 2]."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        KNeighborsLabelRanker(2).fit(X_EXAMPLE, [[1, 1, 2]] * 4)


def test_predict_too_many_neighbors():
    """Check that more neighbors than training samples are rejected."""
    ranker = KNeighborsLabelRanker(5).fit(X_EXAMPLE, Y_EXAMPLE)
    err_msg = "Expected n_neighbors <= n_samples_fit, but n_neighbors = 5"
    with pytest.raises(ValueError, match=err_msg):
        ranker.predict(X_EXAMPLE)


def test_plackett_luce_convergence_warning():
    """Check the warning when the Plackett-Luce model does not converge.

    When the rankings of the neighbors agree, the maximum likelihood estimate of
    the Plackett-Luce model does not exist, but the prediction is their ranking.
    More iterations let the estimation converge.
    """
    X = np.zeros((10, 1))
    y = np.tile(np.arange(1, 11), (10, 1))
    ranker = KNeighborsLabelRanker(10, model="plackett_luce").fit(X, y)
    with pytest.warns(
        ConvergenceWarning,
        match="The parameter vector of the Plackett-Luce model did not converge",
    ):
        y_pred = ranker.predict([[0]])
    assert_array_equal(y_pred, y[:1])
    assert_array_equal(ranker.set_params(max_iter=5000).predict([[0]]), y[:1])


def test_mallows_max_iter():
    """Check the warning when the center of the Mallows model does not converge.

    The incomplete rankings make the center change between iterations, and one
    iteration is not enough to see that it no longer changes.
    """
    rng = np.random.RandomState(0)
    X = rng.rand(30, 2)
    y = random_rankings(len(X), 6, missing=0.5, random_state=rng)
    ranker = KNeighborsLabelRanker(10, max_iter=1).fit(X, y)
    with pytest.warns(ConvergenceWarning, match="The center ranking did not converge"):
        ranker.predict(X)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_model_selection(model):
    """Check the tuning of the neighbors in a pipeline with a scorer of scikit-lr."""
    rng = np.random.RandomState(0)
    X = rng.rand(40, 3)
    y = random_rankings(len(X), 4, random_state=rng)
    pipeline = make_pipeline(StandardScaler(), KNeighborsLabelRanker(model=model))
    search = GridSearchCV(
        pipeline,
        {"kneighborslabelranker__n_neighbors": [3, 5]},
        scoring=get_scorer("kendall_tau"),
        cv=3,
    )
    search.fit(X, y)
    assert search.best_params_["kneighborslabelranker__n_neighbors"] in {3, 5}
    assert -1 <= search.score(X, y) <= 1
