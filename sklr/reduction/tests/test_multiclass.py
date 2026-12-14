import itertools
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklr.reduction import MulticlassLabelRanker
from sklr.reduction._multiclass import (
    MAX_LABELS,
    _aggregate,
    _candidate_codes,
    _restriction_codes,
)
from sklr.utils._estimator_checks import parametrize_with_checks


def _expected_failed_checks(estimator):
    # The checks of sample weights build a target of classes 1 and 2 by hand,
    # without adapting it to the tags of the estimator, so it is not a valid
    # ranking
    return {
        "check_sample_weights_pandas_series": "Builds a target that is not a ranking",
        "check_sample_weights_not_an_array": "Builds a target that is not a ranking",
    }


@parametrize_with_checks(
    [
        MulticlassLabelRanker(),
        MulticlassLabelRanker(LogisticRegression(), subset_size=2),
    ],
    expected_failed_checks=_expected_failed_checks,
)
def test_estimators(estimator, check):
    check(estimator)


def _random_problem(n_samples, n_labels, *, random_state):
    """Draw complete rankings that depend on two features."""
    rng = np.random.RandomState(random_state)
    X = rng.normal(size=(n_samples, 2))
    scores = X @ rng.normal(size=(2, n_labels)) + rng.normal(size=(n_samples, n_labels))
    y = np.argsort(np.argsort(-scores, axis=1), axis=1) + 1
    return X, y


def _naive_order(ranking, labels):
    """Return the labels of a subset sorted by their positions in `ranking`."""
    return tuple(sorted(labels, key=lambda label: ranking[label]))


def _naive_restriction(ranking, labels):
    """Return the index of the order of the labels among the permutations.

    The order is given as the indices of the labels within the subset, and the
    permutations of those indices are enumerated in lexicographic order.
    """
    local = tuple(labels.index(label) for label in _naive_order(ranking, labels))
    return list(itertools.permutations(range(len(labels)))).index(local)


def _naive_aggregation(predicted, n_labels, subsets):
    """Equation (1) of [brinker_reduction_2019] by enumerating the rankings.

    `predicted` holds the predicted order of the labels of each subset. On ties, the
    ranking with the smallest position of the first label, then of the second one,
    and so on, is selected.
    """

    def loss(ranking):
        return sum(
            _naive_order(ranking, labels) != order
            for labels, order in zip(subsets, predicted)
        )

    rankings = itertools.permutations(range(1, n_labels + 1))
    _, best = min((loss(ranking), ranking) for ranking in rankings)
    return np.array(best)


def test_restriction_codes():
    """The code of a ranking is the index of the order of its labels."""
    for k in range(1, 6):
        rankings = np.array(list(itertools.permutations(range(1, k + 1))))
        expected = [_naive_restriction(row, list(range(k))) for row in rankings]
        assert_array_equal(_restriction_codes(rankings), expected)
        assert_array_equal(np.sort(_restriction_codes(rankings)), range(len(rankings)))


def test_restriction_codes_keep_the_order():
    """The restriction of a ranking only depends on the order of its labels."""
    y = np.array([[3, 9, 1], [30, 90, 10]])
    assert_array_equal(_restriction_codes(y), [_restriction_codes(y[:1])[0]] * 2)


class _SubsetSpy(ClassifierMixin, BaseEstimator):
    """Classifier that keeps its training data and predicts its first class."""

    def fit(self, X, y, sample_weight=None):
        self.X_, self.y_, self.sample_weight_ = X, y, sample_weight
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.classes_[0])


@pytest.mark.parametrize("subset_size", [2, 3, 4])
def test_subset_training_data(subset_size):
    """Each subset is fitted to the samples of positive weight and their orders."""
    n_labels = 4
    X, y = _random_problem(40, n_labels, random_state=0)
    sample_weight = np.random.RandomState(1).uniform(0.0, 2.0, size=40)
    sample_weight[:4] = 0.0
    ranker = MulticlassLabelRanker(_SubsetSpy(), subset_size=subset_size)
    ranker.fit(X, y, sample_weight)
    subsets = list(itertools.combinations(range(n_labels), subset_size))
    assert_array_equal(ranker.subsets_, subsets)
    assert len(ranker.estimators_) == math.comb(n_labels, subset_size)
    rows = sample_weight > 0
    for labels, estimator in zip(subsets, ranker.estimators_):
        targets = [_naive_restriction(row, list(labels)) for row in y[rows]]
        assert_allclose(estimator.X_, X[rows])
        assert_array_equal(estimator.y_, targets)
        assert_allclose(estimator.sample_weight_, sample_weight[rows])


def test_samples_without_sample_weight():
    """Without sample weights, the estimators are fitted to all the samples."""
    X, y = _random_problem(30, 3, random_state=0)
    ranker = MulticlassLabelRanker(_SubsetSpy(), subset_size=2).fit(X, y)
    for estimator in ranker.estimators_:
        assert estimator.sample_weight_ is None
        assert len(estimator.X_) == 30


@pytest.mark.parametrize("n_labels", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(5))
def test_aggregation_minimizes_the_loss(n_labels, seed):
    """The aggregation is the brute-force minimizer of equation (1)."""
    rng = np.random.RandomState(seed)
    for k in range(2, n_labels + 1):
        subsets = np.array(list(itertools.combinations(range(n_labels), k)))
        candidates, codes = _candidate_codes(subsets, n_labels)
        predicted = rng.randint(math.factorial(k), size=(20, len(subsets)))
        orders = [
            [
                tuple(labels[i] for i in perm)
                for labels, perm in zip(
                    subsets.tolist(),
                    [list(itertools.permutations(range(k)))[c] for c in sample],
                )
            ]
            for sample in predicted
        ]
        expected = [
            _naive_aggregation(sample, n_labels, subsets.tolist()) for sample in orders
        ]
        assert_array_equal(_aggregate(predicted, candidates, codes), expected)


@pytest.mark.parametrize("n_labels, subset_size", [(3, 2), (4, 2), (4, 3), (5, 3)])
def test_predict_aggregates_the_estimators(n_labels, subset_size):
    """The prediction aggregates the predictions of the fitted estimators."""
    X, y = _random_problem(60, n_labels, random_state=0)
    ranker = MulticlassLabelRanker(subset_size=subset_size, random_state=0)
    ranker.fit(X[:40], y[:40])
    permutations = list(itertools.permutations(range(subset_size)))
    expected = []
    for x in X[40:]:
        orders = [
            tuple(labels[i] for i in permutations[estimator.predict([x])[0]])
            for labels, estimator in zip(ranker.subsets_.tolist(), ranker.estimators_)
        ]
        expected.append(_naive_aggregation(orders, n_labels, ranker.subsets_.tolist()))
    assert_array_equal(ranker.predict(X[40:]), expected)


@pytest.mark.parametrize("n_labels", [2, 4, 5])
def test_all_labels_is_the_single_classifier(n_labels):
    """With a single subset, the prediction is the ranking of its classifier."""
    # Enough samples for the classes not to be most of them, or scikit-learn
    # warns that the target may be continuous
    X, y = _random_problem(420, n_labels, random_state=0)
    ranker = MulticlassLabelRanker(subset_size=n_labels, random_state=0)
    ranker.fit(X[:400], y[:400])
    (estimator,) = ranker.estimators_
    orders = list(itertools.permutations(range(n_labels)))
    expected = np.empty((20, n_labels), dtype=np.intp)
    for row, code in zip(expected, estimator.predict(X[400:])):
        row[list(orders[code])] = np.arange(1, n_labels + 1)
    assert_array_equal(ranker.predict(X[400:]), expected)


@pytest.mark.parametrize("seed", range(10))
def test_pairs_give_a_slater_optimal_ranking(seed):
    """With pairs, the prediction reverses the fewest predicted preferences."""
    n_labels = 5
    rng = np.random.RandomState(seed)
    subsets = np.array(list(itertools.combinations(range(n_labels), 2)))
    candidates, codes = _candidate_codes(subsets, n_labels)
    predicted = rng.randint(2, size=(1, len(subsets)))
    (ranking,) = _aggregate(predicted, candidates, codes)

    def reversed_pairs(ranking):
        # Code 0 means that the first label of the pair is ahead
        return sum(
            (ranking[i] < ranking[j]) != (code == 0)
            for (i, j), code in zip(subsets, predicted[0])
        )

    best = min(
        reversed_pairs(r) for r in itertools.permutations(range(1, n_labels + 1))
    )
    assert reversed_pairs(ranking) == best


def _restrictions(ranking, subsets):
    """Encode the restrictions of a ranking to each subset."""
    return np.array(
        [_restriction_codes(ranking[np.newaxis, labels])[0] for labels in subsets]
    )


@pytest.mark.parametrize("n_labels", [4, 5, 6])
@pytest.mark.parametrize("seed", range(5))
def test_error_correction(n_labels, seed):
    """Fewer wrong subsets than half of C(n - 2, k - 2) are corrected (Corollary 1)."""
    rng = np.random.RandomState(seed)
    for k in range(2, n_labels + 1):
        subsets = np.array(list(itertools.combinations(range(n_labels), k)))
        candidates, codes = _candidate_codes(subsets, n_labels)
        ranking = rng.permutation(n_labels) + 1
        predicted = _restrictions(ranking, subsets)
        n_errors = (math.comb(n_labels - 2, k - 2) - 1) // 2
        for subset in rng.choice(len(subsets), size=n_errors, replace=False):
            wrong = rng.randint(math.factorial(k) - 1)
            predicted[subset] = wrong + (wrong >= predicted[subset])
        assert_array_equal(
            _aggregate(predicted[np.newaxis], candidates, codes)[0], ranking
        )


@pytest.mark.parametrize("n_labels", [3, 4, 5, 6])
@pytest.mark.parametrize("seed", range(5))
def test_loss_bound(n_labels, seed):
    """The 0/1 loss is bounded by the losses of the subsets (proof of Theorem 1).

    For any ranking and any predictions of the subsets, the 0/1 loss of the
    aggregated ranking is at most 2 / C(n - 2, k - 2) times the sum of the 0/1
    losses of the subsets.
    """
    rng = np.random.RandomState(seed)
    for k in range(2, n_labels + 1):
        subsets = np.array(list(itertools.combinations(range(n_labels), k)))
        candidates, codes = _candidate_codes(subsets, n_labels)
        rankings = np.array([rng.permutation(n_labels) + 1 for _ in range(30)])
        predicted = np.array([_restrictions(r, subsets) for r in rankings])
        is_wrong = rng.rand(*predicted.shape) < 0.2
        predicted[is_wrong] = rng.randint(math.factorial(k), size=is_wrong.sum())
        aggregated = _aggregate(predicted, candidates, codes)
        for ranking, prediction, sample in zip(rankings, aggregated, predicted):
            subset_loss = np.sum(sample != _restrictions(ranking, subsets))
            loss = np.any(prediction != ranking)
            assert loss <= 2 * subset_loss / math.comb(n_labels - 2, k - 2)


def test_largest_number_of_labels():
    """Consistent predictions are aggregated into their ranking with 9 labels."""
    n_labels = MAX_LABELS
    rng = np.random.RandomState(0)
    subsets = np.array(list(itertools.combinations(range(n_labels), n_labels - 1)))
    candidates, codes = _candidate_codes(subsets, n_labels)
    rankings = np.array([rng.permutation(n_labels) + 1 for _ in range(25)])
    predicted = np.array([_restrictions(r, subsets) for r in rankings])
    assert_array_equal(_aggregate(predicted, candidates, codes), rankings)


def test_fit_predict_with_the_largest_number_of_labels():
    """A ranker fitted to rankings of 9 labels predicts complete rankings of them."""
    X, y = _random_problem(30, MAX_LABELS, random_state=0)
    ranker = MulticlassLabelRanker(subset_size=2, random_state=0)
    predicted = ranker.fit(X, y).predict(X[:3])
    assert_array_equal(
        np.sort(predicted, axis=1), np.tile(np.arange(1, MAX_LABELS + 1), (3, 1))
    )


def test_single_sample():
    """A single training ranking is predicted for every sample."""
    y = np.array([[2, 3, 1]])
    ranker = MulticlassLabelRanker(subset_size=2).fit([[0.0]], y)
    assert all(isinstance(e, DummyClassifier) for e in ranker.estimators_)
    assert_array_equal(ranker.predict([[0.0], [5.0]]), [[2, 3, 1], [2, 3, 1]])


def test_ties_give_the_smallest_positions_to_the_first_labels():
    """On ties, the first label gets the smallest position, then the second one."""
    # A cycle of the predicted pairwise preferences: 0 ahead of 1, 1 ahead of 2,
    # and 2 ahead of 0, which ties the three rankings that reverse one of them
    subsets = np.array([[0, 1], [0, 2], [1, 2]])
    candidates, codes = _candidate_codes(subsets, 3)
    predicted = np.array([[0, 1, 0]])
    assert_array_equal(_aggregate(predicted, candidates, codes), [[1, 2, 3]])


def test_subset_with_one_ranking():
    """A subset that all the rankings order in the same way predicts that order."""
    X = np.arange(6.0).reshape(-1, 1)
    y = np.array([[1, 2, 3], [1, 3, 2], [1, 2, 3], [1, 3, 2], [1, 2, 3], [1, 3, 2]])
    ranker = MulticlassLabelRanker(LogisticRegression(), subset_size=2).fit(X, y)
    assert isinstance(ranker.estimators_[0], DummyClassifier)
    assert isinstance(ranker.estimators_[1], DummyClassifier)
    assert isinstance(ranker.estimators_[2], LogisticRegression)
    assert_array_equal(ranker.predict(X)[:, 0], 1)


def test_incomplete_rankings():
    X = [[0], [1]]
    y = [[1, 2, np.nan], [2, 1, 3]]
    with pytest.raises(ValueError, match="Expected complete rankings"):
        MulticlassLabelRanker(subset_size=2).fit(X, y)


def test_rankings_with_ties():
    X = [[0], [1]]
    y = [[1, 1, 2], [2, 1, 3]]
    with pytest.raises(ValueError, match="ties"):
        MulticlassLabelRanker(subset_size=2).fit(X, y)


def test_subset_size_larger_than_the_labels():
    X, y = _random_problem(10, 3, random_state=0)
    with pytest.raises(ValueError, match=r"subset_size=4 must be at most .* 3"):
        MulticlassLabelRanker(subset_size=4).fit(X, y)


def test_too_many_labels():
    X, y = _random_problem(10, MAX_LABELS + 1, random_state=0)
    with pytest.raises(ValueError, match=rf"at most {MAX_LABELS} labels, .* got 10"):
        MulticlassLabelRanker(subset_size=2).fit(X, y)


def test_estimator_without_predict():
    X, y = _random_problem(10, 3, random_state=0)
    with pytest.raises(ValueError, match="estimator"):
        MulticlassLabelRanker(object()).fit(X, y)


def test_estimator_without_sample_weight():
    X, y = _random_problem(10, 3, random_state=0)
    ranker = MulticlassLabelRanker(KNeighborsClassifier(n_neighbors=1))
    with pytest.raises(ValueError, match="does not support sample weights"):
        ranker.fit(X, y, sample_weight=np.ones(10))


def test_integer_sample_weight_repeats_samples():
    """An integer weight is the same as repeating the sample."""
    X, y = _random_problem(40, 4, random_state=0)
    sample_weight = np.random.RandomState(1).randint(0, 3, size=40)
    ranker = MulticlassLabelRanker(random_state=0)
    weighted = clone(ranker).fit(X, y, sample_weight)
    repeated = clone(ranker).fit(
        np.repeat(X, sample_weight, axis=0), np.repeat(y, sample_weight, axis=0)
    )
    assert_array_equal(weighted.predict(X), repeated.predict(X))


def test_n_jobs_and_dtype():
    """Parallel fitting and float rankings give the same prediction."""
    X, y = _random_problem(50, 4, random_state=0)
    expected = MulticlassLabelRanker(random_state=0).fit(X, y).predict(X)
    ranker = MulticlassLabelRanker(n_jobs=2, random_state=0)
    ranker.fit(X, y.astype(np.float32))
    assert_array_equal(ranker.predict(X), expected)
    assert ranker.predict(X).dtype == np.intp


def test_random_state():
    """Each subset gets its own seed, which replaces that of the estimator."""
    X, y = _random_problem(50, 4, random_state=0)
    estimator = DecisionTreeClassifier(max_features=1, random_state=42)
    first = MulticlassLabelRanker(estimator, subset_size=2, random_state=0).fit(X, y)
    second = MulticlassLabelRanker(estimator, subset_size=2, random_state=0).fit(X, y)
    assert_array_equal(first.predict(X), second.predict(X))
    seeds = [est.random_state for est in first.estimators_]
    assert seeds == [est.random_state for est in second.estimators_]
    assert len(set(seeds)) == len(seeds)
    third = MulticlassLabelRanker(estimator, subset_size=2, random_state=1).fit(X, y)
    assert all(isinstance(seed, int) for seed in seeds)
    assert seeds != [est.random_state for est in third.estimators_]
    assert estimator.random_state == 42


def test_estimator_without_random_state():
    """An estimator without a random_state parameter is fitted as it is."""
    X, y = _random_problem(50, 4, random_state=0)
    estimator = KNeighborsClassifier(n_neighbors=3)
    ranker = MulticlassLabelRanker(estimator, random_state=0).fit(X, y)
    for fitted in ranker.estimators_:
        assert "random_state" not in fitted.get_params()
        assert fitted.get_params() == estimator.get_params()


@pytest.mark.parametrize("subset_size", [2, 3, 5])
def test_learns_rankings(subset_size):
    """Rankings given by a linear function of the features are learned."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(400, 2))
    y = np.argsort(np.argsort(-X @ rng.normal(size=(2, 5)), axis=1), axis=1) + 1
    ranker = MulticlassLabelRanker(LogisticRegression(), subset_size=subset_size)
    ranker.fit(X[:300], y[:300])
    assert ranker.score(X[300:], y[300:]) > 0.8
