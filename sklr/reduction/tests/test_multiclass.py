import itertools
import math
import re

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import FitFailedWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklr.dummy import DummyLabelRanker
from sklr.reduction import MulticlassLabelRanker
from sklr.reduction._multiclass import (
    MAX_LABELS,
    _aggregate,
    _candidate_codes,
    _restriction_codes,
)
from sklr.utils._estimator_checks import (
    _expected_failed_checks,
    parametrize_with_checks,
)
from sklr.utils._testing import ClassifierSpy, random_ranking_problem


@parametrize_with_checks(
    [
        MulticlassLabelRanker(),
        MulticlassLabelRanker(LogisticRegression(), subset_size=2),
    ],
    expected_failed_checks=_expected_failed_checks,
)
def test_estimators(estimator, check):
    check(estimator)


def _naive_order(ranking, labels):
    """Return the labels of a subset sorted by their positions in `ranking`."""
    return tuple(sorted(labels, key=lambda label: ranking[label]))


def _naive_restriction_code(ranking, labels):
    """Return the index of the order of the labels among the permutations.

    The order is given as the indices of the labels within the subset, and the
    permutations of those indices are enumerated in lexicographic order.
    """
    local = tuple(labels.index(label) for label in _naive_order(ranking, labels))
    return list(itertools.permutations(range(len(labels)))).index(local)


def _naive_aggregate(predicted, n_labels, subsets):
    """Compute equation (1) of [brinker_reduction_2019] by enumerating the rankings.

    `predicted` holds the predicted order of the labels of each subset. On ties, the
    ranking with the smallest position of the first label, then of the second one,
    and so on, is selected.
    """

    def loss(ranking):
        """Count the subsets whose predicted order `ranking` does not keep."""
        return sum(
            _naive_order(ranking, labels) != order
            for labels, order in zip(subsets, predicted)
        )

    rankings = itertools.permutations(range(1, n_labels + 1))
    _, best = min((loss(ranking), ranking) for ranking in rankings)
    return np.array(best)


def test_restriction_codes():
    """Check that the code of a ranking is the index of the order of its labels."""
    for k in range(1, 6):
        rankings = np.array(list(itertools.permutations(range(1, k + 1))))
        expected = [_naive_restriction_code(row, list(range(k))) for row in rankings]
        assert_array_equal(_restriction_codes(rankings), expected)
        assert_array_equal(np.sort(_restriction_codes(rankings)), range(len(rankings)))


def test_restriction_codes_keep_the_order():
    """Check that the restriction of a ranking only depends on the order of labels."""
    y = np.array([[3, 9, 1], [30, 90, 10]])
    assert_array_equal(_restriction_codes(y), [_restriction_codes(y[:1])[0]] * 2)


@pytest.mark.parametrize("subset_size", [2, 3, 4])
def test_subset_training_data(subset_size):
    """Check that each subset is fitted to the samples of positive weight."""
    n_labels = 4
    X, y = random_ranking_problem(40, n_labels, random_state=0)
    sample_weight = np.random.RandomState(1).uniform(0.0, 2.0, size=40)
    sample_weight[:4] = 0.0
    ranker = MulticlassLabelRanker(ClassifierSpy(), subset_size=subset_size)
    ranker.fit(X, y, sample_weight)
    subsets = list(itertools.combinations(range(n_labels), subset_size))
    assert_array_equal(ranker.subsets_, subsets)
    assert len(ranker.estimators_) == math.comb(n_labels, subset_size)
    rows = sample_weight > 0
    for labels, estimator in zip(subsets, ranker.estimators_):
        targets = [_naive_restriction_code(row, list(labels)) for row in y[rows]]
        assert_array_equal(estimator.X_, X[rows])
        assert_array_equal(estimator.y_, targets)
        assert_array_equal(estimator.sample_weight_, sample_weight[rows])


def test_samples_without_sample_weight():
    """Check that, without sample weights, the estimators get all the samples."""
    X, y = random_ranking_problem(30, 3, random_state=0)
    ranker = MulticlassLabelRanker(ClassifierSpy(), subset_size=2).fit(X, y)
    for estimator in ranker.estimators_:
        assert estimator.sample_weight_ is None
        assert len(estimator.X_) == 30


@pytest.mark.parametrize("n_labels", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(5))
def test_aggregate_oracle(n_labels, seed):
    """Check that the aggregation is the brute-force minimizer of equation (1)."""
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
            _naive_aggregate(sample, n_labels, subsets.tolist()) for sample in orders
        ]
        assert_array_equal(_aggregate(predicted, candidates, codes), expected)


@pytest.mark.parametrize("n_labels, subset_size", [(3, 2), (4, 2), (4, 3), (5, 3)])
def test_predict_oracle(n_labels, subset_size):
    """Check that the prediction aggregates the predictions of the estimators."""
    X, y = random_ranking_problem(60, n_labels, random_state=0)
    ranker = MulticlassLabelRanker(subset_size=subset_size, random_state=0)
    ranker.fit(X[:40], y[:40])
    permutations = list(itertools.permutations(range(subset_size)))
    expected = []
    for x in X[40:]:
        orders = [
            tuple(labels[i] for i in permutations[estimator.predict([x])[0]])
            for labels, estimator in zip(ranker.subsets_.tolist(), ranker.estimators_)
        ]
        expected.append(_naive_aggregate(orders, n_labels, ranker.subsets_.tolist()))
    assert_array_equal(ranker.predict(X[40:]), expected)


@pytest.mark.parametrize("n_labels", [2, 4, 5])
def test_all_labels_is_the_single_classifier(n_labels):
    """Check that, with a single subset, the ranking of its classifier is predicted."""
    # Enough samples for the classes not to be most of them, or scikit-learn
    # warns that the target may be continuous
    X, y = random_ranking_problem(420, n_labels, random_state=0)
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
    """Check that, with pairs, the fewest predicted preferences are reversed."""
    n_labels = 5
    rng = np.random.RandomState(seed)
    subsets = np.array(list(itertools.combinations(range(n_labels), 2)))
    candidates, codes = _candidate_codes(subsets, n_labels)
    predicted = rng.randint(2, size=(1, len(subsets)))
    (ranking,) = _aggregate(predicted, candidates, codes)

    def reversed_pairs(ranking):
        """Count the predicted preferences that `ranking` reverses."""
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
    """Check that fewer wrong subsets than half of C(n - 2, k - 2) are corrected.

    It is Corollary 1 of [brinker_reduction_2019].
    """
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
    """Check that the 0/1 loss is bounded by those of the subsets (Theorem 1).

    For any ranking and any predictions of the subsets, the 0/1 loss of the
    aggregated ranking is at most 2 / C(n - 2, k - 2) times the sum of the 0/1
    losses of the subsets, as the proof of Theorem 1 of [brinker_reduction_2019]
    shows.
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
    """Check that consistent predictions of 9 labels are aggregated into a ranking."""
    n_labels = MAX_LABELS
    rng = np.random.RandomState(0)
    subsets = np.array(list(itertools.combinations(range(n_labels), n_labels - 1)))
    candidates, codes = _candidate_codes(subsets, n_labels)
    rankings = np.array([rng.permutation(n_labels) + 1 for _ in range(25)])
    predicted = np.array([_restrictions(r, subsets) for r in rankings])
    assert_array_equal(_aggregate(predicted, candidates, codes), rankings)


def test_fit_predict_with_the_largest_number_of_labels():
    """Check that rankings of 9 labels are fitted and predicted completely."""
    X, y = random_ranking_problem(30, MAX_LABELS, random_state=0)
    ranker = MulticlassLabelRanker(subset_size=2, random_state=0)
    predicted = ranker.fit(X, y).predict(X[:3])
    assert_array_equal(
        np.sort(predicted, axis=1), np.tile(np.arange(1, MAX_LABELS + 1), (3, 1))
    )


def test_single_sample():
    """Check that a single training ranking is predicted for every sample."""
    y = np.array([[2, 3, 1]])
    ranker = MulticlassLabelRanker(subset_size=2).fit([[0.0]], y)
    assert all(isinstance(e, DummyClassifier) for e in ranker.estimators_)
    assert_array_equal(ranker.predict([[0.0], [5.0]]), [[2, 3, 1], [2, 3, 1]])


def test_ties_give_the_smallest_positions_to_the_first_labels():
    """Check that, on ties, the first label gets the smallest position."""
    # A cycle of the predicted pairwise preferences: 0 ahead of 1, 1 ahead of 2,
    # and 2 ahead of 0, which ties the three rankings that reverse one of them
    subsets = np.array([[0, 1], [0, 2], [1, 2]])
    candidates, codes = _candidate_codes(subsets, 3)
    predicted = np.array([[0, 1, 0]])
    assert_array_equal(_aggregate(predicted, candidates, codes), [[1, 2, 3]])


def test_subset_with_one_ranking():
    """Check that a subset always ordered in the same way predicts that order."""
    X = np.arange(6.0).reshape(-1, 1)
    y = np.array([[1, 2, 3], [1, 3, 2], [1, 2, 3], [1, 3, 2], [1, 2, 3], [1, 3, 2]])
    ranker = MulticlassLabelRanker(LogisticRegression(), subset_size=2).fit(X, y)
    assert isinstance(ranker.estimators_[0], DummyClassifier)
    assert isinstance(ranker.estimators_[1], DummyClassifier)
    assert isinstance(ranker.estimators_[2], LogisticRegression)
    assert_array_equal(ranker.predict(X)[:, 0], 1)


def test_incomplete_rankings():
    """Check that incomplete rankings are rejected."""
    X = [[0], [1]]
    y = [[1, 2, np.nan], [2, 1, 3]]
    err_msg = (
        "Expected complete rankings in y, without unranked labels (NaN), got "
        "y[0] = [ 1.  2. nan]."
    )
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        MulticlassLabelRanker(subset_size=2).fit(X, y)


def test_rankings_with_ties():
    """Check that rankings with ties are rejected."""
    X = [[0], [1]]
    y = [[1, 1, 2], [2, 1, 3]]
    err_msg = "Expected rankings without ties in y, got y[0] = [1 1 2]."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        MulticlassLabelRanker(subset_size=2).fit(X, y)


def test_subset_size_larger_than_the_labels():
    """Check that the subsets cannot have more labels than the rankings."""
    X, y = random_ranking_problem(10, 3, random_state=0)
    err_msg = (
        "Expected subset_size to be at most the number of labels, 3, got subset_size=4."
    )
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        MulticlassLabelRanker(subset_size=4).fit(X, y)


def test_too_many_labels():
    """Check that rankings of more labels than the largest number are rejected."""
    X, y = random_ranking_problem(10, MAX_LABELS + 1, random_state=0)
    err_msg = (
        f"Expected at most {MAX_LABELS} labels in y, because the prediction "
        f"compares all the rankings of the labels, got {MAX_LABELS + 1} labels."
    )
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        MulticlassLabelRanker(subset_size=2).fit(X, y)


def test_estimator_without_sample_weight():
    """Check that sample weights require an estimator that supports them."""
    X, y = random_ranking_problem(10, 3, random_state=0)
    estimator = KNeighborsClassifier(n_neighbors=1)
    ranker = MulticlassLabelRanker(estimator)
    err_msg = f"The estimator {estimator!r} does not support sample weights."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        ranker.fit(X, y, sample_weight=np.ones(10))
    # Without sample weights, it is fitted
    ranker.fit(X, y)


def test_integer_sample_weight_repeats_samples():
    """Check that an integer sample weight is the same as repeating the sample."""
    X, y = random_ranking_problem(40, 4, random_state=0)
    sample_weight = np.random.RandomState(1).randint(0, 3, size=40)
    ranker = MulticlassLabelRanker(random_state=0)
    weighted = clone(ranker).fit(X, y, sample_weight)
    repeated = clone(ranker).fit(
        np.repeat(X, sample_weight, axis=0), np.repeat(y, sample_weight, axis=0)
    )
    assert_array_equal(weighted.predict(X), repeated.predict(X))


@pytest.mark.parametrize("n_jobs", [2, -1])
def test_n_jobs(n_jobs):
    """Check that the number of jobs does not change the predictions."""
    X, y = random_ranking_problem(50, 4, random_state=0)
    expected = MulticlassLabelRanker(random_state=0).fit(X, y).predict(X)
    ranker = MulticlassLabelRanker(n_jobs=n_jobs, random_state=0).fit(X, y)
    assert_array_equal(ranker.predict(X), expected)


@pytest.mark.parametrize("dtype", [np.intp, np.float32])
def test_dtypes(dtype):
    """Check that integer and float32 rankings give the same predictions."""
    X, y = random_ranking_problem(50, 4, random_state=0)
    expected = MulticlassLabelRanker(random_state=0).fit(X, y).predict(X)
    ranker = MulticlassLabelRanker(random_state=0).fit(X, y.astype(dtype))
    assert_array_equal(ranker.predict(X), expected)
    assert ranker.predict(X).dtype == np.intp


def test_random_state():
    """Check that each subset gets its own seed, so that the results are reproducible.

    The seeds replace that of the estimator, which is left unchanged, and do not
    depend on the number of jobs.
    """
    X, y = random_ranking_problem(50, 4, random_state=0)
    estimator = DecisionTreeClassifier(max_features=1, random_state=42)
    ranker = MulticlassLabelRanker(estimator, subset_size=2, random_state=0)
    first = clone(ranker).fit(X, y)
    seeds = [estimator.random_state for estimator in first.estimators_]
    assert all(isinstance(seed, int) for seed in seeds)
    assert len(set(seeds)) == len(seeds)
    second = clone(ranker).set_params(n_jobs=2).fit(X, y)
    assert seeds == [estimator.random_state for estimator in second.estimators_]
    assert_array_equal(first.predict(X), second.predict(X))
    other = clone(ranker).set_params(random_state=1).fit(X, y)
    assert seeds != [estimator.random_state for estimator in other.estimators_]
    assert estimator.random_state == 42


def test_estimator_without_random_state():
    """Check that an estimator without a random_state parameter is fitted as is."""
    X, y = random_ranking_problem(50, 4, random_state=0)
    estimator = KNeighborsClassifier(n_neighbors=3)
    ranker = MulticlassLabelRanker(estimator, random_state=0).fit(X, y)
    for fitted in ranker.estimators_:
        assert "random_state" not in fitted.get_params()
        assert fitted.get_params() == estimator.get_params()


@pytest.mark.parametrize("subset_size", [2, 3])
def test_predict_invariances(subset_size):
    """Check that the order of the samples and of the labels does not matter.

    A logistic regression finds the same model of a subset whose classes are
    encoded in another order, while a tree could break the ties between its splits
    differently. The ties between the rankings that agree with as many subsets are
    broken in the order of the labels, so the permuted labels are only compared on
    the samples with a single best ranking.
    """
    n_labels = 4
    X, y = random_ranking_problem(60, n_labels, random_state=0)
    X_test = np.random.RandomState(1).normal(size=(30, 2))
    ranker = MulticlassLabelRanker(LogisticRegression(), subset_size=subset_size)
    fitted = clone(ranker).fit(X, y)
    y_pred = fitted.predict(X_test)

    rng = np.random.RandomState(2)
    samples = rng.permutation(len(X))
    assert_array_equal(
        clone(ranker).fit(X[samples], y[samples]).predict(X_test), y_pred
    )
    _, codes = _candidate_codes(fitted.subsets_, n_labels)
    predicted = fitted._predict_subset_codes(X_test)
    agreements = np.sum(
        [
            subset_codes == predicted[:, subset, np.newaxis]
            for subset, subset_codes in enumerate(codes)
        ],
        axis=0,
    )
    is_best = agreements == agreements.max(axis=1, keepdims=True)
    is_unique = np.sum(is_best, axis=1) == 1
    assert np.count_nonzero(is_unique) >= len(X_test) // 2
    labels = rng.permutation(n_labels)
    permuted = clone(ranker).fit(X, y[:, labels]).predict(X_test)
    assert_array_equal(permuted[is_unique], y_pred[is_unique][:, labels])


@pytest.mark.parametrize("subset_size", [2, 3, 5])
def test_learns_rankings(subset_size):
    """Check that the rankings of a linear model of the features are learned."""
    X, y = random_ranking_problem(400, 5, random_state=0)
    ranker = MulticlassLabelRanker(LogisticRegression(), subset_size=subset_size)
    ranker.fit(X[:300], y[:300])
    dummy = DummyLabelRanker().fit(X[:300], y[:300])
    # The ranker scores at least 0.35 more than the consensus of these rankings,
    # so a margin of 0.2 checks that it learns from the features
    assert ranker.score(X[300:], y[300:]) > dummy.score(X[300:], y[300:]) + 0.2


def _subsets_with_few_samples():
    """Build complete rankings whose pairs with the last label are rarely ordered.

    The first label is ahead of the second one in five rankings and behind it in
    two, while the last label is ahead of each of the others in three rankings and
    behind it in four. A calibrated classifier with a five-fold stratified
    cross-validation cannot be fitted to the pairs with the last label, whose
    orders all have fewer than five samples, and is fitted to the first pair.
    """
    y = np.array(
        [[1, 2, 3]] * 2 + [[2, 3, 1]] * 3 + [[2, 1, 3]] + [[3, 2, 1]],
        dtype=np.float64,
    )
    X = np.random.RandomState(0).rand(len(y), 2)
    return X, y


# The first pair has an order with fewer samples than the folds, for which the
# stratified cross-validation warns before it fits the calibrated classifier
@pytest.mark.filterwarnings("ignore:The least populated class in y:UserWarning")
def test_error_fallback_raise():
    """Check that, by default, the error of the estimator of a subset is raised."""
    X, y = _subsets_with_few_samples()
    ranker = MulticlassLabelRanker(CalibratedClassifierCV(SVC()), subset_size=2)
    err_msg = "n_splits=5 cannot be greater than the number of members in each class."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        ranker.fit(X, y)


@pytest.mark.filterwarnings("ignore:The least populated class in y:UserWarning")
def test_error_fallback_prior():
    """Check that the subsets whose estimator fails predict the prior of each class."""
    X, y = _subsets_with_few_samples()
    ranker = MulticlassLabelRanker(
        CalibratedClassifierCV(SVC()), subset_size=2, error_fallback="prior"
    )
    warn_msg = (
        "The estimator failed to fit the subsets of labels [(0, 2), (1, 2)], so they "
        "predict the relative frequency of each class in their training data."
    )
    with pytest.warns(FitFailedWarning, match=re.escape(warn_msg)):
        ranker.fit(X, y)
    assert isinstance(ranker.estimators_[0], CalibratedClassifierCV)
    for estimator in ranker.estimators_[1:]:
        assert isinstance(estimator, DummyClassifier)
        assert estimator.strategy == "prior"
        assert_array_equal(estimator.class_prior_, [3 / 7, 4 / 7])
    # The subset that the estimator fits is the same as without the fallback, with
    # the code 0 if the first label is ahead
    target = (y[:, 0] > y[:, 1]).astype(np.intp)
    expected = CalibratedClassifierCV(SVC()).fit(X, target)
    assert_array_equal(
        ranker.estimators_[0].predict_proba(X), expected.predict_proba(X)
    )


def test_error_fallback_all_fail():
    """Check that the estimator has to fit some subset, even with the fallback."""
    # Each pair shows each order twice
    X = np.random.RandomState(0).rand(4, 2)
    y = [[1, 2, 3], [3, 2, 1], [1, 2, 3], [3, 2, 1]]
    ranker = MulticlassLabelRanker(
        CalibratedClassifierCV(SVC()), subset_size=2, error_fallback="prior"
    )
    err_msg = (
        "The estimator failed to fit all the 3 subsets of labels with more than one "
        "class."
    )
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        ranker.fit(X, y)
