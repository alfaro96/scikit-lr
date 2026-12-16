import itertools
import warnings
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import FitFailedWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from sklr._aggregation.tests import _oracles
from sklr._distributions.tests._oracles import random_rankings
from sklr.dummy import DummyPartialLabelRanker
from sklr.reduction import PairwiseLabelRanker, PairwisePartialLabelRanker
from sklr.reduction._pairwise import _votes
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
        PairwiseLabelRanker(),
        PairwiseLabelRanker(DecisionTreeClassifier(random_state=0)),
        PairwisePartialLabelRanker(random_state=0),
        PairwisePartialLabelRanker(LogisticRegression()),
    ],
    expected_failed_checks=_expected_failed_checks,
)
def test_estimators(estimator, check):
    check(estimator)


def _random_problem(n_samples, n_labels, *, missing, random_state):
    """Draw rankings that depend on two features, possibly incomplete."""
    rng = np.random.RandomState(random_state)
    X = rng.normal(size=(n_samples, 2))
    scores = X @ rng.normal(size=(2, n_labels)) + rng.normal(size=(n_samples, n_labels))
    y = np.argsort(np.argsort(-scores, axis=1), axis=1) + 1.0
    y[rng.rand(n_samples, n_labels) < missing] = np.nan
    for row in y:
        is_ranked = ~np.isnan(row)
        row[is_ranked] = np.argsort(np.argsort(row[is_ranked])) + 1
    return X, y


def _naive_votes(proba, n_labels):
    """Sum, for each label, the probabilities that it is ahead of each other label.

    Equations (3.2) and (3.3) of [hullermeier_label_2008], with the models of the
    pairs i < j in the order of numpy.triu_indices.
    """
    pairs = list(itertools.combinations(range(n_labels), 2))
    votes = np.zeros((len(proba), n_labels))
    for sample, sample_proba in enumerate(proba):
        relation = np.zeros((n_labels, n_labels))
        for (i, j), p in zip(pairs, sample_proba):
            relation[i, j], relation[j, i] = p, 1 - p
        votes[sample] = relation.sum(axis=1)
    return votes


def _naive_ranking(votes):
    """Sort the labels by decreasing votes, the smallest index first on ties."""
    order = sorted(range(len(votes)), key=lambda label: (-votes[label], label))
    ranking = np.empty(len(votes), dtype=np.intp)
    ranking[order] = np.arange(1, len(votes) + 1)
    return ranking


class _PairSpy(ClassifierMixin, BaseEstimator):
    """Classifier that keeps its training data and predicts the prior of class 1."""

    def fit(self, X, y, sample_weight=None):
        self.X_, self.y_, self.sample_weight_ = X, y, sample_weight
        self.classes_ = np.unique(y)
        self.prior_ = np.mean(y == 1)
        return self

    def predict_proba(self, X):
        proba = np.tile([1 - self.prior_, self.prior_], (len(X), 1))
        return proba[:, np.isin([0, 1], self.classes_)]


def test_pairwise_training_data():
    """Each pair is fitted to the samples of positive weight that rank both labels."""
    n_labels = 4
    X, y = _random_problem(40, n_labels, missing=0.4, random_state=0)
    sample_weight = np.random.RandomState(1).uniform(0.0, 2.0, size=40)
    sample_weight[:4] = 0.0
    ranker = PairwiseLabelRanker(_PairSpy()).fit(X, y, sample_weight)
    pairs = list(itertools.combinations(range(n_labels), 2))
    assert len(ranker.estimators_) == len(pairs)
    for (i, j), estimator in zip(pairs, ranker.estimators_):
        rows = [
            s
            for s in range(40)
            if not np.isnan(y[s, i]) and not np.isnan(y[s, j]) and sample_weight[s] > 0
        ]
        targets = [int(y[s, i] < y[s, j]) for s in rows]
        assert_allclose(estimator.X_, X[rows])
        assert_array_equal(estimator.y_, targets)
        assert_allclose(estimator.sample_weight_, sample_weight[rows])


def test_samples_without_sample_weight():
    """Without sample weights, the estimators are fitted without them."""
    X, y = _random_problem(30, 3, missing=0.0, random_state=0)
    ranker = PairwiseLabelRanker(_PairSpy()).fit(X, y)
    for estimator in ranker.estimators_:
        assert estimator.sample_weight_ is None
        assert len(estimator.X_) == 30


@pytest.mark.parametrize("n_labels", [2, 3, 5])
def test_votes(n_labels):
    """The votes sum the valued preference relation, and add up to the pairs."""
    n_pairs = n_labels * (n_labels - 1) // 2
    proba = np.random.RandomState(0).rand(20, n_pairs)
    votes = _votes(proba, n_labels)
    assert_allclose(votes, _naive_votes(proba, n_labels))
    assert_allclose(votes.sum(axis=1), n_pairs)


@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_predict_sorts_votes(missing):
    """The prediction sorts the labels by the votes of the fitted estimators."""
    n_labels = 5
    X, y = _random_problem(60, n_labels, missing=missing, random_state=0)
    ranker = PairwiseLabelRanker().fit(X, y)
    proba = np.column_stack(
        [estimator.predict_proba(X)[:, 1] for estimator in ranker.estimators_]
    )
    expected = [_naive_ranking(votes) for votes in _naive_votes(proba, n_labels)]
    assert_array_equal(ranker.predict(X), expected)


def _random_distribution(n_labels, rng):
    """Draw a probability for each ranking of the labels, with many of them zero."""
    rankings = np.array(list(itertools.permutations(range(1, n_labels + 1))))
    proba = rng.rand(len(rankings)) * (rng.rand(len(rankings)) < 0.5)
    proba[rng.randint(len(rankings))] += 0.1
    return rankings, proba / proba.sum()


def _pairwise_marginals(rankings, proba):
    """Probability that the first label of each pair i < j is ahead of the second."""
    i, j = np.triu_indices(rankings.shape[1], k=1)
    return proba @ (rankings[:, i] < rankings[:, j])


@pytest.mark.parametrize("n_labels", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(10))
def test_voting_minimizes_expected_spearman_distance(n_labels, seed):
    """Theorem 3 of [hullermeier_label_2008], by brute force over all the rankings.

    With the true pairwise probabilities, the ranking of the votes minimizes the
    expected sum of squared differences of the positions, and the expected
    position of each label is n minus its votes (Lemma 3).
    """
    rankings, proba = _random_distribution(n_labels, np.random.RandomState(seed))
    votes = _votes(_pairwise_marginals(rankings, proba)[np.newaxis], n_labels)[0]
    assert_allclose(n_labels - votes, proba @ rankings)
    expected_loss = [
        proba @ np.sum((rankings - candidate) ** 2, axis=1) for candidate in rankings
    ]
    ranking = rankdata(-votes, method="ordinal")
    loss = proba @ np.sum((rankings - ranking) ** 2, axis=1)
    assert loss <= min(expected_loss) + 1e-12


@pytest.mark.parametrize("n_labels", [3, 4, 6])
def test_voting_on_frequencies_is_borda(n_labels):
    """Section 5.4 of [hullermeier_label_2008]: voting on frequencies is Borda."""
    # The frequencies are multiples of 1 / 16, so the votes are exact and the
    # ties of the Borda count are ties of the votes
    rankings = random_rankings(16, n_labels, missing=0.0, random_state=0)
    frequencies = _pairwise_marginals(rankings, np.full(16, 1 / 16))
    votes = _votes(frequencies[np.newaxis], n_labels)[0]
    borda = np.sum(n_labels - rankings, axis=0)
    assert_array_equal(votes * 16, borda)
    ranking = rankdata(-votes, method="ordinal")
    assert_array_equal(ranking, _naive_ranking(borda))


def test_equal_votes_keep_the_order_of_the_labels():
    X, y = _random_problem(30, 4, missing=0.0, random_state=0)
    ranker = PairwiseLabelRanker(DummyClassifier(strategy="uniform")).fit(X, y)
    # The uniform strategy predicts a probability of 0.5 for both classes
    assert_array_equal(ranker.predict(X), np.tile([1, 2, 3, 4], (30, 1)))


def test_pair_without_data():
    """A pair never ranked together gets no estimator and votes 0.5 each way."""
    X, y = _random_problem(40, 3, missing=0.0, random_state=0)
    # The first and the last labels are never ranked together
    y[:20, 0] = np.nan
    y[20:, 2] = np.nan
    y[:20, 1:] = rankdata(y[:20, 1:], axis=1)
    y[20:, :2] = rankdata(y[20:, :2], axis=1)
    with pytest.warns(UserWarning, match=r"the pairs of labels \[\(0, 2\)\]"):
        ranker = PairwiseLabelRanker().fit(X, y)
    assert ranker.estimators_[1] is None
    assert_allclose(ranker._predict_pairwise_proba(X)[:, 1], 0.5)


def test_label_never_ranked():
    """A label never ranked gets half a vote from each other label."""
    X, y = _random_problem(30, 3, missing=0.0, random_state=0)
    y = np.column_stack((y, np.full(30, np.nan)))
    with pytest.warns(UserWarning, match=r"\[\(0, 3\), \(1, 3\), \(2, 3\)\]"):
        ranker = PairwiseLabelRanker().fit(X, y)
    assert_allclose(_votes(ranker._predict_pairwise_proba(X), 4)[:, 3], 1.5)


def test_pair_with_one_order():
    """A pair always ordered in the same way is predicted in that order."""
    X, y = _random_problem(30, 3, missing=0.0, random_state=0)
    # The first label is always ahead of the last one
    y[:, [0, 2]] = np.sort(y[:, [0, 2]], axis=1)
    sample_weight = np.ones(30)
    # The only sample with the last label ahead has no weight
    y[0] = [3, 2, 1]
    sample_weight[0] = 0.0
    ranker = PairwiseLabelRanker().fit(X, y, sample_weight)
    assert_allclose(ranker._predict_pairwise_proba(X)[:, 1], 1.0)
    y[:, [0, 2]] = y[:, [2, 0]]
    ranker = PairwiseLabelRanker().fit(X, y, sample_weight)
    assert_allclose(ranker._predict_pairwise_proba(X)[:, 1], 0.0)


def test_uninformative_rankings_are_ignored():
    """Rankings of fewer than two labels do not change the estimators."""
    X, y = _random_problem(40, 4, missing=0.3, random_state=0)
    ranker = PairwiseLabelRanker().fit(X, y)
    rng = np.random.RandomState(1)
    X_extra = rng.normal(size=(6, 2))
    y_extra = np.full((6, 4), np.nan)
    y_extra[:3, 1] = 1.0
    extended = PairwiseLabelRanker().fit(
        np.vstack((X, X_extra)), np.vstack((y, y_extra))
    )
    for estimator, expected in zip(extended.estimators_, ranker.estimators_):
        assert_allclose(estimator.coef_, expected.coef_)
        assert_allclose(estimator.intercept_, expected.intercept_)


def test_rankings_with_ties():
    X, y = _random_problem(20, 3, missing=0.0, random_state=0)
    y[0] = [1, 1, 2]
    with pytest.raises(ValueError, match="Expected rankings without ties in y"):
        PairwiseLabelRanker().fit(X, y)


def test_estimator_without_predict_proba():
    X, y = _random_problem(20, 3, missing=0.0, random_state=0)
    with pytest.raises(ValueError, match="The 'estimator' parameter"):
        PairwiseLabelRanker(LinearSVC()).fit(X, y)


def test_estimator_without_sample_weight():
    X, y = _random_problem(20, 3, missing=0.0, random_state=0)
    with pytest.raises(ValueError, match="does not support sample weights"):
        PairwiseLabelRanker(KNeighborsClassifier()).fit(X, y, np.ones(20))
    # Without sample weights, it is fitted
    PairwiseLabelRanker(KNeighborsClassifier()).fit(X, y)


@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_integer_sample_weight_repeats_samples(missing):
    X, y = _random_problem(30, 4, missing=missing, random_state=0)
    sample_weight = np.random.RandomState(1).randint(0, 3, size=30)
    estimator = LogisticRegression(tol=1e-10)
    weighted = PairwiseLabelRanker(estimator).fit(X, y, sample_weight)
    repeated = PairwiseLabelRanker(estimator).fit(
        np.repeat(X, sample_weight, axis=0), np.repeat(y, sample_weight, axis=0)
    )
    # The solver stops at a tolerance on the gradient, so the models agree up to
    # the precision that it allows
    assert_allclose(
        weighted._predict_pairwise_proba(X),
        repeated._predict_pairwise_proba(X),
        atol=1e-6,
    )


def test_n_jobs_and_dtype():
    """The predictions are the same with several jobs and with float32 data."""
    X, y = _random_problem(40, 4, missing=0.3, random_state=0)
    expected = PairwiseLabelRanker().fit(X, y).predict(X)
    parallel = PairwiseLabelRanker(n_jobs=2).fit(X, y)
    assert_array_equal(parallel.predict(X), expected)
    X32 = X.astype(np.float32)
    assert_array_equal(PairwiseLabelRanker().fit(X32, y).predict(X32), expected)


def test_random_state_of_the_estimator():
    X, y = _random_problem(40, 4, missing=0.3, random_state=0)
    estimator = DecisionTreeClassifier(max_features=1, random_state=0)
    first = PairwiseLabelRanker(estimator).fit(X, y)
    second = PairwiseLabelRanker(estimator, n_jobs=2).fit(X, y)
    assert_allclose(first._predict_pairwise_proba(X), second._predict_pairwise_proba(X))


@pytest.mark.parametrize("n_labels", [2, 5])
def test_learns_rankings(n_labels):
    """The rankings of a linear model of the features are learned well."""
    X, y = _random_problem(300, n_labels, missing=0.0, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ranker = PairwiseLabelRanker().fit(X[:200], y[:200])
    baseline = PairwiseLabelRanker(DummyClassifier()).fit(X[:200], y[:200])
    assert ranker.score(X[200:], y[200:]) > baseline.score(X[200:], y[200:]) + 0.2


# PairwisePartialLabelRanker


def _random_partial_problem(n_samples, n_labels, *, missing, random_state):
    """Draw bucket orders that depend on two features, possibly incomplete.

    The scores of the labels are rounded, so that close labels are tied.
    """
    rng = np.random.RandomState(random_state)
    X = rng.normal(size=(n_samples, 2))
    scores = X @ rng.normal(size=(2, n_labels)) + rng.normal(size=(n_samples, n_labels))
    y = np.empty((n_samples, n_labels))
    for row, score in zip(y, np.round(scores)):
        row[:] = np.unique(-score, return_inverse=True)[1] + 1
    y[rng.rand(n_samples, n_labels) < missing] = np.nan
    for row in y:
        is_ranked = ~np.isnan(row)
        row[is_ranked] = np.unique(row[is_ranked], return_inverse=True)[1] + 1
    return X, y


class _RelationSpy(ClassifierMixin, BaseEstimator):
    """Classifier that keeps its training data and predicts the prior of its classes."""

    def fit(self, X, y, sample_weight=None):
        self.X_, self.y_, self.sample_weight_ = X, y, sample_weight
        self.classes_, counts = np.unique(y, return_counts=True)
        self.prior_ = counts / counts.sum()
        return self

    def predict_proba(self, X):
        return np.tile(self.prior_, (len(X), 1))


def _naive_pair_order(ranker, X, n_labels):
    """Compute the pair order matrix of each sample from the probabilities.

    Equation (3) of [alfaro_pairwise_2023], with the classes of the estimators read
    one by one, and one half for a pair without estimator.
    """
    matrices = np.full((len(X), n_labels, n_labels), 0.5)
    pairs = itertools.combinations(range(n_labels), 2)
    for (i, j), estimator in zip(pairs, ranker.estimators_):
        if estimator is None:
            continue
        proba = estimator.predict_proba(X)
        entry = np.zeros(len(X))
        for column, relation in enumerate(estimator.classes_):
            if relation == 1:
                entry += proba[:, column]
            elif relation == 0:
                entry += proba[:, column] / 2
        matrices[:, i, j], matrices[:, j, i] = entry, 1 - entry
    return matrices


def _naive_prediction(matrices, items):
    """Order each matrix by the oracle of the Bucket Pivot Algorithm.

    The entries are ratios of small counts, which the fractions recover exactly.
    """
    return [
        _oracles.aggregate_matrix(
            [[Fraction(x).limit_denominator(1000) for x in row] for row in matrix],
            items,
        )
        for matrix in matrices
    ]


def test_partial_pairwise_training_data():
    """Each pair is fitted to how the samples of positive weight rank both labels."""
    n_labels = 4
    X, y = _random_partial_problem(50, n_labels, missing=0.3, random_state=0)
    sample_weight = np.random.RandomState(1).uniform(0.0, 2.0, size=50)
    sample_weight[:4] = 0.0
    ranker = PairwisePartialLabelRanker(_RelationSpy()).fit(X, y, sample_weight)
    pairs = list(itertools.combinations(range(n_labels), 2))
    assert len(ranker.estimators_) == len(pairs)
    for (i, j), estimator in zip(pairs, ranker.estimators_):
        rows = [
            s
            for s in range(50)
            if not np.isnan(y[s, i]) and not np.isnan(y[s, j]) and sample_weight[s] > 0
        ]
        targets = [
            1 if y[s, i] < y[s, j] else 0 if y[s, i] == y[s, j] else -1 for s in rows
        ]
        assert_allclose(estimator.X_, X[rows])
        assert_array_equal(estimator.y_, targets)
        assert_allclose(estimator.sample_weight_, sample_weight[rows])
    # The rankings have ties, so some pair is fitted to the three relations
    assert any(len(estimator.classes_) == 3 for estimator in ranker.estimators_)


@pytest.mark.parametrize("missing", [0.0, 0.3])
@pytest.mark.parametrize("max_depth", [1, 3])
def test_partial_predict_oracle(missing, max_depth):
    """The prediction orders the pair order matrix of the probabilities."""
    n_labels = 5
    X, y = _random_partial_problem(80, n_labels, missing=missing, random_state=0)
    estimator = DecisionTreeClassifier(max_depth=max_depth)
    ranker = PairwisePartialLabelRanker(estimator, random_state=0).fit(X, y)
    matrices = _naive_pair_order(ranker, X, n_labels)
    upper = ranker._predict_pair_order(X)
    assert_allclose(upper, matrices[:, *np.triu_indices(n_labels, k=1)])
    expected = _naive_prediction(matrices, range(n_labels))
    assert_array_equal(ranker.predict(X), expected)


@pytest.mark.parametrize("missing", [0.0, 0.4])
def test_partial_prior_is_consensus(missing):
    """With the prior of each pair, the prediction is the consensus of the rankings.

    The prior of each relation is its weighted frequency among the rankings of the
    pair, so the pair order matrix is that of the training rankings.
    """
    X, y = _random_partial_problem(40, 4, missing=missing, random_state=0)
    # The last label is never ranked together with another one
    y = np.column_stack((y, np.full(40, np.nan)))
    y[:5] = [np.nan, np.nan, np.nan, np.nan, 1.0]
    sample_weight = np.random.RandomState(1).randint(0, 3, size=40).astype(float)
    with pytest.warns(UserWarning, match="their entry of the pair order matrix"):
        ranker = PairwisePartialLabelRanker(DummyClassifier(strategy="prior")).fit(
            X, y, sample_weight
        )
    consensus = DummyPartialLabelRanker().fit(X, y, sample_weight).predict(X)
    assert_array_equal(ranker.predict(X), consensus)
    assert np.all(ranker.predict(X)[:, -1] == ranker.predict(X).max(axis=1))


def test_partial_pair_with_missing_relations():
    """A relation that a pair never shows gets a probability of zero."""
    X, _ = _random_partial_problem(40, 3, missing=0.0, random_state=0)
    # The first label is never tied with the others, which are always tied
    y = np.where(np.random.RandomState(1).rand(40, 1) < 0.3, [1, 2, 2], [2, 1, 1])
    ranker = PairwisePartialLabelRanker(_RelationSpy()).fit(X, y)
    assert_array_equal(ranker.estimators_[0].classes_, [-1, 1])
    assert isinstance(ranker.estimators_[2], DummyClassifier)
    upper = ranker._predict_pair_order(X)
    assert_allclose(upper[:, 0], np.mean(y[:, 0] < y[:, 1]))
    assert_allclose(upper[:, 2], 0.5)


def test_partial_pair_with_one_relation():
    """A pair that always shows the same relation predicts it with probability 1."""
    X, y = _random_partial_problem(30, 3, missing=0.0, random_state=0)
    y[:, 0] = 1.0
    y[:, 1:] = 2.0
    y[0] = [2, 1, 1]
    sample_weight = np.ones(30)
    sample_weight[0] = 0.0
    ranker = PairwisePartialLabelRanker().fit(X, y, sample_weight)
    assert_allclose(ranker._predict_pair_order(X), np.tile([1.0, 1.0, 0.5], (30, 1)))
    assert_array_equal(ranker.predict(X), np.tile([1, 2, 2], (30, 1)))


def test_partial_pair_without_data():
    """A pair never ranked together gets no estimator and an entry of one half."""
    X, y = _random_partial_problem(40, 3, missing=0.0, random_state=0)
    y[:20, 0] = np.nan
    y[20:, 2] = np.nan
    y[:20, 1:] = rankdata(y[:20, 1:], method="dense", axis=1)
    y[20:, :2] = rankdata(y[20:, :2], method="dense", axis=1)
    with pytest.warns(UserWarning, match=r"the pairs of labels \[\(0, 2\)\]"):
        ranker = PairwisePartialLabelRanker(random_state=0).fit(X, y)
    assert ranker.estimators_[1] is None
    assert_allclose(ranker._predict_pair_order(X)[:, 1], 0.5)


def test_partial_label_never_ranked():
    """A label never ranked with another one is tied in the last bucket."""
    X, y = _random_partial_problem(30, 3, missing=0.0, random_state=0)
    y = np.column_stack((y, np.full(30, np.nan)))
    with pytest.warns(UserWarning, match=r"\[\(0, 3\), \(1, 3\), \(2, 3\)\]"):
        ranker = PairwisePartialLabelRanker(random_state=0).fit(X, y)
    y_pred = ranker.predict(X)
    assert np.all(y_pred[:, 3] == y_pred[:, :3].max(axis=1) + 1)


def test_partial_random_state():
    """Each pair gets its own seed, so the results are reproducible."""
    X, y = _random_partial_problem(60, 4, missing=0.3, random_state=0)
    estimator = DecisionTreeClassifier(max_features=1)
    first = PairwisePartialLabelRanker(estimator, random_state=0).fit(X, y)
    seeds = [estimator.random_state for estimator in first.estimators_]
    assert len(set(seeds)) == len(seeds)
    second = PairwisePartialLabelRanker(estimator, n_jobs=2, random_state=0).fit(X, y)
    assert_allclose(first._predict_pair_order(X), second._predict_pair_order(X))
    assert_array_equal(first.predict(X), second.predict(X))


def test_partial_n_jobs_and_dtype():
    """The predictions are the same with several jobs and with float32 data."""
    X, y = _random_partial_problem(60, 5, missing=0.3, random_state=0)
    expected = PairwisePartialLabelRanker(random_state=0).fit(X, y).predict(X)
    parallel = PairwisePartialLabelRanker(n_jobs=2, random_state=0).fit(X, y)
    assert_array_equal(parallel.predict(X), expected)
    X32 = X.astype(np.float32)
    ranker = PairwisePartialLabelRanker(random_state=0).fit(X32, y)
    assert_array_equal(ranker.predict(X32), expected)


@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_partial_integer_sample_weight_repeats_samples(missing):
    X, y = _random_partial_problem(40, 4, missing=missing, random_state=0)
    sample_weight = np.random.RandomState(1).randint(0, 3, size=40)
    weighted = PairwisePartialLabelRanker(random_state=0).fit(X, y, sample_weight)
    repeated = PairwisePartialLabelRanker(random_state=0).fit(
        np.repeat(X, sample_weight, axis=0), np.repeat(y, sample_weight, axis=0)
    )
    assert_array_equal(weighted._predict_pair_order(X), repeated._predict_pair_order(X))
    assert_array_equal(weighted.predict(X), repeated.predict(X))


def test_partial_complete_rankings_without_ties():
    """Rankings without ties are bucket orders of single labels."""
    X, y = _random_problem(40, 4, missing=0.0, random_state=0)
    ranker = PairwisePartialLabelRanker(_RelationSpy()).fit(X, y)
    for estimator in ranker.estimators_:
        assert 0 not in estimator.classes_


def test_partial_estimator_without_predict_proba():
    X, y = _random_partial_problem(20, 3, missing=0.0, random_state=0)
    with pytest.raises(ValueError, match="The 'estimator' parameter"):
        PairwisePartialLabelRanker(LinearSVC()).fit(X, y)


def test_partial_estimator_without_sample_weight():
    X, y = _random_partial_problem(20, 3, missing=0.0, random_state=0)
    with pytest.raises(ValueError, match="does not support sample weights"):
        PairwisePartialLabelRanker(KNeighborsClassifier()).fit(X, y, np.ones(20))
    PairwisePartialLabelRanker(KNeighborsClassifier()).fit(X, y)


def test_partial_learns_bucket_orders():
    """The bucket orders of a linear model of the features are learned well."""
    X, y = _random_partial_problem(400, 4, missing=0.0, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ranker = PairwisePartialLabelRanker(
            DecisionTreeClassifier(min_samples_leaf=10), random_state=0
        ).fit(X[:300], y[:300])
    baseline = DummyPartialLabelRanker().fit(X[:300], y[:300])
    assert ranker.score(X[300:], y[300:]) > baseline.score(X[300:], y[300:]) + 0.1


def _pairs_with_few_samples(ranker_class, n_first):
    """Rankings whose pairs with the third label show each order only twice.

    The first `n_first` rankings only rank the first two labels, and show each
    relation of the pair (ahead and behind, and tied with ties) the same number of
    times, and the last four are complete. A calibrated classifier with a five-fold
    stratified cross-validation cannot be fitted to a pair whose relations all have
    fewer than five samples.
    """
    if ranker_class is PairwiseLabelRanker:
        partial = [[1, 2, np.nan], [2, 1, np.nan]]
    else:
        partial = [[1, 1, np.nan], [1, 2, np.nan], [2, 1, np.nan]]
    complete = [[1, 2, 3], [3, 2, 1], [1, 2, 3], [3, 2, 1]]
    y = np.array(partial * (n_first // len(partial)) + complete, dtype=np.float64)
    X = np.random.RandomState(0).rand(len(y), 2)
    return X, y


@pytest.mark.parametrize(
    "ranker_class", [PairwiseLabelRanker, PairwisePartialLabelRanker]
)
def test_error_fallback_raise(ranker_class):
    """By default, the error of the estimator of a pair is raised."""
    X, y = _pairs_with_few_samples(ranker_class, 18)
    ranker = ranker_class(CalibratedClassifierCV(SVC()))
    with pytest.raises(ValueError, match="n_splits=5"):
        ranker.fit(X, y)


@pytest.mark.parametrize(
    "ranker_class", [PairwiseLabelRanker, PairwisePartialLabelRanker]
)
def test_error_fallback_prior(ranker_class):
    """The pairs whose estimator fails predict the frequency of each relation."""
    X, y = _pairs_with_few_samples(ranker_class, 18)
    ranker = ranker_class(CalibratedClassifierCV(SVC()), error_fallback="prior")
    with pytest.warns(
        FitFailedWarning, match=r"pairs of labels \[\(0, 2\), \(1, 2\)\]"
    ):
        ranker.fit(X, y)
    assert isinstance(ranker.estimators_[0], CalibratedClassifierCV)
    for estimator in ranker.estimators_[1:]:
        assert isinstance(estimator, DummyClassifier)
        assert estimator.strategy == "prior"
        assert_allclose(estimator.class_prior_, [0.5, 0.5])
    # The pair that the estimator fits is the same as without the fallback
    if ranker_class is PairwiseLabelRanker:
        target = (y[:, 0] < y[:, 1]).astype(np.intp)
    else:
        target = np.sign(y[:, 1] - y[:, 0]).astype(np.intp)
    expected = CalibratedClassifierCV(SVC()).fit(X, target)
    assert_allclose(ranker.estimators_[0].predict_proba(X), expected.predict_proba(X))


@pytest.mark.parametrize(
    "ranker_class", [PairwiseLabelRanker, PairwisePartialLabelRanker]
)
def test_error_fallback_all_pairs_fail(ranker_class):
    """The estimator has to fit some pair, even with the fallback."""
    X, y = _pairs_with_few_samples(ranker_class, 0)
    ranker = ranker_class(CalibratedClassifierCV(SVC()), error_fallback="prior")
    with pytest.raises(ValueError, match="failed to fit all the 3 pairs"):
        ranker.fit(X, y)
