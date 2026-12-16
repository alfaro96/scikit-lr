import itertools
import math
import re

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import FitFailedWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklr.dummy import DummyLabelRanker
from sklr.reduction import LabelwiseLabelRanker
from sklr.reduction._labelwise import _assign, _observation_likelihood
from sklr.reduction._ordinal import OrdinalLogisticRegression
from sklr.utils._estimator_checks import (
    _expected_failed_checks,
    parametrize_with_checks,
)
from sklr.utils._testing import random_ranking_problem, random_rankings

LOSSES = ["absolute_error", "squared_error"]


@parametrize_with_checks(
    [
        LabelwiseLabelRanker(),
        LabelwiseLabelRanker(loss="squared_error"),
        LabelwiseLabelRanker(DecisionTreeClassifier(random_state=0)),
    ],
    expected_failed_checks=_expected_failed_checks,
)
def test_estimators(estimator, check):
    check(estimator)


@pytest.mark.parametrize("n_labels", [2, 3, 4, 5])
def test_observation_likelihood(n_labels):
    """Check that equation (16) matches the removal of every subset of labels."""
    for n_ranked in range(1, n_labels + 1):
        counts = np.zeros((n_labels, n_labels))
        n_subsets = 0
        # The kept labels are identified by their true positions
        for kept in itertools.combinations(range(1, n_labels + 1), n_ranked):
            n_subsets += 1
            for observed, true in enumerate(kept, start=1):
                counts[observed - 1, true - 1] += 1
        expected = counts / n_subsets
        positions = np.arange(1, n_labels + 1, dtype=np.float64)
        likelihood = np.asarray(
            _observation_likelihood(positions, np.full(n_labels, n_ranked), n_labels)
        )
        # The binomial coefficients are exact, and so are their ratios up to the
        # rounding of the division
        assert_allclose(likelihood, expected, rtol=0, atol=1e-12)
        # A label is kept with probability n_ranked / n_labels
        assert_allclose(likelihood.sum(axis=0), n_ranked / n_labels, rtol=1e-12)


def _naive_assign(costs):
    """Find the smallest positions, in order of label, of minimum total cost."""
    n_labels = len(costs)
    best_total, best = np.inf, tuple(range(n_labels))
    # The permutations come in lexicographic order, so a later one only replaces
    # the best one if its total is smaller beyond the rounding errors
    for permutation in itertools.permutations(range(n_labels)):
        total = sum(costs[label, permutation[label]] for label in range(n_labels))
        if total < best_total - 1e-9:
            best_total, best = total, permutation
    return np.array(best) + 1


@pytest.mark.parametrize("n_labels", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("seed", range(20))
def test_assign(n_labels, seed):
    """Check the assignment against the brute force, including the ties."""
    rng = np.random.RandomState(seed)
    # Few distinct costs, so that there are many assignments of minimum cost
    costs = rng.randint(3, size=(n_labels, n_labels)) / 3
    assert_array_equal(_assign(costs), _naive_assign(costs))


def test_assign_ties():
    """Check that labels with the same costs are ranked by their index."""
    assert_array_equal(_assign(np.zeros((4, 4))), [1, 2, 3, 4])
    costs = np.tile([0.4, 0.1, 0.4, 0.9], (4, 1)).T
    assert_array_equal(_assign(costs), [1, 2, 3, 4])


@pytest.mark.parametrize("loss", LOSSES)
def test_predict_oracle(loss):
    """Check that the predicted ranking minimizes the expected loss by brute force."""
    X, y = random_ranking_problem(30, 4, random_state=0)
    ranker = LabelwiseLabelRanker(loss=loss).fit(X, y)
    proba = ranker._predict_position_proba(X)
    positions = np.arange(1, 5)
    power = 1 if loss == "absolute_error" else 2
    loss_matrix = np.abs(positions[:, np.newaxis] - positions) ** power
    for sample_proba, ranking in zip(proba, ranker.predict(X)):
        costs = sample_proba @ loss_matrix
        assert_array_equal(ranking, _naive_assign(costs))


def test_predict_squared_error_ties():
    """Check that, with the squared error, equal expected positions keep the order."""
    X = np.random.RandomState(0).normal(size=(30, 2))
    y = random_rankings(30, 3, random_state=0)
    # Every label is seen at every position, and the estimator gives the same
    # probability to each one
    ranker = LabelwiseLabelRanker(
        DummyClassifier(strategy="uniform"), loss="squared_error"
    ).fit(X, y)
    assert_array_equal(ranker.predict(X), np.tile([1, 2, 3], (30, 1)))


def test_complete_rankings_fit_classes():
    """Check that each estimator of complete rankings is fitted to its positions."""
    X, y = random_ranking_problem(40, 4, random_state=0)
    sample_weight = np.random.RandomState(1).uniform(0.5, 2.0, size=40)
    ranker = LabelwiseLabelRanker().fit(X, y, sample_weight)
    for label, estimator in enumerate(ranker.estimators_):
        expected = OrdinalLogisticRegression().fit(X, y[:, label], sample_weight)
        assert_array_equal(estimator.classes_, np.arange(1, 5))
        assert_array_equal(estimator.coef_, expected.coef_)
        assert_array_equal(estimator.thresholds_, expected.thresholds_)


def _naive_log_likelihood(X, positions, n_ranked, n_labels, coef, thresholds):
    """Compute equation (17) sample by sample, with the probabilities of the model."""
    total = 0.0
    for x, observed, m in zip(X, positions, n_ranked):
        if np.isnan(observed) or m < 2:
            continue
        observed = int(observed)
        cumulative = [0.0, *expit(thresholds + x @ coef), 1.0]
        total += np.log(
            sum(
                (cumulative[r] - cumulative[r - 1])
                * math.comb(r - 1, r - observed)
                * math.comb(n_labels - r, n_labels - m - r + observed)
                / math.comb(n_labels, m)
                for r in range(observed, observed + n_labels - m + 1)
            )
        )
    return total


def test_incomplete_rankings_maximize_likelihood():
    """Check that each model reaches the optimum of equation (17) of a naive solver."""
    n_labels = 4
    X, y = random_ranking_problem(60, n_labels, missing=0.4, random_state=0)
    n_ranked = np.sum(~np.isnan(y), axis=1)
    ranker = LabelwiseLabelRanker(OrdinalLogisticRegression(tol=1e-10)).fit(X, y)
    sum_weight = np.sum(~np.isnan(y) & (n_ranked[:, np.newaxis] > 1), axis=0)
    for label, estimator in enumerate(ranker.estimators_):

        def objective(params, label=label):
            """Compute the penalized mean negative log-likelihood of a label."""
            coef = params[:2]
            thresholds = params[2] + np.concatenate(
                ([0], np.cumsum(np.exp(params[3:])))
            )
            log_likelihood = _naive_log_likelihood(
                X, y[:, label], n_ranked, n_labels, coef, thresholds
            )
            return (-log_likelihood + 0.5 * coef @ coef) / sum_weight[label]

        naive = minimize(
            objective,
            np.zeros(n_labels + 1),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 100000},
        )
        params = np.concatenate(
            (
                estimator.coef_,
                estimator.thresholds_[:1],
                np.log(np.diff(estimator.thresholds_)),
            )
        )
        # The naive solver stops at a tolerance on the objective, so the model
        # may be better than it, but not worse beyond the rounding of the sums
        assert objective(params) <= naive.fun + 1e-9


def test_uninformative_rankings_are_ignored():
    """Check that rankings that leave a label unranked, or alone, do not change it."""
    X, y = random_ranking_problem(40, 4, missing=0.3, random_state=0)
    ranker = LabelwiseLabelRanker().fit(X, y)
    rng = np.random.RandomState(1)
    X_extra = rng.normal(size=(6, 2))
    y_extra = np.full((6, 4), np.nan)
    y_extra[:3, 1] = 1.0
    extended = LabelwiseLabelRanker().fit(
        np.vstack((X, X_extra)), np.vstack((y, y_extra))
    )
    for estimator, expected in zip(extended.estimators_, ranker.estimators_):
        assert_array_equal(estimator.coef_, expected.coef_)
        assert_array_equal(estimator.thresholds_, expected.thresholds_)


def test_label_never_ranked():
    """Check that a label never ranked with another one gets uniform positions."""
    X, y = random_ranking_problem(30, 3, random_state=0)
    y = np.column_stack((y, np.full(30, np.nan)))
    warn_msg = (
        "No training ranking of positive weight ranks the labels [3] together with "
        "another label, so their positions are predicted as equally likely."
    )
    with pytest.warns(UserWarning, match=re.escape(warn_msg)):
        ranker = LabelwiseLabelRanker().fit(X, y)
    assert ranker.estimators_[3] is None
    assert_array_equal(ranker._predict_position_proba(X)[:, 3], 0.25)
    rankings = ranker.predict(X)
    assert_array_equal(np.sort(rankings, axis=1), np.tile(np.arange(1, 5), (30, 1)))


def test_estimator_with_missing_positions():
    """Check that the positions that an estimator has not seen get no probability."""
    X, y = random_ranking_problem(30, 3, random_state=0)
    # The first label is never last
    y[y[:, 0] == 3] = [2, 1, 3]
    ranker = LabelwiseLabelRanker(LogisticRegression()).fit(X, y)
    proba = ranker._predict_position_proba(X)
    assert_array_equal(proba[:, 0, 2], 0.0)
    # The probabilities of each label come from predict_proba, which normalizes
    # them up to rounding errors
    assert_allclose(proba.sum(axis=2), 1.0, rtol=1e-12)


def test_label_at_one_position():
    """Check that a label always at the same position predicts it with certainty.

    An estimator without ``fit_likelihood`` is not fitted to a single position,
    which a :class:`~sklearn.dummy.DummyClassifier` predicts instead.
    """
    X, y = random_ranking_problem(30, 3, random_state=0)
    # The last label is last in every ranking but the first one, which has no
    # weight
    y[:, :2] = rankdata(y[:, :2], axis=1)
    y[:, 2] = 3.0
    y[0] = [1, 3, 2]
    sample_weight = np.ones(30)
    sample_weight[0] = 0.0
    ranker = LabelwiseLabelRanker(LogisticRegression()).fit(X, y, sample_weight)
    assert isinstance(ranker.estimators_[0], LogisticRegression)
    estimator = ranker.estimators_[2]
    assert isinstance(estimator, DummyClassifier)
    assert estimator.strategy == "prior"
    assert_array_equal(estimator.classes_, [3])
    assert_array_equal(ranker._predict_position_proba(X)[:, 2], [[0, 0, 1]] * 30)
    assert_array_equal(ranker.predict(X)[:, 2], 3)


class _LikelihoodSpy(ClassifierMixin, BaseEstimator):
    """Classifier that keeps the arguments of fit_likelihood and predicts uniformly."""

    def fit(self, X, y):
        raise AssertionError("fit_likelihood should be used instead")

    def fit_likelihood(self, X, likelihood, classes, sample_weight=None):
        self.X_, self.likelihood_, self.sample_weight_ = X, likelihood, sample_weight
        self.classes_ = classes
        return self

    def predict_proba(self, X):
        return np.full((len(X), len(self.classes_)), 1 / len(self.classes_))


def test_label_training_data():
    """Check that an estimator with fit_likelihood gets the likelihood of eq. (16)."""
    n_labels = 4
    X, y = random_ranking_problem(30, n_labels, missing=0.4, random_state=0)
    sample_weight = np.random.RandomState(1).uniform(0.0, 2.0, size=30)
    sample_weight[:3] = 0.0
    ranker = LabelwiseLabelRanker(_LikelihoodSpy()).fit(X, y, sample_weight)
    n_ranked = np.sum(~np.isnan(y), axis=1)
    for label, estimator in enumerate(ranker.estimators_):
        rows = [
            i
            for i in range(30)
            if not np.isnan(y[i, label]) and n_ranked[i] > 1 and sample_weight[i] > 0
        ]
        expected = [
            [
                math.comb(r - 1, r - int(y[i, label]))
                * math.comb(n_labels - r, n_labels - n_ranked[i] - r + int(y[i, label]))
                / math.comb(n_labels, n_ranked[i])
                if int(y[i, label]) <= r <= int(y[i, label]) + n_labels - n_ranked[i]
                else 0.0
                for r in range(1, n_labels + 1)
            ]
            for i in rows
        ]
        assert_array_equal(estimator.classes_, np.arange(1, n_labels + 1))
        assert_array_equal(estimator.X_, X[rows])
        # The ratios of binomial coefficients are computed in another order
        assert_allclose(estimator.likelihood_, expected, rtol=1e-12)
        assert_array_equal(estimator.sample_weight_, sample_weight[rows])


def test_estimator_without_incomplete_rankings():
    """Check that incomplete rankings require an estimator with fit_likelihood."""
    X, y = random_ranking_problem(20, 3, missing=0.3, random_state=0)
    err_msg = (
        "Expected complete rankings in y, because the estimator LogisticRegression() "
        "has no fit_likelihood method to learn from incomplete rankings, got y["
    )
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        LabelwiseLabelRanker(LogisticRegression()).fit(X, y)


def test_rankings_with_ties():
    """Check that rankings with ties are rejected."""
    X, y = random_ranking_problem(20, 3, random_state=0)
    y[0] = [1, 1, 2]
    err_msg = "Expected rankings without ties in y, got y[0] = [1. 1. 2.]."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        LabelwiseLabelRanker().fit(X, y)


def test_estimator_without_sample_weight():
    """Check that sample weights require an estimator that supports them."""
    X, y = random_ranking_problem(20, 3, random_state=0)
    estimator = KNeighborsClassifier()
    err_msg = f"The estimator {estimator!r} does not support sample weights."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        LabelwiseLabelRanker(estimator).fit(X, y, np.ones(20))
    # Without sample weights, it is fitted
    LabelwiseLabelRanker(estimator).fit(X, y)


@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_integer_sample_weight_repeats_samples(missing):
    """Check that an integer sample weight is the same as repeating the sample."""
    X, y = random_ranking_problem(30, 4, missing=missing, random_state=0)
    sample_weight = np.random.RandomState(1).randint(0, 3, size=30)
    estimator = OrdinalLogisticRegression(tol=1e-10)
    weighted = LabelwiseLabelRanker(estimator).fit(X, y, sample_weight)
    repeated = LabelwiseLabelRanker(estimator).fit(
        np.repeat(X, sample_weight, axis=0), np.repeat(y, sample_weight, axis=0)
    )
    # The solver stops at a tolerance on the gradient, so the models agree up to
    # the precision that it allows. Their probabilities are compared instead of
    # their parameters, because the threshold of a position that a label never
    # takes keeps decreasing until the solver stops
    assert_allclose(
        weighted._predict_position_proba(X),
        repeated._predict_position_proba(X),
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("n_jobs", [2, -1])
def test_n_jobs(loss, n_jobs):
    """Check that the number of jobs does not change the predictions."""
    X, y = random_ranking_problem(40, 4, missing=0.3, random_state=0)
    expected = LabelwiseLabelRanker(loss=loss).fit(X, y).predict(X)
    parallel = LabelwiseLabelRanker(loss=loss, n_jobs=n_jobs).fit(X, y)
    assert_array_equal(parallel.predict(X), expected)


@pytest.mark.parametrize("loss", LOSSES)
def test_dtypes(loss):
    """Check that float32 data gives the same predictions as float64 data."""
    X, y = random_ranking_problem(40, 4, missing=0.3, random_state=0)
    expected = LabelwiseLabelRanker(loss=loss).fit(X, y).predict(X)
    X32 = X.astype(np.float32)
    assert_array_equal(
        LabelwiseLabelRanker(loss=loss).fit(X32, y).predict(X32), expected
    )


def test_random_state():
    """Check that each label gets its own seed, so that the results are reproducible.

    The seeds replace that of the estimator, which is left unchanged, and do not
    depend on the number of jobs.
    """
    X, y = random_ranking_problem(60, 4, random_state=0)
    estimator = DecisionTreeClassifier(max_features=1, random_state=42)
    first = LabelwiseLabelRanker(estimator, random_state=0).fit(X, y)
    seeds = [estimator.random_state for estimator in first.estimators_]
    assert all(isinstance(seed, int) for seed in seeds)
    assert len(set(seeds)) == len(seeds)
    second = LabelwiseLabelRanker(estimator, n_jobs=2, random_state=0).fit(X, y)
    assert seeds == [estimator.random_state for estimator in second.estimators_]
    assert_array_equal(
        first._predict_position_proba(X), second._predict_position_proba(X)
    )
    assert_array_equal(first.predict(X), second.predict(X))
    other = LabelwiseLabelRanker(estimator, random_state=1).fit(X, y)
    assert seeds != [estimator.random_state for estimator in other.estimators_]
    assert estimator.random_state == 42


@pytest.mark.parametrize("loss", LOSSES)
def test_predict_invariances(loss):
    """Check that the order of the samples and of the labels does not matter.

    The ties of the expected positions or of the costs would be broken in the order
    of the labels, but these random samples leave none.
    """
    X, y = random_ranking_problem(60, 4, missing=0.3, random_state=0)
    X_test = np.random.RandomState(1).normal(size=(30, 2))
    y_pred = LabelwiseLabelRanker(loss=loss).fit(X, y).predict(X_test)

    rng = np.random.RandomState(2)
    samples = rng.permutation(len(X))
    ranker = LabelwiseLabelRanker(loss=loss).fit(X[samples], y[samples])
    assert_array_equal(ranker.predict(X_test), y_pred)
    labels = rng.permutation(y.shape[1])
    ranker = LabelwiseLabelRanker(loss=loss).fit(X, y[:, labels])
    assert_array_equal(ranker.predict(X_test), y_pred[:, labels])


@pytest.mark.parametrize("n_labels", [3, 5])
def test_learns_rankings(n_labels):
    """Check that the rankings of a linear model of the features are learned."""
    X, y = random_ranking_problem(400, n_labels, random_state=0)
    ranker = LabelwiseLabelRanker().fit(X[:300], y[:300])
    dummy = DummyLabelRanker().fit(X[:300], y[:300])
    # The ranker scores at least 0.4 more than the consensus of these rankings,
    # so a margin of 0.2 checks that it learns from the features
    assert ranker.score(X[300:], y[300:]) > dummy.score(X[300:], y[300:]) + 0.2


def _labels_with_few_samples():
    """Build complete rankings whose second label takes each position four times.

    The first label takes the first two positions six times each, and the last
    label the first two positions twice and the last one eight times. A calibrated
    classifier with a five-fold stratified cross-validation cannot be fitted to
    the second label, whose positions all have fewer than five samples, and is
    fitted to the others.
    """
    y = np.array(
        [[1, 2, 3]] * 4 + [[1, 3, 2]] * 2 + [[2, 1, 3]] * 4 + [[2, 3, 1]] * 2,
        dtype=np.float64,
    )
    X = np.random.RandomState(0).rand(len(y), 2)
    return X, y


def test_error_fallback_raise():
    """Check that, by default, the error of the estimator of a label is raised."""
    X, y = _labels_with_few_samples()
    ranker = LabelwiseLabelRanker(CalibratedClassifierCV(SVC()))
    err_msg = "n_splits=5 cannot be greater than the number of members in each class."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        ranker.fit(X, y)


# The last label has positions with fewer samples than the folds, for which the
# stratified cross-validation warns before it fits the calibrated classifier
@pytest.mark.filterwarnings("ignore:The least populated class in y:UserWarning")
def test_error_fallback_prior():
    """Check that the labels whose estimator fails predict the prior of each class."""
    X, y = _labels_with_few_samples()
    ranker = LabelwiseLabelRanker(CalibratedClassifierCV(SVC()), error_fallback="prior")
    warn_msg = (
        "The estimator failed to fit the labels [1], so they predict the relative "
        "frequency of each class in their training data."
    )
    with pytest.warns(FitFailedWarning, match=re.escape(warn_msg)):
        ranker.fit(X, y)
    estimator = ranker.estimators_[1]
    assert isinstance(estimator, DummyClassifier)
    assert estimator.strategy == "prior"
    assert_array_equal(estimator.class_prior_, [1 / 3, 1 / 3, 1 / 3])
    # The labels that the estimator fits are the same as without the fallback
    for label in [0, 2]:
        expected = CalibratedClassifierCV(SVC()).fit(X, y[:, label].astype(np.intp))
        assert_array_equal(
            ranker.estimators_[label].predict_proba(X), expected.predict_proba(X)
        )


def test_error_fallback_all_fail():
    """Check that the estimator has to fit some label, even with the fallback."""
    # The middle label is always second, so its estimator is not tried, and the
    # others take each of their two positions twice
    X = np.random.RandomState(0).rand(4, 2)
    y = [[1, 2, 3], [3, 2, 1], [1, 2, 3], [3, 2, 1]]
    ranker = LabelwiseLabelRanker(CalibratedClassifierCV(SVC()), error_fallback="prior")
    err_msg = "The estimator failed to fit all the 2 labels with more than one class."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        ranker.fit(X, y)
