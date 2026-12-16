import itertools
import re
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import FitFailedWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklr._aggregation.tests import _oracles as _aggregation_oracles
from sklr._distributions.tests import _oracles as _distributions_oracles
from sklr.base import is_partial_label_ranker
from sklr.dummy import DummyLabelRanker, DummyPartialLabelRanker
from sklr.reduction import PairwiseLabelRanker, PairwisePartialLabelRanker
from sklr.reduction._pairwise import _votes
from sklr.utils._estimator_checks import (
    _expected_failed_checks,
    parametrize_with_checks,
)
from sklr.utils._testing import (
    ClassifierSpy,
    random_ranking_problem,
    random_rankings,
    ranker_id,
)

# The partial label ranker gets a seed, because its default estimator, a decision
# tree, breaks the ties between its splits at random
RANKERS = [PairwiseLabelRanker(), PairwisePartialLabelRanker(random_state=0)]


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


def _random_problem(ranker, n_samples, n_labels, *, missing=0.0, random_state=0):
    """Draw a ranking problem for `ranker`, with ties for a partial label ranker."""
    return random_ranking_problem(
        n_samples,
        n_labels,
        ties=is_partial_label_ranker(ranker),
        missing=missing,
        random_state=random_state,
    )


def _missing_pairs_message(ranker, pairs):
    """Build the warning of `ranker` about the pairs of labels without data."""
    if is_partial_label_ranker(ranker):
        effect = "their entry of the pair order matrix is 0.5."
    else:
        effect = (
            "the labels of each of them are predicted ahead of each other with "
            "probability 0.5."
        )
    return (
        f"No training ranking of positive weight ranks the pairs of labels {pairs}, "
        f"so {effect}"
    )


def _pair_order_matrices(upper, n_labels):
    """Complete the pair order matrix of each sample from its upper triangle."""
    matrices = np.full((len(upper), n_labels, n_labels), 0.5)
    i, j = np.triu_indices(n_labels, k=1)
    matrices[:, i, j] = upper
    matrices[:, j, i] = 1 - upper
    return matrices


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_pair_training_data(ranker):
    """Check that each pair is fitted to how the samples of positive weight rank it."""
    n_labels = 4
    X, y = _random_problem(ranker, 50, n_labels, missing=0.3)
    sample_weight = np.random.RandomState(1).uniform(0.0, 2.0, size=50)
    sample_weight[:4] = 0.0
    ranker = clone(ranker).set_params(estimator=ClassifierSpy())
    ranker.fit(X, y, sample_weight)
    pairs = list(itertools.combinations(range(n_labels), 2))
    assert len(ranker.estimators_) == len(pairs)
    for (i, j), estimator in zip(pairs, ranker.estimators_):
        rows = [
            s
            for s in range(50)
            if not np.isnan(y[s, i]) and not np.isnan(y[s, j]) and sample_weight[s] > 0
        ]
        # The class is 1 if the first label is ahead, 0 if both are tied and -1
        # if the first label is behind
        targets = [np.sign(y[s, j] - y[s, i]) for s in rows]
        assert_array_equal(estimator.X_, X[rows])
        assert_array_equal(estimator.y_, targets)
        assert_array_equal(estimator.sample_weight_, sample_weight[rows])
    if is_partial_label_ranker(ranker):
        # The rankings have ties, so some pair is fitted to the three relations
        assert any(len(estimator.classes_) == 3 for estimator in ranker.estimators_)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_samples_without_sample_weight(ranker):
    """Check that, without sample weights, the estimators are fitted without them."""
    X, y = _random_problem(ranker, 30, 3)
    ranker = clone(ranker).set_params(estimator=ClassifierSpy()).fit(X, y)
    for estimator in ranker.estimators_:
        assert estimator.sample_weight_ is None
        assert len(estimator.X_) == 30


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_uninformative_rankings_are_ignored(ranker):
    """Check that rankings of fewer than two labels do not change the estimators."""
    X, y = _random_problem(ranker, 40, 4, missing=0.3)
    expected = clone(ranker).fit(X, y)._predict_pair_order(X)
    rng = np.random.RandomState(1)
    X_extra = rng.normal(size=(6, 2))
    y_extra = np.full((6, 4), np.nan)
    y_extra[:3, 1] = 1.0
    extended = clone(ranker).fit(np.vstack((X, X_extra)), np.vstack((y, y_extra)))
    assert_array_equal(extended._predict_pair_order(X), expected)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_pair_without_data(ranker):
    """Check that a pair never ranked together gets no estimator and one half."""
    X, y = _random_problem(ranker, 40, 3)
    # The first and the last labels are never ranked together
    y[:20, 0] = np.nan
    y[20:, 2] = np.nan
    y[:20, 1:] = rankdata(y[:20, 1:], method="dense", axis=1)
    y[20:, :2] = rankdata(y[20:, :2], method="dense", axis=1)
    warn_msg = _missing_pairs_message(ranker, [(0, 2)])
    with pytest.warns(UserWarning, match=re.escape(warn_msg)):
        ranker = clone(ranker).fit(X, y)
    assert ranker.estimators_[1] is None
    assert_array_equal(ranker._predict_pair_order(X)[:, 1], 0.5)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_label_never_ranked(ranker):
    """Check that a label never ranked gets one half for each of its pairs.

    The label ranker gives it half a vote from each other label, and the partial
    label ranker ties it in the last bucket.
    """
    X, y = _random_problem(ranker, 30, 3)
    y = np.column_stack((y, np.full(30, np.nan)))
    warn_msg = _missing_pairs_message(ranker, [(0, 3), (1, 3), (2, 3)])
    with pytest.warns(UserWarning, match=re.escape(warn_msg)):
        ranker = clone(ranker).fit(X, y)
    upper = ranker._predict_pair_order(X)
    # The pairs of the last label are the last of each row of the upper triangle
    assert_array_equal(upper[:, [2, 4, 5]], 0.5)
    if is_partial_label_ranker(ranker):
        y_pred = ranker.predict(X)
        assert np.all(y_pred[:, 3] == y_pred[:, :3].max(axis=1) + 1)
    else:
        assert_array_equal(_votes(upper, 4)[:, 3], 1.5)


@pytest.mark.parametrize(
    "ranker, ranking, expected",
    [
        pytest.param(
            PairwiseLabelRanker(), [1, 2, 3], [1.0, 1.0, 1.0], id="label-ahead"
        ),
        pytest.param(
            PairwiseLabelRanker(), [3, 1, 2], [0.0, 0.0, 1.0], id="label-behind"
        ),
        pytest.param(
            PairwisePartialLabelRanker(random_state=0),
            [1, 2, 2],
            [1.0, 1.0, 0.5],
            id="partial-ahead",
        ),
        pytest.param(
            PairwisePartialLabelRanker(random_state=0),
            [2, 2, 1],
            [0.5, 0.0, 0.0],
            id="partial-tied",
        ),
    ],
)
def test_pair_with_one_relation(ranker, ranking, expected):
    """Check that a pair always ranked in the same way predicts that relation."""
    X = np.random.RandomState(0).normal(size=(30, 2))
    y = np.tile(np.array(ranking, dtype=np.float64), (30, 1))
    # The only ranking that reverses the others has no weight
    y[0] = y[0].max() + 1 - y[0]
    sample_weight = np.ones(30)
    sample_weight[0] = 0.0
    ranker = clone(ranker).fit(X, y, sample_weight)
    assert_array_equal(ranker._predict_pair_order(X), np.tile(expected, (30, 1)))
    assert_array_equal(ranker.predict(X), np.tile(ranking, (30, 1)))


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_estimator_without_sample_weight(ranker):
    """Check that sample weights require an estimator that supports them."""
    X, y = _random_problem(ranker, 20, 3)
    estimator = KNeighborsClassifier()
    ranker = clone(ranker).set_params(estimator=estimator)
    err_msg = f"The estimator {estimator!r} does not support sample weights."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        ranker.fit(X, y, np.ones(20))
    # Without sample weights, it is fitted
    ranker.fit(X, y)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.parametrize(
    "estimator, atol",
    [
        # The solver stops at a tolerance on the gradient, so the models agree up
        # to the precision that it allows
        (LogisticRegression(tol=1e-10), 1e-6),
        # The splits of a tree only depend on the total weight of its samples
        (DecisionTreeClassifier(), 0.0),
    ],
    ids=["logistic_regression", "decision_tree"],
)
@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_integer_sample_weight_repeats_samples(ranker, estimator, atol, missing):
    """Check that an integer sample weight is the same as repeating the sample."""
    X, y = _random_problem(ranker, 40, 4, missing=missing)
    sample_weight = np.random.RandomState(1).randint(0, 3, size=40)
    ranker = clone(ranker).set_params(estimator=estimator, random_state=0)
    weighted = clone(ranker).fit(X, y, sample_weight)
    repeated = clone(ranker).fit(
        np.repeat(X, sample_weight, axis=0), np.repeat(y, sample_weight, axis=0)
    )
    assert_allclose(
        weighted._predict_pair_order(X),
        repeated._predict_pair_order(X),
        rtol=0,
        atol=atol,
    )


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.parametrize("n_jobs", [2, -1])
def test_n_jobs(ranker, n_jobs):
    """Check that the number of jobs does not change the predictions."""
    X, y = _random_problem(ranker, 60, 5, missing=0.3)
    expected = clone(ranker).fit(X, y)
    parallel = clone(ranker).set_params(n_jobs=n_jobs).fit(X, y)
    assert_array_equal(parallel._predict_pair_order(X), expected._predict_pair_order(X))
    assert_array_equal(parallel.predict(X), expected.predict(X))


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_dtypes(ranker):
    """Check that float32 data gives the same predictions as float64 data."""
    X, y = _random_problem(ranker, 60, 5, missing=0.3)
    expected = clone(ranker).fit(X, y).predict(X)
    X32 = X.astype(np.float32)
    assert_array_equal(clone(ranker).fit(X32, y).predict(X32), expected)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_random_state(ranker):
    """Check that each pair gets its own seed, so that the results are reproducible.

    The seeds replace that of the estimator, which is left unchanged, and do not
    depend on the number of jobs.
    """
    X, y = _random_problem(ranker, 60, 4, missing=0.3)
    estimator = DecisionTreeClassifier(max_features=1, random_state=42)
    ranker = clone(ranker).set_params(estimator=estimator, random_state=0)
    first = clone(ranker).fit(X, y)
    seeds = [estimator.random_state for estimator in first.estimators_]
    assert all(isinstance(seed, int) for seed in seeds)
    assert len(set(seeds)) == len(seeds)
    second = clone(ranker).set_params(n_jobs=2).fit(X, y)
    assert seeds == [estimator.random_state for estimator in second.estimators_]
    assert_array_equal(first._predict_pair_order(X), second._predict_pair_order(X))
    assert_array_equal(first.predict(X), second.predict(X))
    other = clone(ranker).set_params(random_state=1).fit(X, y)
    assert seeds != [estimator.random_state for estimator in other.estimators_]
    assert estimator.random_state == 42


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_predict_invariances(ranker):
    """Check that the order of the samples and of the labels does not matter.

    The prediction does not depend on the order of the training samples, and the
    pair order matrix of permuted labels is the permuted one. A logistic regression
    finds the same model of a pair whose classes are swapped, while a tree could
    break the ties between its splits differently.
    """
    X, y = _random_problem(ranker, 60, 4)
    X_test = np.random.RandomState(1).normal(size=(30, 2))
    ranker = clone(ranker).set_params(estimator=LogisticRegression())
    expected = clone(ranker).fit(X, y)
    y_pred = expected.predict(X_test)

    rng = np.random.RandomState(2)
    samples = rng.permutation(len(X))
    assert_array_equal(
        clone(ranker).fit(X[samples], y[samples]).predict(X_test), y_pred
    )
    labels = rng.permutation(y.shape[1])
    permuted = clone(ranker).fit(X, y[:, labels])
    matrices = _pair_order_matrices(expected._predict_pair_order(X_test), 4)
    # The solver adds up the samples of a swapped pair in another order, so the
    # entries agree up to rounding errors
    assert_allclose(
        _pair_order_matrices(permuted._predict_pair_order(X_test), 4),
        matrices[:, labels][:, :, labels],
        rtol=0,
        atol=1e-12,
    )
    if not is_partial_label_ranker(ranker):
        # The ties of the votes would be broken in the order of the labels, but
        # these random samples leave none. The Bucket Pivot Algorithm of the
        # partial label ranker breaks the ties of its pivots in that order too,
        # which they do not avoid
        assert_array_equal(permuted.predict(X_test), y_pred[:, labels])


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.parametrize("n_labels", [3, 5])
def test_learns_rankings(ranker, n_labels):
    """Check that the rankings of a linear model of the features are learned."""
    X, y = _random_problem(ranker, 400, n_labels)
    ranker = clone(ranker).set_params(estimator=LogisticRegression())
    ranker.fit(X[:300], y[:300])
    if is_partial_label_ranker(ranker):
        dummy = DummyPartialLabelRanker()
    else:
        dummy = DummyLabelRanker()
    dummy.fit(X[:300], y[:300])
    # The rankers score at least 0.24 more than the consensus of these rankings,
    # so a margin of 0.15 checks that they learn from the features
    assert ranker.score(X[300:], y[300:]) > dummy.score(X[300:], y[300:]) + 0.15


def _pairs_with_few_samples(ranker, n_first):
    """Draw rankings whose pairs with the third label show each order only twice.

    The first `n_first` rankings only rank the first two labels, and show each
    relation of the pair (ahead and behind, and tied for a partial label ranker)
    the same number of times, and the last four are complete. A calibrated
    classifier with a five-fold stratified cross-validation cannot be fitted to
    the pairs with the third label, of four samples.
    """
    if is_partial_label_ranker(ranker):
        partial = [[1, 1, np.nan], [1, 2, np.nan], [2, 1, np.nan]]
    else:
        partial = [[1, 2, np.nan], [2, 1, np.nan]]
    complete = [[1, 2, 3], [3, 2, 1], [1, 2, 3], [3, 2, 1]]
    y = np.array(partial * (n_first // len(partial)) + complete, dtype=np.float64)
    X = np.random.RandomState(0).rand(len(y), 2)
    return X, y


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_error_fallback_raise(ranker):
    """Check that, by default, the error of the estimator of a pair is raised."""
    X, y = _pairs_with_few_samples(ranker, 18)
    ranker = clone(ranker).set_params(estimator=CalibratedClassifierCV(SVC()))
    err_msg = "Cannot have number of splits n_splits=5 greater than the number of"
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        ranker.fit(X, y)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_error_fallback_prior(ranker):
    """Check that the pairs whose estimator fails predict the prior of each class."""
    X, y = _pairs_with_few_samples(ranker, 18)
    ranker = clone(ranker).set_params(
        estimator=CalibratedClassifierCV(SVC()), error_fallback="prior"
    )
    warn_msg = (
        "The estimator failed to fit the pairs of labels [(0, 2), (1, 2)], so they "
        "predict the relative frequency of each class in their training data."
    )
    with pytest.warns(FitFailedWarning, match=re.escape(warn_msg)):
        ranker.fit(X, y)
    assert isinstance(ranker.estimators_[0], CalibratedClassifierCV)
    for estimator in ranker.estimators_[1:]:
        assert isinstance(estimator, DummyClassifier)
        assert estimator.strategy == "prior"
        assert_array_equal(estimator.class_prior_, [0.5, 0.5])
    # The pair that the estimator fits is the same as without the fallback
    target = np.sign(y[:, 1] - y[:, 0]).astype(np.intp)
    expected = CalibratedClassifierCV(SVC()).fit(X, target)
    assert_array_equal(
        ranker.estimators_[0].predict_proba(X), expected.predict_proba(X)
    )


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_error_fallback_all_fail(ranker):
    """Check that the estimator has to fit some pair, even with the fallback."""
    X, y = _pairs_with_few_samples(ranker, 0)
    ranker = clone(ranker).set_params(
        estimator=CalibratedClassifierCV(SVC()), error_fallback="prior"
    )
    err_msg = (
        "The estimator failed to fit all the 3 pairs of labels with more than one "
        "class."
    )
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        ranker.fit(X, y)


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


@pytest.mark.parametrize("n_labels", [2, 3, 5])
def test_votes(n_labels):
    """Check that the votes sum the valued preference relation, as many as pairs."""
    n_pairs = n_labels * (n_labels - 1) // 2
    proba = np.random.RandomState(0).rand(20, n_pairs)
    votes = _votes(proba, n_labels)
    # The votes add up the same probabilities in another order
    assert_allclose(votes, _naive_votes(proba, n_labels), rtol=1e-12)
    assert_allclose(votes.sum(axis=1), n_pairs, rtol=1e-12)


def _random_distribution(n_labels, rng):
    """Draw a probability for each ranking of the labels, with many of them zero."""
    rankings = np.array(list(itertools.permutations(range(1, n_labels + 1))))
    proba = rng.rand(len(rankings)) * (rng.rand(len(rankings)) < 0.5)
    proba[rng.randint(len(rankings))] += 0.1
    return rankings, proba / proba.sum()


def _pairwise_marginals(rankings, proba):
    """Compute the probability that the first label of each pair i < j is ahead."""
    i, j = np.triu_indices(rankings.shape[1], k=1)
    return proba @ (rankings[:, i] < rankings[:, j])


@pytest.mark.parametrize("n_labels", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(10))
def test_voting_minimizes_expected_spearman_distance(n_labels, seed):
    """Check Theorem 3 of [hullermeier_label_2008] by brute force over the rankings.

    With the true pairwise probabilities, the ranking of the votes minimizes the
    expected sum of squared differences of the positions, and the expected
    position of each label is n minus its votes (Lemma 3).
    """
    rankings, proba = _random_distribution(n_labels, np.random.RandomState(seed))
    votes = _votes(_pairwise_marginals(rankings, proba)[np.newaxis], n_labels)[0]
    # Lemma 3 holds up to the rounding of the sums of the probabilities
    assert_allclose(n_labels - votes, proba @ rankings, rtol=1e-12)
    expected_loss = [
        proba @ np.sum((rankings - candidate) ** 2, axis=1) for candidate in rankings
    ]
    ranking = rankdata(-votes, method="ordinal")
    loss = proba @ np.sum((rankings - ranking) ** 2, axis=1)
    # The losses of rankings that tie are equal up to rounding errors
    assert loss <= min(expected_loss) + 1e-12


@pytest.mark.parametrize("n_labels", [3, 4, 6])
def test_voting_on_frequencies_is_borda(n_labels):
    """Check Section 5.4 of [hullermeier_label_2008]: voting on frequencies is Borda."""
    # The frequencies are multiples of 1 / 16, so the votes are exact and the
    # ties of the Borda count are ties of the votes
    rankings = random_rankings(16, n_labels, random_state=0)
    frequencies = _pairwise_marginals(rankings, np.full(16, 1 / 16))
    votes = _votes(frequencies[np.newaxis], n_labels)[0]
    borda = np.sum(n_labels - rankings, axis=0)
    assert_array_equal(votes * 16, borda)
    ranking = rankdata(-votes, method="ordinal")
    assert_array_equal(ranking, _distributions_oracles.rank_by_scores(borda))


@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_label_ranker_predict_oracle(missing):
    """Check that the prediction sorts the labels by the votes of the estimators."""
    n_labels = 5
    X, y = random_ranking_problem(60, n_labels, missing=missing, random_state=0)
    ranker = PairwiseLabelRanker().fit(X, y)
    proba = np.column_stack(
        [estimator.predict_proba(X)[:, 1] for estimator in ranker.estimators_]
    )
    expected = [
        _distributions_oracles.rank_by_scores(votes)
        for votes in _naive_votes(proba, n_labels)
    ]
    assert_array_equal(ranker.predict(X), expected)


def test_label_ranker_equal_votes_keep_the_order_of_the_labels():
    """Check that labels with the same votes are ranked by their index."""
    X, y = random_ranking_problem(30, 4, random_state=0)
    ranker = PairwiseLabelRanker(DummyClassifier(strategy="uniform")).fit(X, y)
    # The uniform strategy predicts a probability of 0.5 for both classes
    assert_array_equal(ranker.predict(X), np.tile([1, 2, 3, 4], (30, 1)))


def test_label_ranker_rankings_with_ties():
    """Check that the label ranker rejects rankings with ties."""
    X, y = random_ranking_problem(20, 3, random_state=0)
    y[0] = [1, 1, 2]
    err_msg = "Expected rankings without ties in y, got y[0] = [1. 1. 2.]."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        PairwiseLabelRanker().fit(X, y)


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


def _naive_predict(matrices, items):
    """Order each pair order matrix by the oracle of the Bucket Pivot Algorithm.

    The entries are ratios of small counts, which the fractions recover exactly.
    """
    return [
        _aggregation_oracles.aggregate_matrix(
            [[Fraction(x).limit_denominator(1000) for x in row] for row in matrix],
            items,
        )
        for matrix in matrices
    ]


@pytest.mark.parametrize("missing", [0.0, 0.3])
@pytest.mark.parametrize("max_depth", [1, 3])
def test_partial_label_ranker_predict_oracle(missing, max_depth):
    """Check that the prediction orders the pair order matrix of the probabilities."""
    n_labels = 5
    X, y = random_ranking_problem(
        80, n_labels, ties=True, missing=missing, random_state=0
    )
    estimator = DecisionTreeClassifier(max_depth=max_depth)
    ranker = PairwisePartialLabelRanker(estimator, random_state=0).fit(X, y)
    matrices = _naive_pair_order(ranker, X, n_labels)
    upper = ranker._predict_pair_order(X)
    # The entries add up the same probabilities, the halves of the ties included
    assert_allclose(upper, matrices[:, *np.triu_indices(n_labels, k=1)], rtol=1e-12)
    expected = _naive_predict(matrices, range(n_labels))
    assert_array_equal(ranker.predict(X), expected)


@pytest.mark.parametrize("missing", [0.0, 0.4])
def test_partial_label_ranker_prior_is_consensus(missing):
    """Check that, with the prior of each pair, the consensus is predicted.

    The prior of each relation is its weighted frequency among the rankings of the
    pair, so the pair order matrix is that of the training rankings.
    """
    X, y = random_ranking_problem(40, 4, ties=True, missing=missing, random_state=0)
    # The last label is never ranked together with another one
    y = np.column_stack((y, np.full(40, np.nan)))
    y[:5] = [np.nan, np.nan, np.nan, np.nan, 1.0]
    sample_weight = np.random.RandomState(1).randint(0, 3, size=40).astype(float)
    ranker = PairwisePartialLabelRanker(DummyClassifier(strategy="prior"))
    warn_msg = _missing_pairs_message(ranker, [(0, 4), (1, 4), (2, 4), (3, 4)])
    with pytest.warns(UserWarning, match=re.escape(warn_msg)):
        ranker.fit(X, y, sample_weight)
    warn_msg = (
        "No training ranking of positive weight ranks the labels [4] together with "
        "another label, so they are tied in a last bucket."
    )
    with pytest.warns(UserWarning, match=re.escape(warn_msg)):
        dummy = DummyPartialLabelRanker().fit(X, y, sample_weight)
    assert_array_equal(ranker.predict(X), dummy.predict(X))
    assert np.all(ranker.predict(X)[:, -1] == ranker.predict(X).max(axis=1))


def test_partial_label_ranker_pair_with_missing_relations():
    """Check that a relation that a pair never shows gets a probability of zero."""
    X = np.random.RandomState(0).normal(size=(40, 2))
    # The first label is never tied with the others, which are always tied
    y = np.where(np.random.RandomState(1).rand(40, 1) < 0.3, [1, 2, 2], [2, 1, 1])
    ranker = PairwisePartialLabelRanker(ClassifierSpy()).fit(X, y)
    assert_array_equal(ranker.estimators_[0].classes_, [-1, 1])
    assert isinstance(ranker.estimators_[2], DummyClassifier)
    upper = ranker._predict_pair_order(X)
    assert_array_equal(upper[:, 0], np.mean(y[:, 0] < y[:, 1]))
    assert_array_equal(upper[:, 2], 0.5)


def test_partial_label_ranker_rankings_without_ties():
    """Check that rankings without ties are bucket orders of single labels."""
    X, y = random_ranking_problem(40, 4, random_state=0)
    ranker = PairwisePartialLabelRanker(ClassifierSpy()).fit(X, y)
    for estimator in ranker.estimators_:
        assert 0 not in estimator.classes_
