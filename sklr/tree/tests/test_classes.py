import re
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csc_array, csr_array
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.tree import export_graphviz

from sklr._aggregation.tests import _oracles as _aggregation_oracles
from sklr._distributions.tests import _oracles as _distributions_oracles
from sklr.base import is_partial_label_ranker
from sklr.dummy import DummyLabelRanker, DummyPartialLabelRanker
from sklr.tree import DecisionTreeLabelRanker, DecisionTreePartialLabelRanker
from sklr.utils._estimator_checks import (
    _expected_failed_checks,
    parametrize_with_checks,
)
from sklr.utils._testing import random_ranking_problem, random_rankings, ranker_id

# The threshold below which scikit-learn takes an impurity as zero, and an
# impurity decrease as negative
EPSILON = np.finfo(np.float64).eps

CRITERIA = ["disagreements", "distance", "entropy", "gini"]

RANKERS = [
    DecisionTreeLabelRanker(random_state=0),
    DecisionTreePartialLabelRanker(criterion="disagreements", random_state=0),
    DecisionTreePartialLabelRanker(criterion="distance", random_state=0),
    DecisionTreePartialLabelRanker(criterion="entropy", random_state=0),
    DecisionTreePartialLabelRanker(criterion="gini", random_state=0),
]


@parametrize_with_checks(
    [
        DecisionTreeLabelRanker(),
        DecisionTreeLabelRanker(splitter="random", max_depth=3),
        DecisionTreeLabelRanker(max_leaf_nodes=4, ccp_alpha=0.01),
        DecisionTreePartialLabelRanker(),
        DecisionTreePartialLabelRanker(criterion="disagreements", splitter="random"),
        DecisionTreePartialLabelRanker(criterion="distance", max_depth=3),
        DecisionTreePartialLabelRanker(
            criterion="gini", max_leaf_nodes=4, ccp_alpha=0.01
        ),
    ],
    expected_failed_checks=_expected_failed_checks,
)
def test_estimators(estimator, check):
    check(estimator)


def _naive_impurity(y, sample_weight, max_iter=None):
    """Compute the impurity of a node as the docstring describes, label by label."""
    is_ranked = ~np.all(np.isnan(y), axis=0)
    y = y[:, is_ranked]
    n_labels = y.shape[1]
    consistent = all(
        len(
            {
                row[i] < row[j]
                for row in y
                if not np.isnan(row[i]) and not np.isnan(row[j])
            }
        )
        < 2
        for i in range(n_labels)
        for j in range(i + 1, n_labels)
    )
    if n_labels <= 1 or consistent:
        return 0.0
    center, _ = _distributions_oracles.estimate_center(y, sample_weight, max_iter)
    return 1 / (1 + _distributions_oracles.estimate_spread(y, center, sample_weight))


def _naive_center(y, sample_weight, max_iter=None):
    """Estimate the center of a node on its ranked labels, ``nan`` for the others."""
    is_ranked = ~np.all(np.isnan(y), axis=0)
    value = np.full(y.shape[1], np.nan)
    if np.any(is_ranked):
        value[is_ranked], _ = _distributions_oracles.estimate_center(
            y[:, is_ranked], sample_weight, max_iter
        )
    return value


def _naive_value(y, sample_weight, parent_value, max_iter=None):
    """Compute the ranking of a node, completed from that of its parent."""
    value = _naive_center(y, sample_weight, max_iter)
    if parent_value is None:
        value, _ = _distributions_oracles.estimate_center(value[np.newaxis], [1])
    else:
        value = _distributions_oracles.complete_ranking(value, parent_value)
    return value


def _naive_partial_impurity(y, sample_weight, criterion):
    """Compute the impurity of a partial label ranking node, ranking by ranking.

    The relation of each pair in a ranking or in the consensus is ``1``, ``0`` or
    ``-1`` when it puts the first label ahead, ties them or puts the second one
    ahead. The distance of a ranking to the consensus on a pair is the absolute
    difference of their relations, and the consensus is that of the exact
    implementation of the Bucket Pivot Algorithm.
    """
    n_labels = y.shape[1]
    pairs = {}
    for i in range(n_labels):
        for j in range(i + 1, n_labels):
            pairs[i, j] = [
                (np.sign(row[j] - row[i]), weight)
                for row, weight in zip(y, sample_weight)
                if not np.isnan(row[i]) and not np.isnan(row[j])
            ]
    if all(len({relation for relation, _ in pair}) < 2 for pair in pairs.values()):
        return 0.0
    consensus = _aggregation_oracles.aggregate_rankings(y, sample_weight)

    impurity = 0.0
    for (i, j), pair in pairs.items():
        if not pair:
            continue
        total = sum(weight for _, weight in pair)
        expected = np.sign(consensus[j] - consensus[i])
        if criterion == "disagreements":
            impurity += sum(w for r, w in pair if r != expected) / total
        elif criterion == "distance":
            impurity += sum(w * abs(r - expected) for r, w in pair) / total
        else:
            fractions = [
                sum(w for r, w in pair if r == relation) / total
                for relation in [1, 0, -1]
            ]
            if criterion == "entropy":
                pair_impurity = -sum(q * np.log2(q) for q in fractions if q > 0)
            else:
                pair_impurity = 1 - sum(q**2 for q in fractions)
            impurity += pair_impurity / (n_labels * (n_labels - 1) / 2)
    return impurity


def _check_node(
    ranker, X, y, sample_weight, node, rows, parent_value, impurity_of, value_of
):
    """Check a node of a fitted tree, and its descendants, against naive estimates.

    The impurity of the node, computed by `impurity_of` from its rankings and
    weights, whether it is a leaf and its value, computed by `value_of` from them
    and from the value of its parent, are checked from its training samples `rows`.
    Its split must be among the best ones found by trying every threshold between
    consecutive values of every feature.
    """
    tree = ranker.tree_
    total_weight = sample_weight.sum()
    impurity = impurity_of(y[rows], sample_weight[rows])
    # The naive impurity adds up the same terms in another order
    assert_allclose(tree.impurity[node], impurity, rtol=1e-9, atol=1e-12)

    value = value_of(y[rows], sample_weight[rows], parent_value)
    assert_array_equal(tree.value[node, :, 0], value)

    weight = sample_weight[rows].sum()
    splits = []
    for feature in range(X.shape[1]):
        values = np.unique(X[rows, feature])
        for threshold in values[:-1]:
            left = rows[X[rows, feature] <= threshold]
            right = rows[X[rows, feature] > threshold]
            proxy = -(
                sample_weight[left].sum() * impurity_of(y[left], sample_weight[left])
                + sample_weight[right].sum()
                * impurity_of(y[right], sample_weight[right])
            )
            splits.append((proxy, feature, left, right))

    if len(rows) < 2 or impurity <= EPSILON or not splits:
        assert tree.children_left[node] == -1
        return
    best_proxy = max(proxy for proxy, *_ in splits)
    best_improvement = (impurity * weight + best_proxy) / total_weight
    if best_improvement + EPSILON < 0:
        assert tree.children_left[node] == -1
        return

    assert tree.children_left[node] != -1
    feature = tree.feature[node]
    left = rows[X[rows, feature] <= tree.threshold[node]]
    right = rows[X[rows, feature] > tree.threshold[node]]
    chosen = [
        proxy
        for proxy, split_feature, split_left, _ in splits
        if split_feature == feature and np.array_equal(split_left, left)
    ]
    assert len(chosen) == 1
    assert chosen[0] >= best_proxy - 1e-9 * abs(best_proxy)
    for child, child_rows in [
        (tree.children_left[node], left),
        (tree.children_right[node], right),
    ]:
        _check_node(
            ranker,
            X,
            y,
            sample_weight,
            child,
            child_rows,
            value,
            impurity_of,
            value_of,
        )


# With the seed 6 and complete rankings, a node becomes a leaf because its best
# split increases the impurity
@pytest.mark.parametrize("seed", [0, 6])
@pytest.mark.parametrize("missing", [0, 0.3, 0.6])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("max_iter", [100, 1])
# A single iteration leaves the centers of some incomplete rankings unconverged,
# whose spread is then estimated from their last center
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_label_ranker_fit_oracle(seed, missing, weighted, max_iter):
    """Check every node against naive estimates and an exhaustive search of splits.

    The impurity and the ranking of each node are checked against the naive
    estimates. The weights are integers, so that the Borda counts are exact and
    their ties do not depend on rounding.
    """
    rng = np.random.RandomState(seed)
    n_samples, n_labels = 25, 4
    X = rng.rand(n_samples, 2).astype(np.float32)
    y = random_rankings(n_samples, n_labels, missing=missing, random_state=rng)
    sample_weight = (
        rng.randint(1, 4, n_samples).astype(np.float64)
        if weighted
        else np.ones(n_samples)
    )

    ranker = DecisionTreeLabelRanker(random_state=0, max_iter=max_iter)
    ranker.fit(X, y, sample_weight=sample_weight if weighted else None)

    _check_node(
        ranker,
        X,
        y,
        sample_weight,
        0,
        np.arange(n_samples),
        None,
        partial(_naive_impurity, max_iter=max_iter),
        partial(_naive_value, max_iter=max_iter),
    )
    leaves = ranker.apply(X)
    assert_array_equal(ranker.predict(X), ranker.tree_.value[leaves, :, 0])


@pytest.mark.parametrize("criterion", CRITERIA)
@pytest.mark.parametrize("missing", [0, 0.3, 0.6])
@pytest.mark.parametrize("weighted", [False, True])
def test_partial_label_ranker_fit_oracle(criterion, missing, weighted):
    """Check every node against naive estimates and an exhaustive search of splits.

    The impurity is the naive one and the consensus is found in exact arithmetic.
    The weights are integers, so that the entries of the pair order matrices are
    exact.
    """
    rng = np.random.RandomState(0)
    n_samples, n_labels = 25, 4
    X = rng.rand(n_samples, 2).astype(np.float32)
    y = random_rankings(
        n_samples, n_labels, ties=True, missing=missing, random_state=rng
    )
    sample_weight = (
        rng.randint(1, 4, n_samples).astype(np.float64)
        if weighted
        else np.ones(n_samples)
    )

    ranker = DecisionTreePartialLabelRanker(criterion=criterion, random_state=0)
    ranker.fit(X, y, sample_weight=sample_weight if weighted else None)

    _check_node(
        ranker,
        X,
        y,
        sample_weight,
        0,
        np.arange(n_samples),
        None,
        lambda y, sample_weight: _naive_partial_impurity(y, sample_weight, criterion),
        lambda y, sample_weight, _: _aggregation_oracles.aggregate_rankings(
            y, sample_weight
        ),
    )
    leaves = ranker.apply(X)
    assert_array_equal(ranker.predict(X), ranker.tree_.value[leaves, :, 0])


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.parametrize(
    "y",
    [
        # Equal complete rankings
        [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
        # Incomplete rankings that agree with a single complete ranking
        [[1, 2, np.nan], [np.nan, 1, 2], [1, np.nan, 2]],
        # Incomplete rankings that order every pair of labels in the same way,
        # but in a cycle that no complete ranking agrees with
        [[1, 2, np.nan], [np.nan, 1, 2], [2, np.nan, 1]],
        # Rankings of a single label or of none, which warn that no label is
        # ranked together with another one, as test_label_ranker_label_never_ranked
        # and test_partial_label_ranker_label_never_ranked check
        pytest.param(
            [[1, np.nan, np.nan], [np.nan, np.nan, np.nan], [np.nan, 1, np.nan]],
            marks=pytest.mark.filterwarnings("ignore:No training ranking:UserWarning"),
        ),
    ],
)
def test_consistent_rankings_make_a_leaf(ranker, y):
    """Check that rankings that agree on every pair of labels make a pure leaf."""
    ranker = clone(ranker).fit([[0], [1], [2]], y)
    assert ranker.tree_.node_count == 1
    assert ranker.tree_.impurity[0] == 0


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_integer_sample_weight_repeats_samples(ranker):
    """Check that an integer weight is the same as repeating the sample."""
    rng = np.random.RandomState(0)
    X = rng.rand(30, 3)
    y = random_rankings(
        30, 4, ties=is_partial_label_ranker(ranker), missing=0.3, random_state=rng
    )
    sample_weight = rng.randint(0, 4, len(X))

    weighted = clone(ranker).fit(X, y, sample_weight=sample_weight)
    repeated = clone(ranker).fit(
        np.repeat(X, sample_weight, axis=0), np.repeat(y, sample_weight, axis=0)
    )

    assert_array_equal(weighted.tree_.feature, repeated.tree_.feature)
    assert_array_equal(weighted.tree_.threshold, repeated.tree_.threshold)
    # The impurities add up the weights of the samples or the repeated samples
    # one by one, in another order
    assert_allclose(weighted.tree_.impurity, repeated.tree_.impurity, rtol=1e-7)
    assert_array_equal(weighted.tree_.value, repeated.tree_.value)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_sample_weight_ones_and_scale(ranker):
    """Check that weights of one are no weights and that scaling them changes nothing.

    Scaling the weights by a power of two scales the weights of every node exactly,
    so the trees are the same.
    """
    rng = np.random.RandomState(0)
    X = rng.rand(30, 3)
    y = random_rankings(
        30, 4, ties=is_partial_label_ranker(ranker), missing=0.3, random_state=rng
    )
    sample_weight = rng.rand(len(X))

    unweighted = clone(ranker).fit(X, y)
    ones = clone(ranker).fit(X, y, sample_weight=np.ones(len(X)))
    weighted = clone(ranker).fit(X, y, sample_weight=sample_weight)
    scaled = clone(ranker).fit(X, y, sample_weight=4 * sample_weight)

    for first, second in [(unweighted, ones), (weighted, scaled)]:
        assert_array_equal(first.tree_.feature, second.tree_.feature)
        assert_array_equal(first.tree_.threshold, second.tree_.threshold)
        assert_array_equal(first.tree_.impurity, second.tree_.impurity)
        assert_array_equal(first.tree_.value, second.tree_.value)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_predict_invariances(ranker):
    """Check that the predictions ignore the order of the samples and of the labels.

    The weights are random and the leaves have at least ten samples, so that no
    consensus of these samples has exact ties, which the order of the labels would
    break.
    """
    rng = np.random.RandomState(0)
    X, y = random_ranking_problem(
        60, 4, ties=is_partial_label_ranker(ranker), missing=0.2, random_state=rng
    )
    sample_weight = rng.rand(len(X))
    X_test = rng.normal(size=(20, 2))
    ranker = clone(ranker).set_params(min_samples_leaf=10)
    fitted = clone(ranker).fit(X, y, sample_weight=sample_weight)
    y_pred = fitted.predict(X_test)

    samples = rng.permutation(len(X))
    permuted = clone(ranker).fit(
        X[samples], y[samples], sample_weight=sample_weight[samples]
    )
    assert_array_equal(permuted.tree_.threshold, fitted.tree_.threshold)
    assert_array_equal(permuted.predict(X_test), y_pred)
    labels = rng.permutation(y.shape[1])
    permuted = clone(ranker).fit(X, y[:, labels], sample_weight=sample_weight)
    assert_array_equal(permuted.tree_.threshold, fitted.tree_.threshold)
    assert_array_equal(permuted.predict(X_test), y_pred[:, labels])


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_learns_rankings(ranker):
    """Check that the rankings of a linear model of the features are learned."""
    X, y = random_ranking_problem(
        400, 5, ties=is_partial_label_ranker(ranker), random_state=0
    )
    ranker = clone(ranker).set_params(min_samples_leaf=10).fit(X[:300], y[:300])
    if is_partial_label_ranker(ranker):
        baseline = DummyPartialLabelRanker()
        # The trees of every criterion score between 0.15 and 0.25 better than the
        # consensus of all the rankings, which ignores the features
        margin = 0.1
    else:
        baseline = DummyLabelRanker()
        # The tree scores about 0.35 better than the consensus
        margin = 0.2
    baseline.fit(X[:300], y[:300])
    assert ranker.score(X[300:], y[300:]) > baseline.score(X[300:], y[300:]) + margin


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_sparse_int64_indices(ranker):
    """Check that sparse data with 64-bit indices is rejected."""
    X = csc_array(np.eye(3))
    X.indices = X.indices.astype(np.int64)
    X.indptr = X.indptr.astype(np.int64)
    with pytest.raises(ValueError, match=r"No support for np\.int64 index"):
        clone(ranker).fit(X, [[1, 2], [2, 1], [1, 2]])


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_negative_sample_weight(ranker):
    """Check that negative sample weights are rejected."""
    err_msg = "Negative values in data passed to `sample_weight`"
    with pytest.raises(ValueError, match=err_msg):
        clone(ranker).fit([[0], [1]], [[1, 2], [2, 1]], [1, -1])


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.parametrize("splitter", ["best", "random"])
def test_random_state(ranker, splitter):
    """Check that the same random state gives the same tree."""
    rng = np.random.RandomState(0)
    X = rng.rand(40, 4)
    y = random_rankings(
        40, 4, ties=is_partial_label_ranker(ranker), missing=0.2, random_state=rng
    )
    trees = [
        clone(ranker)
        .set_params(splitter=splitter, max_features=2, random_state=1)
        .fit(X, y)
        .tree_
        for _ in range(2)
    ]
    assert_array_equal(trees[0].feature, trees[1].feature)
    assert_array_equal(trees[0].threshold, trees[1].threshold)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_cost_complexity_pruning(ranker):
    """Check that the pruning path is defined and its largest alpha leaves the root."""
    rng = np.random.RandomState(0)
    X = rng.rand(40, 3)
    y = random_rankings(
        40, 4, ties=is_partial_label_ranker(ranker), missing=0.2, random_state=rng
    )
    path = clone(ranker).cost_complexity_pruning_path(X, y)
    assert np.all(np.isfinite(path.ccp_alphas))
    assert np.all(np.diff(path.ccp_alphas) >= 0)
    pruned = clone(ranker).set_params(ccp_alpha=path.ccp_alphas[-1])
    assert pruned.fit(X, y).tree_.node_count == 1


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.parametrize("sparse_container", [csc_array, csr_array])
def test_sparse_equals_dense(ranker, sparse_container):
    """Check that sparse data gives the tree and the predictions of dense data.

    The common checks of sparse data cannot check the predictions of a ranker.
    """
    rng = np.random.RandomState(0)
    X = rng.rand(30, 3)
    X[X < 0.5] = 0
    y = random_rankings(
        30, 4, ties=is_partial_label_ranker(ranker), missing=0.2, random_state=rng
    )
    dense = clone(ranker).fit(X, y)
    sparse = clone(ranker).fit(sparse_container(X), y)
    assert_array_equal(dense.tree_.feature, sparse.tree_.feature)
    assert_array_equal(dense.tree_.threshold, sparse.tree_.threshold)
    assert_array_equal(dense.predict(X), sparse.predict(sparse_container(X)))


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_export_graphviz(ranker):
    """Check that a tree is exported with its criterion."""
    ranker = clone(ranker).fit([[0], [1]], [[1, 2], [2, 1]])
    assert ranker.criterion in export_graphviz(ranker)


def test_label_ranker_predict_example():
    """Check the predictions of a small example computed by hand.

    The first and fourth samples have the same features, so they end in a leaf
    whose Borda counts are 4, 5 and 3. The second and third samples are split from
    them and from each other by the first feature.
    """
    X = [[0, 1, 0], [1, 0, 1], [1, 1, 0], [0, 1, 0]]
    y = [[1, 2, 3], [2, 1, 3], [1, 2, 3], [3, 1, 2]]
    ranker = DecisionTreeLabelRanker(random_state=0).fit(X, y)
    assert_array_equal(ranker.predict(X), [[2, 1, 3], [2, 1, 3], [1, 2, 3], [2, 1, 3]])
    assert ranker.predict(X).dtype == np.intp


def test_label_ranker_pure_children_with_fractional_weights():
    """Check that the consistency of the children does not depend on rounding.

    The rankings of each child are counted, not weighed, to decide whether they are
    consistent. The node adds up the weights of the first three samples in their
    order, and the left child in the order of the feature, which leaves a positive
    rounding error in the weights of the right child, found by subtraction, as if
    one of its rankings ordered the labels as the left child.
    """
    X = [[2], [0], [1], [3], [4]]
    y = [[1, 2, 3], [1, 2, 3], [1, 2, 3], [3, 2, 1], [3, 2, 1]]
    sample_weight = [0.1, 0.2, 0.3, 1, 1]
    ranker = DecisionTreeLabelRanker().fit(X, y, sample_weight=sample_weight)
    assert ranker.tree_.node_count == 3
    assert_array_equal(ranker.tree_.impurity[1:], 0)


def test_label_ranker_spread_zero_impurity_one():
    """Check that rankings that cancel out have a zero spread and an impurity of one.

    A ranking and its reverse with equal weights have a mean Kendall distance of
    n(n - 1)/4 to any center, the expected one of the uniform distribution. The
    features cannot split them.
    """
    ranker = DecisionTreeLabelRanker().fit([[0], [0]], [[1, 2, 3], [3, 2, 1]])
    assert ranker.tree_.node_count == 1
    assert ranker.tree_.impurity[0] == 1


def test_label_ranker_node_completed_from_parent():
    """Check that the ranking of a node is completed from that of its parent.

    The left leaf only ranks the first two labels, and the third label goes to its
    closest extension to the ranking of the root, which puts the third label first.
    Ranking it ahead of both labels disagrees with the root on no pair.
    """
    X = [[0], [0], [1], [1]]
    y = [
        [1, 2, np.nan],
        [1, 2, np.nan],
        [3, 2, 1],
        [3, 2, 1],
    ]
    ranker = DecisionTreeLabelRanker().fit(X, y)
    assert_array_equal(ranker.tree_.value[0, :, 0], [2, 3, 1])
    assert_array_equal(ranker.predict([[0], [1]]), [[2, 3, 1], [3, 2, 1]])


def test_label_ranker_node_ranking_a_single_label():
    """Check that a node that ranks a single label takes the ranking of its parent.

    The rankings of the left child only rank the second label, which does not
    disagree with any ranking.
    """
    X = np.array([[0], [0], [1], [1]], dtype=np.float32)
    y = np.array([[np.nan, 1, np.nan], [np.nan, 1, np.nan], [1, 2, 3], [3, 2, 1]])
    sample_weight = np.ones(len(X))
    ranker = DecisionTreeLabelRanker(random_state=0).fit(X, y)
    _check_node(
        ranker,
        X,
        y,
        sample_weight,
        0,
        np.arange(len(X)),
        None,
        _naive_impurity,
        _naive_value,
    )
    left = ranker.tree_.children_left[0]
    assert ranker.tree_.children_left[left] == -1
    assert_array_equal(ranker.apply(X[:2]), [left, left])
    assert_array_equal(ranker.tree_.value[left], ranker.tree_.value[0])


def test_label_ranker_label_never_ranked():
    """Check the warning and the ranking when a label is never ranked.

    The ranking of the root goes to the closest extension to its own Borda count,
    which puts that label in the middle.
    """
    X = [[0], [0], [1]]
    y = [[1, 2, np.nan], [1, 2, np.nan], [1, 2, np.nan]]
    warn_msg = (
        "No training ranking of positive weight ranks the labels [2] together with "
        "another label, so their positions are not learned from the training "
        "rankings."
    )
    with pytest.warns(UserWarning, match=re.escape(warn_msg)):
        ranker = DecisionTreeLabelRanker().fit(X, y)
    assert_array_equal(ranker.predict(X), [[1, 3, 2]] * 3)


def test_label_ranker_rankings_with_ties():
    """Check that the label ranker rejects rankings with ties."""
    err_msg = "Expected rankings without ties in y, got y[0] = [1 1 2]."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        DecisionTreeLabelRanker().fit([[0], [1]], [[1, 1, 2], [1, 2, 3]])


def test_label_ranker_convergence_warning():
    """Check the warning when the center of some node does not converge.

    With a single iteration, Algorithm 1 cannot confirm the center of a node whose
    incomplete rankings change it.
    """
    rng = np.random.RandomState(1)
    X = rng.rand(30, 2)
    y = random_rankings(30, 5, missing=0.5, random_state=rng)
    warn_msg = r"The center ranking did not converge for \d+ of \d+ nodes: .*max_iter=1"
    with pytest.warns(ConvergenceWarning, match=warn_msg):
        DecisionTreeLabelRanker(max_iter=1, random_state=0).fit(X, y)


@pytest.mark.parametrize(
    "criterion, expected",
    [
        # The consensus of a ranking, its reverse and a ranking that ties both
        # labels ties them, which only the reversed rankings disagree with, at a
        # distance of one each
        ("disagreements", 2 / 3),
        ("distance", 2 / 3),
        ("entropy", np.log2(3)),
        ("gini", 2 / 3),
    ],
)
def test_partial_label_ranker_impurity(criterion, expected):
    """Check the impurity of each criterion on an example computed by hand."""
    ranker = DecisionTreePartialLabelRanker(criterion=criterion)
    ranker.fit([[0], [0], [0]], [[1, 2], [2, 1], [1, 1]])
    assert ranker.tree_.node_count == 1
    assert_allclose(ranker.tree_.impurity[0], expected)
    assert_array_equal(ranker.tree_.value[0, :, 0], [1, 1])


@pytest.mark.parametrize("criterion", CRITERIA)
@pytest.mark.parametrize(
    "y",
    [
        # Equal partial rankings
        [[1, 1, 2], [1, 1, 2], [1, 1, 2]],
        # Incomplete partial rankings that agree with a single bucket order
        [[1, 1, np.nan], [np.nan, 1, 2], [1, np.nan, 2]],
    ],
)
def test_partial_label_ranker_consistent_rankings_make_a_leaf(criterion, y):
    """Check that partial rankings that agree on every pair make a pure leaf."""
    ranker = DecisionTreePartialLabelRanker(criterion=criterion)
    ranker.fit([[0], [1], [2]], y)
    assert ranker.tree_.node_count == 1
    assert ranker.tree_.impurity[0] == 0


def test_partial_label_ranker_label_never_ranked():
    """Check that the labels without information are tied in a last bucket.

    The leaves order the first two labels in opposite ways. The third label is
    only ranked alone, in the right leaf, and the fourth one is never ranked.
    """
    X = [[0], [0], [1], [1]]
    y = [
        [2, 1, np.nan, np.nan],
        [2, 1, np.nan, np.nan],
        [1, 2, np.nan, np.nan],
        [np.nan, np.nan, 1, np.nan],
    ]
    warn_msg = (
        "No training ranking of positive weight ranks the labels [2, 3] together "
        "with another label, so they are tied in a last bucket."
    )
    with pytest.warns(UserWarning, match=re.escape(warn_msg)):
        ranker = DecisionTreePartialLabelRanker().fit(X, y)
    assert ranker.tree_.node_count == 3
    assert_array_equal(ranker.predict([[0], [1]]), [[2, 1, 3, 3], [1, 2, 3, 3]])


def test_partial_label_ranker_accepts_label_rankings():
    """Check that rankings without ties are bucket orders of one label per bucket."""
    rng = np.random.RandomState(0)
    X = rng.rand(20, 2)
    y = random_rankings(20, 4, random_state=rng)
    ranker = DecisionTreePartialLabelRanker(random_state=0).fit(X, y)
    assert_array_equal(ranker.predict(X), y)
    assert ranker.predict(X).dtype == np.intp


def test_partial_label_ranker_right_child_without_rounding_error():
    """Check that a rounding error is not taken as information about a label.

    The node adds up the weights of the first three samples in their order, and the
    left child in the order of the feature, which leaves a positive rounding error
    in the weight of the rankings of the right child that tie the third label with
    the others, although none of its rankings ranks it. Taken as information, it
    would make that label the pivot of the consensus of the right child, which
    would then tie the first two labels, and their disagreements would be one
    instead of the fraction of rankings that reverse them.
    """
    X = [[2], [0], [1], [3], [4], [5], [6], [7]]
    y = [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
        [1, 2, np.nan],
        [1, 2, np.nan],
        [1, 2, np.nan],
        [1, 2, np.nan],
        [2, 1, np.nan],
    ]
    sample_weight = [0.1, 0.2, 0.3, 1, 1, 1, 1, 1]
    ranker = DecisionTreePartialLabelRanker(criterion="disagreements", max_depth=1)
    ranker.fit(X, y, sample_weight=sample_weight)
    assert_array_equal(ranker.apply([[2], [3]]), [1, 2])
    assert_allclose(ranker.tree_.impurity[2], 1 / 5)
