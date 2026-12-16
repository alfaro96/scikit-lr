import re

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

from sklr._aggregation.tests import _oracles as _aggregation_oracles
from sklr._distributions.tests import _oracles as _distributions_oracles
from sklr.base import is_partial_label_ranker
from sklr.dummy import DummyLabelRanker, DummyPartialLabelRanker
from sklr.metrics import kendall_tau_score, tau_x_score
from sklr.utils._estimator_checks import (
    _expected_failed_checks,
    parametrize_with_checks,
)
from sklr.utils._testing import random_rankings, ranker_id

MODELS = ["mallows", "plackett_luce"]

# The examples of the docstrings, with the rankings of four samples of one feature
X_EXAMPLE = [[0], [1], [2], [3]]
Y_EXAMPLE = [[1, 2, 3], [2, 1, 3], [1, 2, 3], [3, 1, 2]]
Y_PARTIAL_EXAMPLE = [[1, 2, 2], [2, 1, 3], [1, 1, 2], [3, 1, 2]]

RANKERS = [
    DummyLabelRanker(),
    DummyLabelRanker(model="plackett_luce"),
    DummyPartialLabelRanker(),
]


@parametrize_with_checks(RANKERS, expected_failed_checks=_expected_failed_checks)
# The checks fit the Plackett-Luce model to rankings that may agree, whose
# estimation then does not converge
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_estimators(estimator, check):
    check(estimator)


def _random_weights(n_samples, random_state):
    """Draw sample weights, some of them zero."""
    sample_weight = random_state.rand(n_samples)
    sample_weight[random_state.rand(n_samples) < 0.2] = 0
    return sample_weight


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("missing", [0, 0.4])
@pytest.mark.parametrize("weighted", [False, True])
# The oracle runs the same iterations of the Plackett-Luce model
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_label_ranker_fit_oracle(model, missing, weighted):
    """Check the consensus against the naive implementations of the models."""
    rng = np.random.RandomState(0)
    y = random_rankings(30, 5, missing=missing, random_state=rng)
    sample_weight = _random_weights(len(y), rng) if weighted else np.ones(len(y))
    X = rng.rand(len(y), 2)

    ranker = DummyLabelRanker(model=model).fit(X, y, sample_weight=sample_weight)

    if model == "mallows":
        expected, _ = _distributions_oracles.estimate_center(y, sample_weight)
    else:
        parameters, _, _ = _distributions_oracles.estimate_parameters(
            y, sample_weight, tol=1e-6, max_iter=1000
        )
        expected = rankdata(-parameters, method="ordinal")
    assert_array_equal(ranker.ranking_, expected)
    assert_array_equal(ranker.predict(rng.rand(7, 2)), np.tile(expected, (7, 1)))


@pytest.mark.parametrize("missing", [0, 0.3])
@pytest.mark.parametrize("weighted", [False, True])
def test_partial_label_ranker_fit_oracle(missing, weighted):
    """Check the consensus against the Bucket Pivot Algorithm in exact arithmetic."""
    rng = np.random.RandomState(0)
    y = random_rankings(30, 5, ties=True, missing=missing, random_state=rng)
    sample_weight = _random_weights(len(y), rng) if weighted else np.ones(len(y))
    X = rng.rand(len(y), 2)

    ranker = DummyPartialLabelRanker().fit(X, y, sample_weight=sample_weight)

    expected = _aggregation_oracles.aggregate_rankings(y, sample_weight)
    assert_array_equal(ranker.ranking_, expected)
    assert_array_equal(ranker.predict(rng.rand(7, 2)), np.tile(expected, (7, 1)))


@pytest.mark.parametrize(
    "ranker, y, expected",
    [
        # The Borda totals are 9, 10 and 5, so the consensus differs from the most
        # frequent ranking, [1, 2, 3]
        (DummyLabelRanker(), Y_EXAMPLE, [2, 1, 3]),
        # The maximum likelihood estimate of the parameters is about 0.349, 0.566
        # and 0.086
        (DummyLabelRanker(model="plackett_luce"), Y_EXAMPLE, [2, 1, 3]),
        # The entries of the pair order matrix are 3/8 for the first two labels,
        # 3/4 for the first and the third and 7/8 for the second and the third. The
        # second label is the pivot, the first one joins its bucket, and the third
        # one goes after it
        (DummyPartialLabelRanker(), Y_PARTIAL_EXAMPLE, [1, 1, 2]),
    ],
)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_consensus_examples(ranker, y, expected):
    """Check the consensus of small examples computed by hand."""
    ranker.fit(X_EXAMPLE, y)
    assert_array_equal(ranker.ranking_, expected)
    assert_array_equal(ranker.predict([[1.1], [2.2]]), [expected, expected])


@pytest.mark.parametrize(
    "ranker, effect, expected",
    [
        # Every label gets the same Borda votes, so they keep their order
        (
            DummyLabelRanker(),
            "their positions are not learned from the training rankings.",
            [1, 2, 3],
        ),
        # Every parameter is the same, so the labels keep their order
        (
            DummyLabelRanker(model="plackett_luce"),
            "their positions are not learned from the training rankings.",
            [1, 2, 3],
        ),
        # All the labels are tied in the last bucket
        (DummyPartialLabelRanker(), "they are tied in a last bucket.", [1, 1, 1]),
    ],
)
def test_label_never_ranked(ranker, effect, expected):
    """Check the warning and the consensus when no label is ranked with another."""
    y = np.full((2, 3), np.nan)
    warn_msg = (
        "No training ranking of positive weight ranks the labels [0, 1, 2] together "
        f"with another label, so {effect}"
    )
    with pytest.warns(UserWarning, match=re.escape(warn_msg)):
        ranker.fit([[0], [1]], y)
    assert_array_equal(ranker.ranking_, expected)


def test_partial_label_ranker_label_never_ranked():
    """Check that a label never ranked goes alone in a last bucket.

    The rankings agree on the order of the other two labels.
    """
    y = [[1, 2, np.nan], [1, 2, np.nan], [1, 2, np.nan]]
    warn_msg = (
        "No training ranking of positive weight ranks the labels [2] together with "
        "another label, so they are tied in a last bucket."
    )
    with pytest.warns(UserWarning, match=re.escape(warn_msg)):
        ranker = DummyPartialLabelRanker().fit([[0], [1], [2]], y)
    assert_array_equal(ranker.ranking_, [1, 2, 3])


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_integer_sample_weight_repeats_samples(ranker):
    """Check that integer weights repeat the samples and zero weights remove them."""
    rng = np.random.RandomState(0)
    y = random_rankings(
        20, 4, ties=is_partial_label_ranker(ranker), missing=0.2, random_state=rng
    )
    X = rng.rand(len(y), 2)
    sample_weight = rng.randint(0, 4, size=len(y))

    expected = clone(ranker).fit(X, y, sample_weight=sample_weight).ranking_
    repeated = np.repeat(np.arange(len(y)), sample_weight)
    assert_array_equal(clone(ranker).fit(X[repeated], y[repeated]).ranking_, expected)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_sample_weight_ones_and_scale(ranker):
    """Check that weights of one are no weights and scaled weights change nothing."""
    rng = np.random.RandomState(0)
    y = random_rankings(
        20, 4, ties=is_partial_label_ranker(ranker), missing=0.2, random_state=rng
    )
    X = rng.rand(len(y), 2)
    sample_weight = rng.randint(0, 4, size=len(y))

    assert_array_equal(
        clone(ranker).fit(X, y).ranking_,
        clone(ranker).fit(X, y, sample_weight=np.ones(len(y))).ranking_,
    )
    assert_array_equal(
        clone(ranker).fit(X, y, sample_weight=sample_weight * 0.37).ranking_,
        clone(ranker).fit(X, y, sample_weight=sample_weight).ranking_,
    )


@pytest.mark.parametrize(
    "ranker",
    [*RANKERS, DummyPartialLabelRanker(strategy="constant", constant=[1, 1, 2])],
    ids=ranker_id,
)
@pytest.mark.parametrize(
    "sample_weight, err_msg",
    [
        ([1, -1, 1, 1], "Negative values in data passed to `sample_weight`"),
        ([0, 0, 0, 0], "Sample weights must contain at least one non-zero number"),
    ],
)
def test_invalid_weights(ranker, sample_weight, err_msg):
    """Check that negative weights and weights that are all zero are rejected."""
    with pytest.raises(ValueError, match=err_msg):
        ranker.fit(X_EXAMPLE, Y_EXAMPLE, sample_weight=sample_weight)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.parametrize(
    "X",
    [
        np.zeros((3, 4, 2)),
        np.array([["a", "b"]] * 3, dtype=object),
        csr_array(np.ones((3, 5))),
        [[np.nan, np.inf]] * 3,
    ],
    ids=["3d", "strings", "sparse", "nan"],
)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_predict_ignores_X(ranker, X):
    """Check that the samples are neither validated nor used but for their number."""
    ranker.fit(X_EXAMPLE, Y_EXAMPLE)
    assert_array_equal(ranker.predict(X), np.tile(ranker.ranking_, (3, 1)))
    assert_array_equal(clone(ranker).fit(X, Y_EXAMPLE[:3]).predict(X).shape, (3, 3))


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_dtypes(ranker):
    """Check that the dtype of the rankings does not change the consensus."""
    y = np.array(Y_EXAMPLE)
    expected = clone(ranker).fit(X_EXAMPLE, y).ranking_
    for dtype in [np.int32, np.float32, np.float64]:
        ranking = clone(ranker).fit(X_EXAMPLE, y.astype(dtype)).ranking_
        assert ranking.dtype == np.intp
        assert_array_equal(ranking, expected)


def test_label_ranker_rankings_with_ties():
    """Check that the label ranker rejects rankings with ties."""
    err_msg = "Expected rankings without ties in y, got y[0] = [1 2 2]."
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        DummyLabelRanker().fit(X_EXAMPLE, Y_PARTIAL_EXAMPLE)


def test_label_ranker_max_iter():
    """Check that the Plackett-Luce model stops at max_iter with a warning.

    The rankings agree, so the maximum likelihood estimate of the Plackett-Luce
    model does not exist.
    """
    ranker = DummyLabelRanker(model="plackett_luce", max_iter=5)
    with pytest.warns(ConvergenceWarning, match="The parameter vector of the"):
        ranker.fit(X_EXAMPLE, [[1, 2, 3]] * 4)
    assert_array_equal(ranker.ranking_, [1, 2, 3])


@pytest.mark.parametrize(
    "ranker, constant",
    [
        (DummyLabelRanker(strategy="constant"), [3, 1, 2]),
        (DummyLabelRanker(strategy="constant"), np.array([3.0, 1.0, 2.0])),
        (DummyPartialLabelRanker(strategy="constant"), [2, 1, 1]),
        (DummyPartialLabelRanker(strategy="constant"), (1, 1, 1)),
    ],
)
def test_constant(ranker, constant):
    """Check that the constant strategy predicts the constant as given."""
    ranker.set_params(constant=constant).fit(X_EXAMPLE, Y_EXAMPLE)
    assert ranker.ranking_.dtype == np.intp
    assert_array_equal(ranker.ranking_, constant)
    assert_array_equal(ranker.predict([[5], [6]]), [constant, constant])
    # The parameter is left as given
    assert ranker.constant is constant


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
def test_consensus_ignores_constant(ranker):
    """Check that the consensus strategy ignores the constant."""
    expected = clone(ranker).fit(X_EXAMPLE, Y_EXAMPLE).ranking_
    ranker = clone(ranker).set_params(constant=[1, 2])
    assert_array_equal(ranker.fit(X_EXAMPLE, Y_EXAMPLE).ranking_, expected)


@pytest.mark.parametrize(
    "ranker",
    [
        DummyLabelRanker(strategy="constant", constant=[3, 1, 2]),
        DummyPartialLabelRanker(strategy="constant", constant=[2, 1, 1]),
    ],
    ids=ranker_id,
)
def test_constant_ignores_weights(ranker):
    """Check that the constant strategy ignores the sample weights."""
    ranker.fit(X_EXAMPLE, Y_EXAMPLE, sample_weight=[0, 1, 2, 3])
    assert_array_equal(ranker.ranking_, ranker.constant)


@pytest.mark.parametrize(
    "ranker, constant, err_msg",
    [
        (
            DummyLabelRanker(strategy="constant"),
            None,
            (
                "The constant ranking has to be given when strategy='constant', got "
                "constant=None."
            ),
        ),
        (
            DummyPartialLabelRanker(strategy="constant"),
            [1, 2],
            "Expected a constant ranking of 3 labels, as y, got constant=[1, 2].",
        ),
        (
            DummyLabelRanker(strategy="constant"),
            [[1, 2, 3]],
            "Expected a constant ranking of 3 labels, as y, got constant=[[1, 2, 3]].",
        ),
        (
            DummyLabelRanker(strategy="constant"),
            [1, 1, 2],
            (
                "Expected a complete ranking without ties as constant, with the "
                "positions of the labels dense from 1, got constant=[1, 1, 2]."
            ),
        ),
        (
            DummyPartialLabelRanker(strategy="constant"),
            [1, np.nan, 2],
            (
                "Expected a complete ranking as constant, with the positions of the "
                "labels dense from 1, got constant=[1, nan, 2]."
            ),
        ),
        (
            DummyPartialLabelRanker(strategy="constant"),
            [1, 3, 3],
            (
                "Expected a complete ranking as constant, with the positions of the "
                "labels dense from 1, got constant=[1, 3, 3]."
            ),
        ),
    ],
)
def test_constant_invalid(ranker, constant, err_msg):
    """Check that a missing or invalid constant ranking is rejected."""
    ranker.set_params(constant=constant)
    with pytest.raises(ValueError, match=re.escape(err_msg)):
        ranker.fit(X_EXAMPLE, Y_EXAMPLE)


@pytest.mark.parametrize(
    "ranker, score",
    [(DummyLabelRanker(), kendall_tau_score), (DummyPartialLabelRanker(), tau_x_score)],
)
def test_score(ranker, score):
    """Check that the score is the metric of the ranker on its predictions."""
    ranker.fit(X_EXAMPLE, Y_EXAMPLE)
    y_pred = np.tile(ranker.ranking_, (len(Y_EXAMPLE), 1))
    assert ranker.score(X_EXAMPLE, Y_EXAMPLE) == score(Y_EXAMPLE, y_pred)


@pytest.mark.parametrize("ranker", RANKERS, ids=ranker_id)
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_n_features_in(ranker):
    """Check that the number of features is kept without the names of the features."""
    ranker.fit(np.zeros((4, 7)), Y_EXAMPLE)
    assert ranker.n_features_in_ == 7
    assert not hasattr(ranker, "feature_names_in_")
