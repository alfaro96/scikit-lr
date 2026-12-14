"""Multiclass decomposition label ranker."""

import itertools
import math
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted, has_fit_parameter, validate_data

from sklr.base import LabelRankerMixin
from sklr.utils._ranking import _validate_data
from sklr.utils._sklearn_compat import (
    HasMethods,
    Interval,
    _check_sample_weight,
    _fit_context,
    _set_random_states,
)

# The prediction compares the predictions of the subsets with the restrictions of
# every ranking of the labels, and the table of these restrictions for 9 labels
# still fits in memory
MAX_LABELS = 9

# The number of samples times the number of rankings of the labels that are
# compared at once in the prediction, which bounds its memory
_CHUNK_SIZE = 2**22


def _restriction_codes(y):
    """Encode each ranking of a subset of labels as an integer.

    The code of a ranking of :math:`k` labels is the lexicographic index, among the
    :math:`k!` permutations of ``range(k)``, of the order of its labels, so it can be
    used as the class of a classifier.
    """
    order = np.argsort(y, axis=1, kind="stable")
    k = order.shape[1]
    codes = np.zeros(len(order), dtype=np.intp)
    for i in range(k - 1):
        smaller_after = np.sum(order[:, i + 1 :] < order[:, [i]], axis=1)
        codes += smaller_after * math.factorial(k - 1 - i)
    return codes


def _fit_subset(estimator, X, y, sample_weight):
    """Fit the estimator of a subset of labels to the codes of their rankings.

    It returns a :class:`~sklearn.dummy.DummyClassifier` if all the samples of
    positive weight rank the labels in the same way, because many classifiers
    cannot be fitted to a single class.
    """
    is_used = slice(None) if sample_weight is None else sample_weight > 0
    codes = _restriction_codes(y[is_used])
    if np.all(codes == codes[0]):
        estimator = DummyClassifier(strategy="prior")
    kwargs = {} if sample_weight is None else {"sample_weight": sample_weight[is_used]}
    return estimator.fit(X[is_used], codes, **kwargs)


def _candidate_codes(subsets, n_labels):
    """Encode the restrictions of every ranking of the labels to each subset.

    The rankings are the positions of the labels in lexicographic order, so the
    first one of those that tie in the prediction gives the smallest position to
    the first label, then to the second one, and so on.
    """
    candidates = np.array(list(itertools.permutations(range(1, n_labels + 1))))
    n_classes = math.factorial(subsets.shape[1])
    # One contiguous row per subset, which the prediction compares at once
    codes = np.empty(
        (len(subsets), len(candidates)), dtype=np.min_scalar_type(n_classes - 1)
    )
    for subset, labels in enumerate(subsets):
        codes[subset] = _restriction_codes(candidates[:, labels])
    return candidates, codes


def _aggregate(predicted, candidates, codes):
    """Select, for each sample, the ranking that agrees with most of the subsets.

    It maximizes the number of subsets whose predicted ranking is the restriction
    of the ranking, which minimizes the sum of their 0/1 losses, and keeps the first
    one in the order of `candidates` on ties.
    """
    ranking = np.empty((len(predicted), candidates.shape[1]), dtype=np.intp)
    chunk = max(1, _CHUNK_SIZE // len(candidates))
    dtype = np.min_scalar_type(len(codes))
    for start in range(0, len(predicted), chunk):
        stop = start + chunk
        agreements = np.zeros((len(predicted[start:stop]), len(candidates)), dtype)
        for subset, subset_codes in enumerate(codes):
            agreements += subset_codes == predicted[start:stop, subset, np.newaxis]
        ranking[start:stop] = candidates[np.argmax(agreements, axis=1)]
    return ranking


class MulticlassLabelRanker(MetaEstimatorMixin, LabelRankerMixin, BaseEstimator):
    """Label ranker that classifies the rankings of subsets of labels.

    The reduction of label ranking to multiclass classification of
    [brinker_reduction_2019]_ (LR2MC) fits, for each subset of `subset_size`
    labels, a multiclass classifier whose classes are the rankings of those labels,
    and predicts the ranking of all the labels that agrees with the predictions of
    most subsets. The training rankings must be complete.

    Read more in the :ref:`User Guide <multiclass_reduction>`.

    Parameters
    ----------
    estimator : estimator object, default=None
        Multiclass classifier fitted to each subset of labels, which implements
        :term:`fit` and :term:`predict`. Its classes are integers that encode the
        rankings of the labels of the subset. ``None`` means a
        :class:`~sklearn.tree.DecisionTreeClassifier` with its default parameters.
        If `sample_weight` is given, its ``fit`` has to support it.

    subset_size : int, default=3
        Number of labels of each subset, at least two and at most the number of
        labels. With two labels, each subset is a pair of labels, and with all of
        them, a single classifier predicts the ranking.

    n_jobs : int, default=None
        Number of jobs to run in parallel to fit the estimators of the subsets of
        labels. ``None`` means 1 unless in a ``joblib.parallel_backend`` context.
        ``-1`` means using all processors. See :term:`Glossary <n_jobs>` for more
        details.

    random_state : int, RandomState instance or None, default=None
        Controls the random seed given to the estimator of each subset of labels,
        which replaces the ``random_state`` parameters of `estimator`, if it has
        any. Pass an int for reproducible output across multiple function calls.
        See :term:`Glossary <random_state>`.

    Attributes
    ----------
    estimators_ : list of estimator objects
        Estimator fitted to each subset of labels, in the order of `subsets_`,
        with its own random seed if it has a ``random_state`` parameter. A subset
        that all the training rankings of positive weight rank in the same way has
        a :class:`~sklearn.dummy.DummyClassifier` that predicts that ranking.

    subsets_ : ndarray of shape (n_subsets, `subset_size`)
        Indices of the labels of each subset, in increasing order, with the subsets
        in lexicographic order.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

    See Also
    --------
    LabelwiseLabelRanker : Label ranker that learns the position of each label
        separately.
    PairwiseLabelRanker : Label ranker that learns the preference between each
        pair of labels.
    sklr.tree.DecisionTreeLabelRanker : A decision tree label ranker.

    Notes
    -----
    Let :math:`k` be `subset_size`, :math:`\\mathcal{Y}_k` the set of the subsets of
    :math:`k` of the :math:`n` labels, and :math:`\\pi^{(L)}` the restriction of a
    ranking :math:`\\pi` to the labels of a subset :math:`L`, which keeps their
    order. The estimator :math:`f_L` of each subset is fitted to the restrictions
    :math:`\\sigma^{(L)}` of the training rankings, each one encoded as a class, and
    the predicted ranking is

    .. math::

        \\hat\\pi = \\arg\\min_{\\pi \\in \\Omega} \\sum_{L \\in \\mathcal{Y}_k}
        \\ell_{01}\\left(\\pi^{(L)}, f_L(\\boldsymbol{x})\\right),

    where :math:`\\Omega` is the set of the rankings of the labels and
    :math:`\\ell_{01}` is the 0/1 loss, which is zero if both rankings are equal and
    one otherwise, equations (1) and (2) of [brinker_reduction_2019]_. On ties,
    the predicted ranking is the one that gives the smallest position to the first
    label, then to the second one, and so on. With :math:`k = 2`, it is the ranking
    that reverses the fewest predicted pairwise preferences, unlike the weighted
    voting of :class:`PairwiseLabelRanker`, and with :math:`k = n`, the ranking
    predicted by the single classifier.

    The minimum is found by comparing the predictions with the restrictions of all
    the :math:`n!` rankings of the labels, so :meth:`fit` accepts at most 9 labels.
    The number of subsets is :math:`\\binom{n}{k}`, the largest for :math:`k` around
    :math:`n / 2`, and each classifier has up to :math:`k!` classes.

    References
    ----------
    .. [brinker_reduction_2019] K. Brinker and E. Hüllermeier, "A reduction of
       label ranking to multiclass classification", in Machine Learning and
       Knowledge Discovery in Databases (ECML PKDD 2019), Lecture Notes in Computer
       Science, vol. 11908, pp. 204-219, 2019.

    Examples
    --------
    >>> from sklr.reduction import MulticlassLabelRanker
    >>> X = [[0], [1], [2], [3]]
    >>> y = [[1, 2, 3], [2, 1, 3], [1, 2, 3], [3, 1, 2]]
    >>> ranker = MulticlassLabelRanker(subset_size=2, random_state=0).fit(X, y)
    >>> ranker.predict([[0.1], [2.9]])
    array([[1, 2, 3],
           [3, 1, 2]])
    """

    _parameter_constraints: dict = {
        "estimator": [HasMethods(["fit", "predict"]), None],
        "subset_size": [Interval(Integral, 2, None, closed="left")],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        estimator: object | None = None,
        *,
        subset_size: int = 3,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.estimator = estimator
        self.subset_size = subset_size
        self.n_jobs = n_jobs
        self.random_state = random_state

    @_fit_context(
        # MulticlassLabelRanker.estimator is not validated yet
        prefer_skip_nested_validation=False
    )
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Fit an estimator to the rankings of each subset of labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.

        y : array-like of shape (n_samples, n_labels)
            Training rankings, as described in :ref:`ranking_representation`,
            complete and without ties, of at most 9 labels.

        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights, non-negative. ``None`` means that all the samples weigh
            the same.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X, y = _validate_data(self, X, y, allow_incomplete=False)
        n_labels = y.shape[1]
        if n_labels > MAX_LABELS:
            raise ValueError(
                f"MulticlassLabelRanker accepts at most {MAX_LABELS} labels, because "
                "its prediction compares all the rankings of the labels, but got "
                f"{n_labels} labels."
            )
        if self.subset_size > n_labels:
            raise ValueError(
                f"subset_size={self.subset_size} must be at most the number of "
                f"labels, {n_labels}."
            )
        estimator = self.estimator
        if estimator is None:
            estimator = DecisionTreeClassifier()
        if sample_weight is not None:
            if not has_fit_parameter(estimator, "sample_weight"):
                raise ValueError(
                    f"The estimator {estimator!r} does not support sample weights."
                )
            sample_weight = _check_sample_weight(
                sample_weight, X, dtype=np.float64, ensure_non_negative=True
            )
        self.subsets_ = np.array(
            list(itertools.combinations(range(n_labels), self.subset_size)),
            dtype=np.intp,
        )
        random_state = check_random_state(self.random_state)
        estimators = []
        for _ in self.subsets_:
            estimators.append(clone(estimator))
            _set_random_states(estimators[-1], random_state)
        self.estimators_ = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_subset)(subset_estimator, X, y[:, labels], sample_weight)
            for subset_estimator, labels in zip(estimators, self.subsets_)
        )
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict the rankings of the samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.

        Returns
        -------
        y : ndarray of shape (n_samples, n_labels)
            Predicted rankings, complete and without ties, as the positions of the
            labels.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        # Each label is in some subset, and the subsets are in lexicographic order
        n_labels = int(self.subsets_[-1, -1]) + 1
        predicted = np.column_stack(
            [estimator.predict(X) for estimator in self.estimators_]
        ).astype(np.intp)
        candidates, codes = _candidate_codes(self.subsets_, n_labels)
        return _aggregate(predicted, candidates, codes)
