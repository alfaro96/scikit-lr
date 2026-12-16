"""Label ranker by reduction to multiclass classification."""

import itertools
import math
from numbers import Integral
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted, validate_data

from sklr.base import LabelRankerMixin
from sklr.reduction._base import (
    _check_estimator_sample_weight,
    _check_fit_failures,
    _clone_estimators,
    _fit_classifier,
)
from sklr.utils._ranking import _validate_data
from sklr.utils._sklearn_compat import HasMethods, Interval, StrOptions, _fit_context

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


def _fit_subset(estimator, X, y, sample_weight, *, error_fallback):
    """Fit the estimator of a subset of labels to the codes of their rankings.

    Only the samples of positive weight are used, and it returns what
    :func:`~sklr.reduction._base._fit_classifier` returns.
    """
    is_used = slice(None) if sample_weight is None else sample_weight > 0
    return _fit_classifier(
        estimator,
        X[is_used],
        _restriction_codes(y[is_used]),
        None if sample_weight is None else sample_weight[is_used],
        error_fallback=error_fallback,
    )


def _predict_codes(estimator, X, out):
    """Write the predicted code of the ranking of a subset of each sample to `out`."""
    out[:] = estimator.predict(X)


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

    error_fallback : {"raise", "prior"}, default="raise"
        What to do if the estimator of a subset of labels raises an error when it
        is fitted, for example because there are too few samples of a class for its
        internal cross-validation. ``"raise"`` raises the error, and ``"prior"``
        warns with a :class:`~sklearn.exceptions.FitFailedWarning` and fits a
        :class:`~sklearn.dummy.DummyClassifier` that predicts the relative
        frequency of each ranking of the subset in its training rankings instead.
        If the estimator fails on all the subsets that it is fitted to, :meth:`fit`
        raises a :class:`ValueError` anyway.

    n_jobs : int, default=None
        Number of jobs to run in parallel to fit the estimators of the subsets of
        labels and to predict with them. ``None`` means 1 unless in a
        ``joblib.parallel_backend`` context. ``-1`` means using all processors. See
        :term:`Glossary <n_jobs>` for more details.

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the estimator of each subset of labels, whose
        ``random_state`` parameters, if any, are set to a seed drawn from it. Pass
        an int for reproducible output across multiple function calls. See
        :term:`Glossary <random_state>`.

    Attributes
    ----------
    estimators_ : list of estimator objects
        Estimator fitted to each subset of labels, in the order of `subsets_`. A
        subset that all the training rankings of positive weight rank in the same
        way, or whose estimator failed to fit if `error_fallback` is ``"prior"``,
        has a :class:`~sklearn.dummy.DummyClassifier` that predicts the relative
        frequency of each ranking.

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
    sklr.neighbors.KNeighborsLabelRanker : Label ranker based on the k-nearest
        neighbors.
    LabelwiseLabelRanker : Label ranker that learns the position of each label
        separately.
    PairwiseLabelRanker : Label ranker that learns the preference between each pair
        of labels.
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

        \\hat{\\pi} = \\arg\\min_{\\pi \\in \\Omega} \\sum_{L \\in \\mathcal{Y}_k}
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
        "error_fallback": [StrOptions({"raise", "prior"})],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        estimator: object | None = None,
        *,
        subset_size: int = 3,
        error_fallback: Literal["raise", "prior"] = "raise",
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.estimator = estimator
        self.subset_size = subset_size
        self.error_fallback = error_fallback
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
            Sample weights, non-negative and not all zero. If ``None``, then samples
            are equally weighted.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X, y = _validate_data(self, X, y, allow_incomplete=False)
        n_labels = y.shape[1]
        if n_labels > MAX_LABELS:
            raise ValueError(
                f"Expected at most {MAX_LABELS} labels in y, because the prediction "
                f"compares all the rankings of the labels, got {n_labels} labels."
            )
        if self.subset_size > n_labels:
            raise ValueError(
                f"Expected subset_size to be at most the number of labels, "
                f"{n_labels}, got subset_size={self.subset_size}."
            )
        estimator = self.estimator
        if estimator is None:
            estimator = DecisionTreeClassifier()
        sample_weight = _check_estimator_sample_weight(estimator, sample_weight, X)
        self.subsets_ = np.array(
            list(itertools.combinations(range(n_labels), self.subset_size)),
            dtype=np.intp,
        )
        estimators = _clone_estimators(estimator, len(self.subsets_), self.random_state)
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_subset)(
                subset_estimator,
                X,
                y[:, labels],
                sample_weight,
                error_fallback=self.error_fallback,
            )
            for subset_estimator, labels in zip(estimators, self.subsets_)
        )
        subsets = [tuple(int(label) for label in labels) for labels in self.subsets_]
        self.estimators_ = _check_fit_failures(results, subsets, "subsets of labels")
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict the rankings for the provided data.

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
        candidates, codes = _candidate_codes(self.subsets_, n_labels)
        return _aggregate(self._predict_subset_codes(X), candidates, codes)

    def _predict_subset_codes(self, X):
        """Predict the code of the ranking of each subset of labels of each sample."""
        predicted = np.empty((X.shape[0], len(self.estimators_)), dtype=np.intp)
        # As in the pairwise rankers, the estimators write their own columns of the
        # shared array
        Parallel(n_jobs=self.n_jobs, require="sharedmem")(
            delayed(_predict_codes)(estimator, X, predicted[:, subset])
            for subset, estimator in enumerate(self.estimators_)
        )
        return predicted
