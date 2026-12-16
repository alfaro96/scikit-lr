"""Pairwise decomposition label ranker and partial label ranker."""

import math
import warnings
from numbers import Integral
from typing import Literal, Self

import numpy as np
from joblib import effective_n_jobs
from numpy.typing import ArrayLike
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted, validate_data

from sklr._aggregation.bucket_pivot import aggregate_matrices_batch
from sklr.base import LabelRankerMixin, PartialLabelRankerMixin
from sklr.reduction._base import (
    _check_estimator_sample_weight,
    _check_fit_failures,
    _clone_estimators,
    _fit_classifier,
)
from sklr.utils._ranking import _validate_data
from sklr.utils._sklearn_compat import HasMethods, StrOptions, _fit_context


def _fit_pair(estimator, X, first, second, sample_weight, *, error_fallback):
    """Fit the estimator of a pair of labels to how the first one is ranked.

    The class is ``1`` if the first label is ahead of the second one, ``0`` if both
    are tied and ``-1`` if it is behind, and only the samples of positive weight
    that rank both labels are used. It returns ``None``, ``None`` and ``False`` if
    there is no such sample, and what :func:`~sklr.reduction._base._fit_classifier`
    returns otherwise.
    """
    is_known = ~np.isnan(first) & ~np.isnan(second)
    if sample_weight is not None:
        is_known &= sample_weight > 0
    if not np.any(is_known):
        return None, None, False
    return _fit_classifier(
        estimator,
        X[is_known],
        np.sign(second[is_known] - first[is_known]).astype(np.intp),
        None if sample_weight is None else sample_weight[is_known],
        error_fallback=error_fallback,
    )


def _pair_order_entries(estimator, X, out):
    """Write :math:`C(y_i, y_j)` of a pair of labels for each sample into `out`.

    It is the probability that the first label is ahead of the second one plus
    half the probability that both are tied, equation (3) of
    [alfaro_pairwise_2023], which is the probability that the first label is ahead
    without ties. A relation that the pair never shows in training is not a class
    of its estimator, and gets a probability of zero.
    """
    if estimator is None:
        out[:] = 0.5
        return
    proba = estimator.predict_proba(X)
    out[:] = proba[:, estimator.classes_ == 1].sum(axis=1)
    out += 0.5 * proba[:, estimator.classes_ == 0].sum(axis=1)


def _n_labels(n_pairs):
    """Number of labels of n_labels * (n_labels - 1) / 2 pairs."""
    return (1 + math.isqrt(1 + 8 * n_pairs)) // 2


def _votes(proba, n_labels):
    """Sum, for each label, the probabilities that it is ahead of the other labels.

    `proba` holds the probability that the first label of each pair is ahead of the
    second one, with the pairs ordered as :func:`numpy.triu_indices` gives them.
    """
    first, second = np.triu_indices(n_labels, k=1)
    identity = np.eye(n_labels)
    return proba @ identity[first] + (1 - proba) @ identity[second]


class _BasePairwiseRanker(MetaEstimatorMixin, BaseEstimator):
    """Common code of the pairwise rankers.

    The subclasses set `_allow_ties`, whether the training rankings may have ties,
    `_default_estimator`, the class of the estimator when `estimator` is ``None``,
    and `_missing_effect`, the end of the warning about the pairs of labels without
    training data.
    """

    _parameter_constraints: dict = {
        "estimator": [HasMethods(["fit", "predict_proba"]), None],
        "error_fallback": [StrOptions({"raise", "prior"})],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        estimator: object | None = None,
        *,
        error_fallback: Literal["raise", "prior"] = "raise",
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.estimator = estimator
        self.error_fallback = error_fallback
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _fit_pairs(self, X, y, sample_weight):
        """Fit an estimator to each pair of labels, in the order of ``triu_indices``.

        It warns with a :class:`UserWarning` about the pairs that no sample of
        positive weight ranks, whose estimator is ``None``.
        """
        X, y = _validate_data(self, X, y, allow_ties=self._allow_ties)
        estimator = self.estimator
        if estimator is None:
            estimator = self._default_estimator()
        sample_weight = _check_estimator_sample_weight(estimator, sample_weight, X)
        pairs = [(int(i), int(j)) for i, j in zip(*np.triu_indices(y.shape[1], k=1))]
        estimators = _clone_estimators(estimator, len(pairs), self.random_state)
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_pair)(
                pair_estimator,
                X,
                y[:, i],
                y[:, j],
                sample_weight,
                error_fallback=self.error_fallback,
            )
            for pair_estimator, (i, j) in zip(estimators, pairs)
        )
        self.estimators_ = _check_fit_failures(results, pairs, "pairs of labels")
        missing = [
            pair for pair, fitted in zip(pairs, self.estimators_) if fitted is None
        ]
        if missing:
            warnings.warn(
                "No training ranking of positive weight ranks the pairs of labels "
                f"{missing}, so {self._missing_effect}",
                UserWarning,
            )
        return self

    def _predict_pair_order(self, X):
        """Predict the entries :math:`C(y_i, y_j)`, with :math:`i < j`, of each sample.

        The pairs are columns, in the order of :func:`numpy.triu_indices`.
        """
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        upper = np.empty((X.shape[0], len(self.estimators_)))
        # Each estimator writes its own column, so they share the array, and the
        # threads avoid copying the samples to other processes
        Parallel(n_jobs=self.n_jobs, require="sharedmem")(
            delayed(_pair_order_entries)(estimator, X, upper[:, pair])
            for pair, estimator in enumerate(self.estimators_)
        )
        return upper


class PairwiseLabelRanker(LabelRankerMixin, _BasePairwiseRanker):
    """Label ranker that learns the preference between each pair of labels.

    The ranking by pairwise comparison of [hullermeier_label_2008]_ fits, for each
    pair of labels, a probabilistic classifier that predicts the probability that
    the first label is ahead of the second one, and ranks the labels by the sum of
    the probabilities that each one is ahead of the others (weighted voting). The
    training rankings may be incomplete, and each one is only used for the pairs
    of labels that it ranks.

    Read more in the :ref:`User Guide <pairwise_comparison>`.

    Parameters
    ----------
    estimator : estimator object, default=None
        Probabilistic binary classifier fitted to each pair of labels, which
        implements :term:`fit` and :term:`predict_proba`. Its class ``1`` means that
        the first label of the pair is ahead of the second one, and its class ``-1``
        that it is behind. ``None`` means a
        :class:`~sklearn.linear_model.LogisticRegression` with its default
        parameters. If `sample_weight` is given, its ``fit`` has to support it.

    error_fallback : {"raise", "prior"}, default="raise"
        What to do if the estimator of a pair of labels raises an error when it is
        fitted, for example because there are too few samples of a class for its
        internal cross-validation. ``"raise"`` raises the error, and ``"prior"``
        warns with a :class:`~sklearn.exceptions.FitFailedWarning` and fits a
        :class:`~sklearn.dummy.DummyClassifier` that predicts the relative
        frequency of each order of the pair in its training rankings instead. If
        the estimator fails on all the pairs that it is fitted to, :meth:`fit`
        raises a :class:`ValueError` anyway.

    n_jobs : int, default=None
        Number of jobs to run in parallel to fit the estimators of the pairs of
        labels and to predict with them. ``None`` means 1 unless in a
        ``joblib.parallel_backend`` context. ``-1`` means using all processors. See
        :term:`Glossary <n_jobs>` for more details.

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the estimator of each pair of labels, whose
        ``random_state`` parameters, if any, are set to a seed drawn from it. Pass
        an int for reproducible output across multiple function calls. See
        :term:`Glossary <random_state>`.

    Attributes
    ----------
    estimators_ : list of estimator objects or None
        Estimator fitted to each pair of labels :math:`y_i` and :math:`y_j`, with
        :math:`i < j`, in the order of :func:`numpy.triu_indices`, or ``None`` for a
        pair that no training ranking of positive weight ranks, whose labels are
        predicted ahead of each other with probability ``0.5``. A pair that all
        those rankings order in the same way, or whose estimator failed to fit if
        `error_fallback` is ``"prior"``, has a
        :class:`~sklearn.dummy.DummyClassifier` that predicts the relative
        frequency of each order.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

    See Also
    --------
    PairwisePartialLabelRanker : Partial label ranker that learns the relation
        between each pair of labels.
    sklr.neighbors.KNeighborsLabelRanker : Label ranker based on the k-nearest
        neighbors.
    LabelwiseLabelRanker : Label ranker that learns the position of each label
        separately.
    MulticlassLabelRanker : Label ranker that classifies the rankings of subsets of
        labels.
    sklr.tree.DecisionTreeLabelRanker : A decision tree label ranker.
    sklearn.multiclass.OneVsOneClassifier : One-vs-one multiclass strategy.

    Notes
    -----
    The estimator of each pair of labels :math:`y_i` and :math:`y_j`, with
    :math:`i < j`, is fitted to the training rankings that rank both labels, and
    predicts the probability :math:`R_{ij}(\\boldsymbol{x})` that :math:`y_i` is
    ahead of :math:`y_j` given an instance :math:`\\boldsymbol{x}`, with
    :math:`R_{ji}(\\boldsymbol{x}) = 1 - R_{ij}(\\boldsymbol{x})`. The votes of
    each label are

    .. math::

        S_i(\\boldsymbol{x}) = \\sum_{j \\neq i} R_{ij}(\\boldsymbol{x}),

    and the predicted ranking sorts the labels by decreasing votes, equations (3.2)
    to (3.4) of [hullermeier_label_2008]_, with the label of smallest index first on
    ties. If each :math:`R_{ij}(\\boldsymbol{x})` is the true probability that
    :math:`y_i` is ahead of :math:`y_j`, the expected position of :math:`y_i` is
    :math:`n - S_i(\\boldsymbol{x})`, where :math:`n` is the number of labels, and
    the predicted ranking minimizes the expected sum of the squared differences
    between its positions and the true ones, an affine transformation of
    Spearman's :math:`\\rho` (Theorem 3 of [hullermeier_label_2008]_).

    A training ranking that does not rank one of the labels of a pair says nothing
    about their preference, so it is left out of the training data of the pair, as
    are the rankings of zero weight. If no ranking is left for a pair, :meth:`fit`
    warns with a :class:`UserWarning`, and its labels are predicted ahead of each
    other with probability ``0.5``. If all of them order the pair in the same way,
    that order is predicted with probability ``1``.

    References
    ----------
    .. [hullermeier_label_2008] E. Hüllermeier, J. Fürnkranz, W. Cheng and K.
       Brinker, "Label ranking by learning pairwise preferences", Artificial
       Intelligence, vol. 172, no. 16-17, pp. 1897-1916, 2008.

    Examples
    --------
    >>> from sklr.reduction import PairwiseLabelRanker
    >>> X = [[0], [1], [2], [3]]
    >>> y = [[1, 2, 3], [2, 1, 3], [1, 2, 3], [3, 1, 2]]
    >>> ranker = PairwiseLabelRanker().fit(X, y)
    >>> ranker.predict([[0.1], [2.9]])
    array([[1, 2, 3],
           [2, 1, 3]])

    The training rankings may be incomplete, with ``np.nan`` for the unranked
    labels:

    >>> import numpy as np
    >>> y = [[1, 2, np.nan], [2, 1, 3], [1, np.nan, 2], [3, 1, 2]]
    >>> ranker = PairwiseLabelRanker().fit(X, y)
    >>> ranker.predict([[0.1], [2.9]])
    array([[2, 1, 3],
           [2, 1, 3]])
    """

    _allow_ties = False
    _default_estimator = LogisticRegression
    _missing_effect = (
        "the labels of each of them are predicted ahead of each other with "
        "probability 0.5."
    )

    @_fit_context(
        # PairwiseLabelRanker.estimator is not validated yet
        prefer_skip_nested_validation=False
    )
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Fit an estimator to the preference between each pair of labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.

        y : array-like of shape (n_samples, n_labels)
            Training rankings, as described in :ref:`ranking_representation`,
            possibly incomplete but without ties.

        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights, non-negative and not all zero. If ``None``, then samples
            are equally weighted.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        return self._fit_pairs(X, y, sample_weight)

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
        upper = self._predict_pair_order(X)
        votes = _votes(upper, _n_labels(upper.shape[1]))
        return rankdata(-votes, method="ordinal", axis=1).astype(np.intp)


class PairwisePartialLabelRanker(PartialLabelRankerMixin, _BasePairwiseRanker):
    """Partial label ranker that learns the relation between each pair of labels.

    The pairwise learning of [alfaro_pairwise_2023]_ fits, for each pair of labels, a
    probabilistic classifier that predicts the probabilities that the first label is
    ahead of, tied with or behind the second one. These probabilities give a pair
    order matrix for each sample, and the predicted bucket order is a consensus of
    that matrix, found by the Bucket Pivot Algorithm of [aledo_utopia_2017]_. The
    training rankings may have ties and be incomplete, and each one is only used for
    the pairs of labels that it ranks.

    Read more in the :ref:`User Guide <pairwise_partial_label_ranking>`.

    Parameters
    ----------
    estimator : estimator object, default=None
        Probabilistic classifier fitted to each pair of labels, which implements
        :term:`fit` and :term:`predict_proba`. Its class ``1`` means that the first
        label of the pair is ahead of the second one, its class ``0`` that both are
        tied, and its class ``-1`` that the first one is behind. ``None`` means a
        :class:`~sklearn.tree.DecisionTreeClassifier` with its default parameters.
        If `sample_weight` is given, its ``fit`` has to support it.

    error_fallback : {"raise", "prior"}, default="raise"
        What to do if the estimator of a pair of labels raises an error when it is
        fitted, for example because there are too few samples of a class for its
        internal cross-validation. ``"raise"`` raises the error, and ``"prior"``
        warns with a :class:`~sklearn.exceptions.FitFailedWarning` and fits a
        :class:`~sklearn.dummy.DummyClassifier` that predicts the relative
        frequency of each relation of the pair in its training rankings instead. If
        the estimator fails on all the pairs that it is fitted to, :meth:`fit`
        raises a :class:`ValueError` anyway.

    n_jobs : int, default=None
        Number of jobs to run in parallel to fit the estimators of the pairs of
        labels and to predict with them, and number of threads that find the bucket
        orders. ``None`` means 1 unless in a ``joblib.parallel_backend`` context.
        ``-1`` means using all processors. See :term:`Glossary <n_jobs>` for more
        details.

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the estimator of each pair of labels, whose
        ``random_state`` parameters, if any, are set to a seed drawn from it. Pass
        an int for reproducible output across multiple function calls. See
        :term:`Glossary <random_state>`.

    Attributes
    ----------
    estimators_ : list of estimator objects or None
        Estimator fitted to each pair of labels :math:`y_i` and :math:`y_j`, with
        :math:`i < j`, in the order of :func:`numpy.triu_indices`, or ``None`` for a
        pair that no training ranking of positive weight ranks, whose entry of the
        pair order matrix is ``0.5``. A pair that all those rankings order in the
        same way, or whose estimator failed to fit if `error_fallback` is
        ``"prior"``, has a :class:`~sklearn.dummy.DummyClassifier` that predicts the
        relative frequency of each relation.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

    See Also
    --------
    PairwiseLabelRanker : Label ranker that learns the preference between each pair
        of labels.
    sklr.neighbors.KNeighborsPartialLabelRanker : Partial label ranker based on the
        k-nearest neighbors.
    sklr.tree.DecisionTreePartialLabelRanker : A decision tree partial label ranker.
    sklearn.multiclass.OneVsOneClassifier : One-vs-one multiclass strategy.

    Notes
    -----
    The estimator of each pair of labels :math:`y_i` and :math:`y_j`, with
    :math:`i < j`, is fitted to the training rankings that rank both labels, and
    predicts the probabilities :math:`R_{ij}(\\boldsymbol{x})`,
    :math:`E_{ij}(\\boldsymbol{x})` and :math:`R_{ji}(\\boldsymbol{x})` that
    :math:`y_i` is ahead of, tied with or behind :math:`y_j` given an instance
    :math:`\\boldsymbol{x}`. The entry of the pair order matrix of
    :math:`\\boldsymbol{x}` for the pair is

    .. math::

        C(y_i, y_j) = R_{ij}(\\boldsymbol{x}) + \\frac{1}{2} E_{ij}(\\boldsymbol{x}),

    equation (3) of [alfaro_pairwise_2023]_, with
    :math:`C(y_j, y_i) = 1 - C(y_i, y_j)` and :math:`C(y_i, y_i) = 1/2`. The
    predicted bucket order :math:`\\hat{\\pi}` is the solution that the Bucket Pivot
    Algorithm with the least indecision assumption, global DANI indices and
    two-stage multiple pivots, :math:`\\mathrm{LIA}_G^{\\mathrm{MP2}}` in
    [aledo_utopia_2017]_, gives for this matrix, with the threshold
    :math:`\\beta = 0.25`, as in :class:`~sklr.neighbors.KNeighborsPartialLabelRanker`
    and :class:`~sklr.tree.DecisionTreePartialLabelRanker`. When several labels
    could be the pivot, the one with the smaller index is chosen, so the prediction
    is deterministic.

    A training ranking that does not rank one of the labels of a pair says nothing
    about their relation, so it is left out of the training data of the pair, as
    are the rankings of zero weight. A relation that no ranking left for a pair
    shows gets a probability of zero, and if all of them show the same relation,
    it is predicted with probability ``1``. If no ranking is left for a pair,
    :meth:`fit` warns with a :class:`UserWarning`, and its entry of the pair order
    matrix is ``0.5``. The labels that no training ranking of positive weight ranks
    together with another label are tied in a last bucket.

    References
    ----------
    .. [aledo_utopia_2017] J. A. Aledo, J. A. Gámez and A. Rosete, "Utopia in the
       solution of the bucket order problem", Decision Support Systems, vol. 97,
       pp. 69-80, 2017.

    .. [alfaro_pairwise_2023] J. C. Alfaro, J. A. Aledo and J. A. Gámez, "Pairwise
       learning for the partial label ranking problem", Pattern Recognition,
       vol. 140, art. no. 109590, 2023.

    Examples
    --------
    >>> from sklr.reduction import PairwisePartialLabelRanker
    >>> X = [[0], [1], [2], [3]]
    >>> y = [[1, 1, 2], [2, 1, 3], [1, 2, 2], [3, 1, 2]]
    >>> ranker = PairwisePartialLabelRanker(random_state=0).fit(X, y)
    >>> ranker.predict([[0.1], [2.9]])
    array([[1, 1, 2],
           [3, 1, 2]])

    The training rankings may be incomplete, with ``np.nan`` for the unranked
    labels:

    >>> import numpy as np
    >>> y = [[1, 1, np.nan], [2, 1, 3], [1, np.nan, 2], [3, 1, 2]]
    >>> ranker = PairwisePartialLabelRanker(random_state=0).fit(X, y)
    >>> ranker.predict([[0.1], [2.9]])
    array([[1, 1, 2],
           [3, 1, 2]])
    """

    _allow_ties = True
    _default_estimator = DecisionTreeClassifier
    _missing_effect = "their entry of the pair order matrix is 0.5."

    @_fit_context(
        # PairwisePartialLabelRanker.estimator is not validated yet
        prefer_skip_nested_validation=False
    )
    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Fit an estimator to the relation between each pair of labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.

        y : array-like of shape (n_samples, n_labels)
            Training rankings, as described in :ref:`ranking_representation`,
            possibly incomplete and with ties.

        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights, non-negative and not all zero. If ``None``, then samples
            are equally weighted.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        return self._fit_pairs(X, y, sample_weight)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict the bucket orders for the provided data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.

        Returns
        -------
        y : ndarray of shape (n_samples, n_labels)
            Predicted bucket orders, complete and possibly with ties, as the
            positions of the labels.
        """
        upper = self._predict_pair_order(X)
        n_labels = _n_labels(upper.shape[1])
        first, second = np.triu_indices(n_labels, k=1)
        is_known = np.array([estimator is not None for estimator in self.estimators_])
        # The labels that some training ranking ranks together with another label
        items = np.union1d(first[is_known], second[is_known])
        return aggregate_matrices_batch(
            upper, items, n_labels, n_threads=effective_n_jobs(self.n_jobs)
        )
