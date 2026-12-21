.. _reduction:

Reduction to standard learning problems
=======================================

.. currentmodule:: sklr.reduction

The rankers of :mod:`sklr.reduction` decompose label ranking and partial label
ranking into standard learning problems, such as classification or regression
problems, solve each one with an estimator, and combine the predictions of the
estimators into a ranking. The rankings follow the representation described in
:ref:`ranking_representation`, with the notation of :ref:`ranking_notation`. The
example :ref:`sphx_glr_auto_examples_reproducibility_plot_paper_reproduction.py`
compares the results of these rankers with those published in the papers that
propose them.

.. _labelwise_decomposition:

Labelwise decomposition
-----------------------

:class:`LabelwiseLabelRanker` implements the labelwise decomposition of
[cheng_labelwise_2013]_. The position of each label :math:`y_j` in the training
rankings is a class, from ``1`` to :math:`n`, so learning it is a classification
problem whose classes are ordered, an ordinal classification problem. The ranker fits
a probabilistic classifier to the positions of each label, which predicts the
probability :math:`P_j(r \mid \boldsymbol{x})` that :math:`y_j` is at position
:math:`r` for an instance :math:`\boldsymbol{x}`, and predicts the ranking that
minimizes the expected loss under these probabilities, as if the positions of the
labels were independent:

>>> import numpy as np
>>> from sklr.reduction import LabelwiseLabelRanker
>>> X = [[0], [1], [2], [3], [4], [5]]
>>> y = [[1, 2, 3], [2, 1, 3], [1, 3, 2], [np.nan, 1, 2], [2, np.nan, 1], [3, 2, 1]]
>>> ranker = LabelwiseLabelRanker().fit(X, y)
>>> ranker.predict([[0.4], [2.6], [4.2]])
array([[1, 2, 3],
       [3, 1, 2],
       [3, 2, 1]])

The training rankings may be incomplete, as described in
:ref:`labelwise_incomplete_rankings`, with the default estimator or any other of
:ref:`labelwise_other_estimators` that learns from them, but they must not have
ties, and the predicted rankings are complete and have no ties. The ``n_jobs``
parameter fits the classifiers of the labels, and predicts with them, in parallel.

Expected loss
~~~~~~~~~~~~~

The loss between the true ranking :math:`\sigma` and the predicted ranking
:math:`\hat{\pi}` is a sum over the labels of a loss
:math:`\ell(\sigma(j), \hat{\pi}(j))` between the true and the predicted position of
each label, chosen by the ``loss`` parameter:

* ``"absolute_error"``, the default, is :math:`\ell(r', r) = |r' - r|`, whose sum is
  an affine transformation of Spearman's footrule.
* ``"squared_error"`` is :math:`\ell(r', r) = (r' - r)^2`, whose sum is an affine
  transformation of Spearman's :math:`\rho`.

As the loss is a sum over the labels, its expected value is the sum of the expected
losses of the positions of the labels [cheng_labelwise_2013]_, where putting
:math:`y_j` at position :math:`r` costs

.. math::

    L_j(r) = \sum_{r'=1}^n \ell(r', r) P_j(r' \mid \boldsymbol{x}).

Choosing the best position of each label separately may put two labels at the same
position, so the predicted ranking is the permutation that minimizes the total cost,

.. math::

    \hat{\pi} = \arg\min_{\pi \in \Omega} \sum_{j=1}^n L_j(\pi(j)),

the solution of an assignment problem of the labels to the positions
[cheng_labelwise_2013]_. With ``loss="absolute_error"``, it is solved by
:func:`scipy.optimize.linear_sum_assignment`. With ``loss="squared_error"``, the
sum :math:`\sum_{j=1}^n \pi(j)^2` is the same for every permutation, so
:math:`\hat{\pi}` sorts the labels by increasing expected position
:math:`\sum_{r=1}^n r P_j(r \mid \boldsymbol{x})`, without solving the assignment
problem. The two losses may predict different rankings, as for the second sample of
the first example:

>>> ranker = LabelwiseLabelRanker(loss="squared_error").fit(X, y)
>>> ranker.predict([[0.4], [2.6], [4.2]])
array([[1, 2, 3],
       [2, 1, 3],
       [3, 2, 1]])

When several rankings have the minimum expected loss, the predicted one gives the
smallest position to the first label, then to the second one, and so on.
[cheng_labelwise_2013]_ note that the ranker cannot minimize the expected Kendall
distance, since the probabilities of the positions of each label do not determine
how likely each pair of labels is to be inverted. Kendall's :math:`\tau` is still
the default score of the ranker, as of every label ranker of scikit-lr, and the
one of the experiments of [cheng_labelwise_2013]_.

.. _labelwise_incomplete_rankings:

Incomplete rankings
~~~~~~~~~~~~~~~~~~~

An incomplete ranking :math:`\sigma` only ranks a subset
:math:`\mathcal{Y}(\sigma) \subseteq \mathcal{Y}` of the labels, with
:math:`m = |\mathcal{Y}(\sigma)| \leq n` labels, so the position of a ranked label
:math:`y_j` in the complete ranking is only known to be between :math:`\sigma(j)`
and :math:`\sigma(j) + n - m`. :class:`LabelwiseLabelRanker` assumes, as in
Section 4.4 of [cheng_labelwise_2013]_, that the :math:`n - m` unranked labels were
removed at random from a complete ranking. If :math:`y_j` is at position :math:`r`
of the complete ranking, it is observed at position :math:`\sigma(j)` when
:math:`r - \sigma(j)` of the :math:`r - 1` labels ahead of it are removed, and the
other :math:`n - m - r + \sigma(j)` removed labels are among the :math:`n - r`
behind it. The binomial coefficients count these choices among the
:math:`\binom{n}{m}` choices of the ranked labels, so the probability of observing
:math:`y_j` at position :math:`\sigma(j)` is equation (16) of
[cheng_labelwise_2013]_,

.. math::

    \sum_{r=\sigma(j)}^{\sigma(j) + n - m} P_j(r \mid \boldsymbol{x})
    \frac{\binom{r - 1}{r - \sigma(j)}
    \binom{n - r}{n - m - r + \sigma(j)}}{\binom{n}{m}}.

The classifier of each label maximizes the log-likelihood of the rankings that rank
that label under this probability, equation (17) of [cheng_labelwise_2013]_, each
ranking weighted by its sample weight. With a complete ranking, :math:`m = n` and
the sum only has the term :math:`r = \sigma(j)`, with a binomial weight of ``1``, so
the likelihood is the usual one of a classifier. The rankings that do not rank the
label, or rank it alone, observe it with the same probability whatever the
classifier, so they are left out, as are those of zero weight.

A label that no ranking of positive weight ranks together with another label has
no classifier: its positions are predicted as equally likely, and
:meth:`~LabelwiseLabelRanker.fit` warns about it with a :class:`UserWarning`. Its
expected loss is then lowest in the middle positions, so such a label is not
necessarily predicted last.

[cheng_labelwise_2013]_ also consider rankings that keep the top labels of the
complete ranking, equations (18) and (19), which the representation of the rankings
does not tell apart from those with labels removed at random, and which
:class:`LabelwiseLabelRanker` does not model.

Default estimator
~~~~~~~~~~~~~~~~~

With ``estimator=None``, the classifier of each label is the cumulative logit model
of equation (20) of [cheng_labelwise_2013]_, an ordinal logistic regression. The
probability that the position of :math:`y_j` is at most :math:`r`, for
:math:`r = 1, \dots, n - 1`, is

.. math::

    \sum_{s=1}^r P_j(s \mid \boldsymbol{x}) =
    \frac{1}{1 + \exp(-\beta_r - \boldsymbol{w}^\top \boldsymbol{x})},

with coefficients :math:`\boldsymbol{w}` and thresholds
:math:`\beta_1 \leq \dots \leq \beta_{n - 1}` of its own, and the probability of
each position is the difference of two consecutive cumulative probabilities. It
learns from incomplete rankings by maximizing the likelihood of the previous
section directly, as described in :ref:`labelwise_other_estimators`.
[cheng_labelwise_2013]_ do not say how they fit it: here, the coefficients have the
:math:`L_2` penalty of :class:`~sklearn.linear_model.LogisticRegression` with its
default strength, the thresholds are not penalized, and the likelihood is maximized
by L-BFGS-B, with a :class:`~sklearn.exceptions.ConvergenceWarning` from
:meth:`~LabelwiseLabelRanker.fit` if it does not converge within ``100``
iterations. Because of the penalty, the scale of the features matters, and they
should be standardized as for :class:`~sklearn.linear_model.LogisticRegression`, as
described in :ref:`sklearn_integration`.

.. _labelwise_other_estimators:

Other estimators
~~~~~~~~~~~~~~~~

The ``estimator`` parameter takes any classifier with :term:`fit` and
:term:`predict_proba` methods, which is cloned for each label. To learn from
incomplete rankings, the classifier also has to maximize the likelihood of
:ref:`labelwise_incomplete_rankings` with a method of this signature, as the
default estimator does:

.. code-block:: python

    def fit_likelihood(self, X, likelihood, classes, sample_weight=None):
        ...
        return self

``likelihood[i, k]`` is the probability of what is observed of sample ``i`` if its
class is ``classes[k]``, and the method maximizes the sum over the samples, weighted
by ``sample_weight``, of the logarithm of ``likelihood[i] @ proba[i]``, where
``proba[i]`` holds the probabilities of the classes of sample ``i`` that
:term:`predict_proba` predicts afterwards, with ``classes_`` set to ``classes``.
:class:`LabelwiseLabelRanker` calls it for each label with the positions from ``1``
to :math:`n` as ``classes``, and with the binomial weights of
:ref:`labelwise_incomplete_rankings` as ``likelihood``, which are one for the
observed position and zero for the others in a complete ranking. With complete
rankings only, the method maximizes the usual likelihood of a classifier.

A classifier without ``fit_likelihood`` is fitted with ``fit`` and only learns from
complete rankings, so :meth:`~LabelwiseLabelRanker.fit` raises an error with
incomplete ones:

>>> from sklearn.linear_model import LogisticRegression
>>> y = [[1, 2, 3], [2, 1, 3], [1, 3, 2], [3, 1, 2], [2, 3, 1], [3, 2, 1]]
>>> ranker = LabelwiseLabelRanker(LogisticRegression()).fit(X, y)
>>> ranker.predict([[0.4], [2.6], [4.2]])
array([[1, 2, 3],
       [3, 1, 2],
       [3, 2, 1]])

The classifier sees the positions as classes, and most classifiers ignore their
order, as :class:`~sklearn.linear_model.LogisticRegression` does. A position that a
label never takes in the training rankings is not a class of its classifier, so it
gets a zero probability, and a label that the training rankings of positive weight
always put at the same position would leave its classifier with a single class,
which some classifiers, such as :class:`~sklearn.linear_model.LogisticRegression`,
reject, so it gets a :class:`~sklearn.dummy.DummyClassifier` that predicts that
position with probability ``1``. If ``sample_weight`` is passed to
:meth:`~LabelwiseLabelRanker.fit`, the classifier must accept it in the method that
fits it, and a classifier without ``fit_likelihood`` is fitted without the samples
of zero weight. The ``random_state`` parameter of the ranker gives the classifier of
each label its own seed, which replaces the ``random_state`` parameters of the
estimator, and must be fixed to an integer for the results of a classifier that
draws random numbers to be reproducible.

A classifier fitted with ``fit`` may fail on a label with few samples, for example
:class:`~sklearn.calibration.CalibratedClassifierCV`, whose inner stratified
cross-validation fails, among other cases, if all the positions of the label have fewer
samples than folds. By default, :meth:`~LabelwiseLabelRanker.fit` raises the error. With
``error_fallback="prior"``, it warns with a
:class:`~sklearn.exceptions.FitFailedWarning` instead, and the label gets a
:class:`~sklearn.dummy.DummyClassifier` that predicts the relative frequency of each
position in its training rankings, unless the classifier fails on all the labels, in
which case :meth:`~LabelwiseLabelRanker.fit` raises a :class:`ValueError`. The errors of
``fit_likelihood`` are always raised, since the incomplete rankings do not give the
frequency of each position.

Complexity
~~~~~~~~~~

The ranker fits :math:`n` classifiers on at most :math:`N` samples each. With the
default estimator and :math:`d` features, each iteration of L-BFGS-B takes
:math:`O(N(d + n))` time for each label. For each predicted sample,
``loss="squared_error"`` takes :math:`O(n^2)` time after the classifiers predict the
probabilities, plus a sort of the labels. ``loss="absolute_error"`` takes
:math:`O(n^3)` time to compute the costs and solve the assignment problem, and
choosing the ranking of the smallest positions among those of minimum cost solves at
most :math:`O(n^2)` smaller assignment problems, which takes :math:`O(n^5)` time in
the worst case.

The example :ref:`sphx_glr_auto_examples_reduction_plot_labelwise_decomposition.py`
compares the losses and the estimators of :class:`LabelwiseLabelRanker`, also with
incomplete training rankings.

.. _pairwise_comparison:

Pairwise comparison
-------------------

:class:`PairwiseLabelRanker` implements the ranking by pairwise comparison of
[hullermeier_label_2008]_. Each pair of labels :math:`y_i` and :math:`y_j`, with
:math:`i < j`, is a binary classification problem: whether :math:`y_i` is ahead of
:math:`y_j` in the ranking of an instance. The ranker fits a probabilistic
classifier to each of the :math:`n(n - 1) / 2` pairs, which predicts the probability
:math:`R_{ij}(\boldsymbol{x})` that :math:`y_i` is ahead of :math:`y_j` for an
instance :math:`\boldsymbol{x}`, with
:math:`R_{ji}(\boldsymbol{x}) = 1 - R_{ij}(\boldsymbol{x})`, and ranks the labels by
the sum of these probabilities:

>>> import numpy as np
>>> from sklr.reduction import PairwiseLabelRanker
>>> X = [[0], [1], [2], [3], [4], [5]]
>>> y = [[1, 2, 3], [2, 1, 3], [1, 3, 2], [np.nan, 1, 2], [2, np.nan, 1], [3, 2, 1]]
>>> ranker = PairwiseLabelRanker().fit(X, y)
>>> ranker.predict([[0.4], [2.6], [4.2]])
array([[1, 2, 3],
       [2, 1, 3],
       [3, 2, 1]])

The fitted classifiers are in :attr:`~PairwiseLabelRanker.estimators_`, one per pair
in the order of :func:`numpy.triu_indices`, so the first one is that of :math:`y_1`
and :math:`y_2`, whose class ``1`` means that :math:`y_1` is ahead, and ``-1`` that
it is behind:

>>> ranker.estimators_[0].predict_proba([[0.4], [2.6], [4.2]])[:, 1].round(2)
array([0.68, 0.42, 0.25])

The training rankings may be incomplete, as described in
:ref:`pairwise_incomplete_rankings`, but they must not have ties, and the predicted
rankings are complete and have no ties. The ``n_jobs`` parameter fits the
classifiers of the pairs, and predicts with them, in parallel.

Weighted voting
~~~~~~~~~~~~~~~

The predicted ranking :math:`\hat{\pi}` sorts the labels by decreasing votes,

.. math::

    S_i(\boldsymbol{x}) = \sum_{j \neq i} R_{ij}(\boldsymbol{x}),

the weighted voting of equations (3.3) and (3.4) of [hullermeier_label_2008]_, with
the label of smallest index first when two labels have the same votes.

The classifiers are fitted independently, so their probabilities need not be
consistent with any distribution of the rankings: they may even predict that
:math:`y_1` is ahead of :math:`y_2`, :math:`y_2` ahead of :math:`y_3` and
:math:`y_3` ahead of :math:`y_1`. The voting still gives a ranking, and it is the
optimal one for Spearman's :math:`\rho` when the classifiers are right. If each
:math:`R_{ij}(\boldsymbol{x})` is the true probability
:math:`P(y_i \succ y_j \mid \boldsymbol{x})` that :math:`y_i` is ahead of
:math:`y_j`, the expected position of :math:`y_i` is
:math:`n - S_i(\boldsymbol{x})` (Lemma 3 of [hullermeier_label_2008]_), and sorting
the labels by increasing expected position minimizes the expected sum of the squared
differences between the predicted and the true positions, as Theorem 3 of
[hullermeier_label_2008]_ shows:

.. math::

    \hat{\pi} = \arg\min_{\pi \in \Omega} \sum_{\sigma \in \Omega}
    P(\sigma \mid \boldsymbol{x}) \sum_{i=1}^n (\pi(i) - \sigma(i))^2.

This sum is an affine transformation of Spearman's :math:`\rho`, described in
:ref:`spearman_rho`, so the voting maximizes its expected value.
[hullermeier_label_2008]_ also show that, if the probabilities are the frequencies
with which a set of rankings orders each pair, the voting ranks the labels as the
Borda count of these rankings.

The same probabilities also give the expected Kendall distance of any ranking, but
finding the ranking that minimizes it is an NP-complete problem, equivalent to the
feedback arc set problem of a weighted tournament [hullermeier_label_2008]_, so
:class:`PairwiseLabelRanker` only implements the weighted voting, as in the
experiments of [hullermeier_label_2008]_. Kendall's :math:`\tau` is still the
default score of the ranker, as of every label ranker of scikit-lr.

.. _pairwise_incomplete_rankings:

Incomplete rankings
~~~~~~~~~~~~~~~~~~~

An incomplete ranking :math:`\sigma` only ranks a subset
:math:`\mathcal{Y}(\sigma) \subseteq \mathcal{Y}` of the labels, with
:math:`m = |\mathcal{Y}(\sigma)| \leq n` labels, and it says nothing about the
preference between two labels unless it ranks both. As in
[hullermeier_label_2008]_, the classifier of each pair is fitted to the training
rankings that rank its two labels, and the other rankings are left out. Each
ranking is weighted by its sample weight, and those of zero weight are left out
too. A ranking of
:math:`m` labels is therefore used by :math:`m(m - 1) / 2` classifiers, and a
ranking of fewer than two labels by none. A ranking that keeps the top labels of a
complete ranking would also tell that its labels are ahead of the unranked ones,
but the representation of the rankings does not tell it apart from one with labels
removed at random, and the ranker does not use these preferences.

A pair that all the rankings left for it order in the same way gives its classifier
a single class, which some classifiers, such as
:class:`~sklearn.linear_model.LogisticRegression`, reject. The pair then gets a
:class:`~sklearn.dummy.DummyClassifier` that predicts that order with probability
``1``. A pair that no ranking of positive weight ranks has no classifier: its entry
of :attr:`~PairwiseLabelRanker.estimators_` is ``None``, its labels are predicted
ahead of each other with probability ``0.5``, and
:meth:`~PairwiseLabelRanker.fit` warns about it with a :class:`UserWarning`. A label
that no ranking ranks together with another label thus gets :math:`(n - 1) / 2`
votes, so it is not necessarily predicted last.

Default estimator
~~~~~~~~~~~~~~~~~

With ``estimator=None``, the classifier of each pair is a
:class:`~sklearn.linear_model.LogisticRegression` with its default parameters, since
the experiments of [hullermeier_label_2008]_ use a logistic regression without
stating its settings. Its coefficients have an :math:`L_2` penalty, so the features
should be standardized, as described in :ref:`sklearn_integration`.

Other estimators
~~~~~~~~~~~~~~~~

The ``estimator`` parameter takes any classifier with :term:`fit` and
:term:`predict_proba` methods, which is cloned for each pair. The weighted voting
uses the probabilities of the classifiers, so a classifier without
:term:`predict_proba`, such as :class:`~sklearn.svm.LinearSVC`, is rejected, and
:class:`~sklearn.calibration.CalibratedClassifierCV` turns its decisions into
probabilities. The optimality for Spearman's :math:`\rho` holds when the
probabilities are right, so well calibrated classifiers suit the ranker best. A
classifier that predicts probabilities of ``0`` and ``1``, such as a
:class:`~sklearn.tree.DecisionTreeClassifier` with pure leaves, turns the voting
into a count of the pairs that each label wins. If ``sample_weight`` is passed to
:meth:`~PairwiseLabelRanker.fit`, the classifier must accept it in its ``fit``
method, which :class:`~sklearn.neighbors.KNeighborsClassifier`, for instance, does
not. The ``random_state`` parameter of the ranker gives the classifier of each pair
its own seed, which replaces the ``random_state`` parameters of the estimator, and
must be fixed to an integer for the results of a classifier that draws random
numbers to be reproducible.

A classifier may fail to fit a pair with few samples, for example
:class:`~sklearn.calibration.CalibratedClassifierCV`, whose inner stratified
cross-validation fails if both orders of the pair have fewer samples than folds, or
if one of them has a single sample, which leaves a fold with a single order. By
default, :meth:`~PairwiseLabelRanker.fit` raises the error. With
``error_fallback="prior"``, it warns with a
:class:`~sklearn.exceptions.FitFailedWarning` instead, and the pair gets a
:class:`~sklearn.dummy.DummyClassifier` that predicts the relative frequency of each
order in its training rankings, unless the classifier fails on all the pairs, in
which case :meth:`~PairwiseLabelRanker.fit` raises a :class:`ValueError`.

Complexity
~~~~~~~~~~

The ranker fits :math:`n(n - 1) / 2` classifiers, the one of :math:`y_i` and
:math:`y_j` on the :math:`N_{ij} \leq N` training rankings that rank both labels.
In total, they are fitted on :math:`N \bar{P}` samples, where :math:`\bar{P}` is
the average number of pairs of labels of the training rankings, at most
:math:`n(n - 1) / 2` (Lemma 1 of [hullermeier_label_2008]_). With a classifier that
takes :math:`O(N^a)` time on :math:`N` samples, for some :math:`a \geq 1`, fitting
the ranker takes :math:`O(\bar{P} N^a)` time (Theorem 1 of
[hullermeier_label_2008]_). For each predicted sample, the :math:`n(n - 1) / 2`
classifiers predict a probability, the votes take :math:`O(n^2)` time and sorting
them :math:`O(n \log n)` time. With linear classifiers and :math:`d` features, the
ranker stores :math:`O(d n^2)` coefficients.

The example :ref:`sphx_glr_auto_examples_reduction_plot_pairwise_comparison.py`
compares the estimators of :class:`PairwiseLabelRanker` with
:class:`LabelwiseLabelRanker`, also with incomplete training rankings.

.. _multiclass_reduction:

Reduction to multiclass classification
--------------------------------------

:class:`MulticlassLabelRanker` implements the reduction of label ranking to
multiclass classification of [brinker_reduction_2019]_. For a subset :math:`L` of
:math:`k` labels, given by the ``subset_size`` parameter, the restriction
:math:`\sigma^{(L)}` of a ranking :math:`\sigma` to :math:`L` keeps the order of the
labels of :math:`L` and drops the others, so it is one of the :math:`k!` rankings of
those labels. Learning it is a multiclass classification problem whose classes are
these rankings. The ranker fits a multiclass classifier :math:`f_L` to the
restrictions of the training rankings to each of the :math:`\binom{n}{k}` subsets of
:math:`k` labels, and predicts the ranking of all the labels that agrees with the
predictions of most subsets:

>>> from sklr.reduction import MulticlassLabelRanker
>>> X = [[0], [1], [2], [3], [4], [5]]
>>> y = [[1, 2, 3], [2, 1, 3], [1, 3, 2], [3, 1, 2], [2, 3, 1], [3, 2, 1]]
>>> ranker = MulticlassLabelRanker(subset_size=2, random_state=0).fit(X, y)
>>> ranker.predict([[0.4], [2.6], [4.2]])
array([[1, 2, 3],
       [3, 1, 2],
       [2, 3, 1]])

The subsets are in :attr:`~MulticlassLabelRanker.subsets_`, as the indices of their
labels, in lexicographic order, and the fitted classifiers in
:attr:`~MulticlassLabelRanker.estimators_`, in the same order:

>>> ranker.subsets_
array([[0, 1],
       [0, 2],
       [1, 2]])

The training rankings must be complete and without ties, as in
[brinker_reduction_2019]_, and the predicted rankings are complete and have no ties.
The ``n_jobs`` parameter fits the classifiers of the subsets, and predicts with
them, in parallel.

Aggregation
~~~~~~~~~~~

The predicted ranking :math:`\hat{\pi}` is the one whose restrictions disagree with
the fewest predictions of the classifiers,

.. math::

    \hat{\pi} = \arg\min_{\pi \in \Omega} \sum_{L \in \mathcal{Y}_k}
    \ell_{01}\left(\pi^{(L)}, f_L(\boldsymbol{x})\right),

equations (1) and (2) of [brinker_reduction_2019]_, where :math:`\mathcal{Y}_k` is
the set of the subsets of :math:`k` labels and the 0/1 loss :math:`\ell_{01}` is
zero if both rankings are equal and one otherwise. When several rankings disagree
with the same number of predictions, the predicted one gives the smallest position
to the first label, then to the second one, and so on. The classifiers are fitted
independently, so their predictions need not be the restrictions of a single
ranking, and the redundancy of the subsets, which share labels, lets the aggregation
correct some of their errors [brinker_reduction_2019]_.

With :math:`k = 2`, the subsets are the pairs of labels, as in
:ref:`pairwise_comparison`, but each classifier only predicts which label of its pair
is ahead, and the predicted ranking reverses the fewest of these preferences. It may
differ from the weighted voting of :class:`PairwiseLabelRanker`, which sums the
probabilities of the classifiers. With :math:`k = n`, a single classifier predicts
the whole ranking.

The ranker finds the minimum exactly, by comparing the predictions with the
restrictions of the :math:`n!` rankings of the labels, so
:meth:`~MulticlassLabelRanker.fit` accepts at most ``9`` labels.

Size of the subsets
~~~~~~~~~~~~~~~~~~~

[brinker_reduction_2019]_ do not fix :math:`k`. Larger subsets keep more of the
dependencies between the labels, but their classifiers have up to :math:`k!` classes
and fewer samples of each one. Subsets of about :math:`n / 2` labels are the most
numerous, so their predictions are the most redundant. In their experiments,
:math:`k = 3` gives the best rank correlations for more than four labels, and the
ranking by pairwise comparison for at most four, so they suggest :math:`k = 3` or
:math:`k = 4`. The default ``subset_size`` is ``3``, and it must be between ``2``
and :math:`n`. As any other parameter, it can be chosen by cross-validation, as
described in :ref:`sklearn_integration`.

Default estimator
~~~~~~~~~~~~~~~~~

With ``estimator=None``, the classifier of each subset is a
:class:`~sklearn.tree.DecisionTreeClassifier` with its default parameters, the
analogue of the J48 decision tree of Weka used in the experiments of
[brinker_reduction_2019]_. Its splits only compare each feature with a threshold,
so the scale of the features does not matter. The tree chooses the features of
each split at random, so the ``random_state`` parameter of the ranker gives the
classifier of each subset its own seed, which replaces the ``random_state``
parameters of the estimator, and must be fixed to an integer for the results to be
reproducible.

Other estimators
~~~~~~~~~~~~~~~~

The ``estimator`` parameter takes any multiclass classifier with :term:`fit` and
:term:`predict` methods, which is cloned for each subset. The aggregation only uses
the predicted classes, so the classifier does not need :term:`predict_proba`. Its
classes are integers that encode the rankings of the labels of the subset, and only
the rankings that appear in the training data are classes. A subset that all the
training rankings of positive weight order in the same way gets a
:class:`~sklearn.dummy.DummyClassifier` that predicts that ranking, since some
classifiers reject a single class. A classifier that is not multiclass by itself,
such as :class:`~sklearn.svm.LinearSVC`, decomposes each subset further into binary
problems. If ``sample_weight`` is passed to :meth:`~MulticlassLabelRanker.fit`, the
classifier must accept it in its ``fit`` method, and the samples of zero weight are
left out.

A classifier may fail to fit a subset with few samples, for example
:class:`~sklearn.calibration.CalibratedClassifierCV`, whose inner stratified
cross-validation fails, among other cases, if all the rankings of the subset have fewer
samples than folds. By default, :meth:`~MulticlassLabelRanker.fit` raises the error.
With ``error_fallback="prior"``, it warns with a
:class:`~sklearn.exceptions.FitFailedWarning` instead, and the subset gets a
:class:`~sklearn.dummy.DummyClassifier` that predicts the relative frequency of each
ranking of its labels in the training rankings, unless the classifier fails on all the
subsets, in which case :meth:`~MulticlassLabelRanker.fit` raises a :class:`ValueError`.

Complexity
~~~~~~~~~~

The ranker fits :math:`\binom{n}{k}` classifiers, each on the :math:`N` training
samples, with up to :math:`k!` classes [brinker_reduction_2019]_. With :math:`k = 3`,
it fits :math:`(n - 2) / 3` times as many classifiers as :class:`PairwiseLabelRanker`.
For each predicted sample, the classifiers predict a class each, and the aggregation
compares their :math:`\binom{n}{k}` predictions with the restrictions of the
:math:`n!` rankings, which takes :math:`O(n! \binom{n}{k})` time, with a table of
the same size computed once per call to :meth:`~MulticlassLabelRanker.predict`.

The example :ref:`sphx_glr_auto_examples_reduction_plot_multiclass_reduction.py`
compares the sizes of the subsets of :class:`MulticlassLabelRanker` with
:class:`PairwiseLabelRanker`.

.. _pairwise_partial_label_ranking:

Pairwise learning for partial label ranking
-------------------------------------------

:class:`PairwisePartialLabelRanker` implements the pairwise learning for partial
label ranking of [alfaro_pairwise_2023]_, which extends the
:ref:`pairwise comparison <pairwise_comparison>` to rankings with ties. Each pair of
labels :math:`y_i` and :math:`y_j`, with :math:`i < j`, is a classification problem
with three classes: whether :math:`y_i` is ahead of, tied with or behind :math:`y_j`
in the ranking of an instance. The ranker fits a probabilistic classifier to each of
the :math:`n(n - 1) / 2` pairs, and predicts the consensus bucket order of the
probabilities of the classifiers:

>>> import numpy as np
>>> from sklr.reduction import PairwisePartialLabelRanker
>>> X = [[0], [1], [2], [3], [4], [5]]
>>> y = [[1, 1, 2], [1, 2, 2], [1, 2, 3], [np.nan, 1, 1], [2, np.nan, 1], [2, 2, 1]]
>>> ranker = PairwisePartialLabelRanker(random_state=0).fit(X, y)
>>> ranker.predict([[0.4], [2.6], [4.2]])
array([[1, 1, 2],
       [1, 2, 2],
       [2, 2, 1]])

The fitted classifiers are in :attr:`~PairwisePartialLabelRanker.estimators_`, one
per pair in the order of :func:`numpy.triu_indices`. Their class ``1`` means that
the first label of the pair is ahead, ``0`` that both labels are tied, and ``-1``
that the first label is behind. The training rankings never put :math:`y_1` behind
:math:`y_2`, so the classifier of the first pair only has the other two classes:

>>> ranker.estimators_[0].classes_
array([0, 1])

The training rankings may have ties and be incomplete, as described in
:ref:`pairwise_partial_incomplete_rankings`, and the predicted rankings are complete
and may have ties. The ``n_jobs`` parameter fits the classifiers of the pairs, and
predicts with them, in parallel.

Consensus bucket order
~~~~~~~~~~~~~~~~~~~~~~

For an instance :math:`\boldsymbol{x}`, the classifier of :math:`y_i` and
:math:`y_j` predicts the probabilities :math:`R_{ij}(\boldsymbol{x})`,
:math:`E_{ij}(\boldsymbol{x})` and :math:`R_{ji}(\boldsymbol{x})` that :math:`y_i`
is ahead of, tied with or behind :math:`y_j`, which give the entry

.. math::

    C(y_i, y_j) = R_{ij}(\boldsymbol{x}) + \frac{1}{2} E_{ij}(\boldsymbol{x})

of the pair order matrix, equation (3) of [alfaro_pairwise_2023]_, with
:math:`C(y_j, y_i) = 1 - C(y_i, y_j)` and :math:`C(y_i, y_i) = 1/2`. A tie counts
one half for each label, so :math:`C(y_i, y_j)` is the expected preference of
:math:`y_i` over :math:`y_j`. The predicted bucket order :math:`\hat{\pi}` is an
approximate solution of the optimal bucket order problem of this matrix, which
looks for the bucket order whose bucket matrix is closest to it. It is found as in
:ref:`nearest neighbors <partial_label_ranking_neighbors>`, by the Bucket Pivot
Algorithm :math:`\mathrm{LIA}_G^{\mathrm{MP2}}` of [aledo_utopia_2017]_ with the
threshold :math:`\beta = 0.25`, which the
:ref:`decision trees <partial_label_ranking_tree>` also use to aggregate the training
rankings, here applied to the predictions of the classifiers, so the prediction is
deterministic.

.. _pairwise_partial_incomplete_rankings:

Incomplete rankings
~~~~~~~~~~~~~~~~~~~

As in the :ref:`pairwise comparison <pairwise_incomplete_rankings>`, a training
ranking says nothing about the relation between two labels unless it ranks both, so
the classifier of each pair is fitted to the training rankings that rank its two
labels, each weighted by its sample weight, and the other rankings are left out, as
are those of zero weight.

A relation that no ranking left for a pair shows is not a class of its classifier,
and gets a probability of zero, as the relation ``-1`` of the first pair above. If
all of them show the same relation, which some classifiers reject as a single
class, the pair gets a :class:`~sklearn.dummy.DummyClassifier` that predicts it
with probability ``1``. A pair that no ranking of positive weight ranks has no
classifier: its entry of :attr:`~PairwisePartialLabelRanker.estimators_` is
``None``, its entry of the pair order matrix is ``0.5``, and
:meth:`~PairwisePartialLabelRanker.fit` warns about it with a :class:`UserWarning`.
The labels that no ranking of positive weight ranks together with another label are
tied in a last bucket, as explained in :ref:`labels_without_information`.

Default estimator
~~~~~~~~~~~~~~~~~

With ``estimator=None``, the classifier of each pair is a
:class:`~sklearn.tree.DecisionTreeClassifier` with its default parameters, which
[alfaro_pairwise_2023]_ recommend for its balance between accuracy and time. Its
splits only compare each feature with a threshold, so the scale of the features does
not matter. The tree chooses the features of each split at random, so the
``random_state`` parameter of the ranker gives the classifier of each pair its own
seed, which replaces the ``random_state`` parameters of the estimator, and must be
fixed to an integer for the results to be reproducible. A tree with pure leaves
predicts probabilities of ``0`` and ``1``, so each entry of the pair order matrix is
``0``, ``0.5`` or ``1``.

Other estimators
~~~~~~~~~~~~~~~~

The ``estimator`` parameter takes any classifier with :term:`fit` and
:term:`predict_proba` methods, which is cloned for each pair. A classifier without
:term:`predict_proba`, such as :class:`~sklearn.svm.LinearSVC`, is rejected, and
:class:`~sklearn.calibration.CalibratedClassifierCV` turns its decisions into
probabilities, as for the support vector machine of the experiments of
[alfaro_pairwise_2023]_. The classifier has to handle three classes, by itself or by
decomposing them into binary problems. If ``sample_weight`` is passed to
:meth:`~PairwisePartialLabelRanker.fit`, the classifier must accept it in its
``fit`` method, which :class:`~sklearn.neighbors.KNeighborsClassifier`, for
instance, does not.

A classifier may fail to fit a pair with few samples, for example
:class:`~sklearn.calibration.CalibratedClassifierCV`, whose inner stratified
cross-validation fails if all the relations of the pair have fewer samples than
folds, or if the pair shows two relations and one of them only once, which leaves a
fold with a single relation, as may happen with incomplete rankings. By default,
:meth:`~PairwisePartialLabelRanker.fit` raises the error. With
``error_fallback="prior"``, it warns with a
:class:`~sklearn.exceptions.FitFailedWarning` instead, and the pair gets a
:class:`~sklearn.dummy.DummyClassifier` that predicts the relative frequency of each
relation in its training rankings, unless the classifier fails on all the pairs, in
which case :meth:`~PairwisePartialLabelRanker.fit` raises a :class:`ValueError`.

Complexity
~~~~~~~~~~

The ranker fits :math:`n(n - 1) / 2` classifiers, the one of :math:`y_i` and
:math:`y_j` on the :math:`N_{ij} \leq N` training rankings that rank both labels,
as :class:`PairwiseLabelRanker` does. For each predicted sample, the classifiers
predict three probabilities each, and the pair order matrix, the DANI indices and
the Bucket Pivot Algorithm take :math:`O(n^2)` time, since each label becomes a
pivot once and then updates the sums of at most :math:`n` labels.

The example
:ref:`sphx_glr_auto_examples_reduction_plot_pairwise_partial_label_ranking.py`
compares the estimators of :class:`PairwisePartialLabelRanker` with the other
partial label rankers.

.. rubric:: References

.. [alfaro_pairwise_2023] J. C. Alfaro, J. A. Aledo and J. A. Gámez, "Pairwise
   learning for the partial label ranking problem", Pattern Recognition, vol. 140,
   art. no. 109590, 2023.

.. [brinker_reduction_2019] K. Brinker and E. Hüllermeier, "A reduction of label
   ranking to multiclass classification", in Machine Learning and Knowledge
   Discovery in Databases (ECML PKDD 2019), Lecture Notes in Computer Science,
   vol. 11908, pp. 204-219, 2019.

.. [cheng_labelwise_2013] W. Cheng, S. Henzgen and E. Hüllermeier, "Labelwise
   versus pairwise decomposition in label ranking", in Proceedings of the Workshop
   on Lernen, Wissen & Adaptivität (LWA 2013), pp. 129-136, 2013.

.. [hullermeier_label_2008] E. Hüllermeier, J. Fürnkranz, W. Cheng and K. Brinker,
   "Label ranking by learning pairwise preferences", Artificial Intelligence,
   vol. 172, no. 16-17, pp. 1897-1916, 2008.
