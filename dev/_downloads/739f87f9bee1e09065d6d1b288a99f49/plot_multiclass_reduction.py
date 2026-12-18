"""
======================================
Reduction to multiclass classification
======================================

This example shows how :class:`~sklr.reduction.MulticlassLabelRanker`, which fits a
multiclass classifier to the rankings of each subset of labels, depends on the size
of the subsets, and compares it with :class:`~sklr.reduction.PairwiseLabelRanker`
on synthetic data.
"""

# %%
# Synthetic rankings
# ------------------
#
# Each sample has three features and a utility for each of five labels, which is a
# linear function of the features plus some noise. The ranking of a sample sorts
# the labels by decreasing utility, and holds the position of each label, as
# described in :ref:`ranking_representation`.

import numpy as np
from scipy.stats import rankdata

rng = np.random.RandomState(0)
n_samples, n_features, n_labels = 300, 3, 5
X = rng.uniform(-1, 1, size=(n_samples, n_features))
coef = rng.normal(size=(n_features, n_labels))
utilities = X @ coef + 0.5 * rng.normal(size=(n_samples, n_labels))
y = rankdata(-utilities, axis=1).astype(int)
print(y[:3])

# %%
# Subsets of labels
# -----------------
#
# The ranker fits a :class:`~sklearn.tree.DecisionTreeClassifier`, by default, to
# each subset of ``subset_size`` labels, whose classes are the rankings of those
# labels, and predicts the ranking of the five labels that agrees with the
# predictions of most subsets. The 10 subsets of three labels are in ``subsets_``,
# and their classifiers in ``estimators_``, in the same order. The classifier of a
# subset has as many classes as the rankings of its labels in the training data, at
# most :math:`3! = 6`:

from sklr.reduction import MulticlassLabelRanker

ranker = MulticlassLabelRanker(random_state=0).fit(X, y)
print("Number of subsets:", len(ranker.subsets_))
print("First subsets:", ranker.subsets_[:3].tolist())
print("Classes of the first classifier:", ranker.estimators_[0].n_classes_)
print("Predicted ranking:", ranker.predict(X[:1])[0])
print("True ranking:", y[0])

# %%
# Size of the subsets
# -------------------
#
# The ranker is scored by 5-fold cross-validation with Kendall's :math:`\tau`, its
# default score, for every size of the subsets from two labels to all of them. With
# two labels, it fits a classifier to each pair of labels, as
# :class:`~sklr.reduction.PairwiseLabelRanker`, but it predicts the ranking that
# reverses the fewest predicted pairs instead of voting with probabilities, so both
# are compared with decision trees with the default parameters. With all the
# labels, a single classifier predicts the whole ranking.

import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from sklr.reduction import PairwiseLabelRanker

cv = KFold(n_splits=5, shuffle=True, random_state=0)
subset_sizes = range(2, n_labels + 1)
scores = [
    cross_val_score(
        MulticlassLabelRanker(subset_size=subset_size, random_state=0), X, y, cv=cv
    ).mean()
    for subset_size in subset_sizes
]
pairwise_score = cross_val_score(
    PairwiseLabelRanker(DecisionTreeClassifier(random_state=0)), X, y, cv=cv
).mean()

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(subset_sizes, scores, marker="o", label="MulticlassLabelRanker")
ax.axhline(
    pairwise_score, color="C1", linestyle="--", label="Pairwise, DecisionTreeClassifier"
)
ax.set(
    xlabel="subset_size",
    ylabel=r"Kendall's $\tau$ (5-fold CV)",
    xticks=list(subset_sizes),
)
ax.legend()
fig.tight_layout()
plt.show()

# %%
# The subsets of three labels score best here, closely followed by those of four
# labels, by :class:`~sklr.reduction.PairwiseLabelRanker` and by the pairs. A single
# classifier of the whole rankings scores lowest: it has up to :math:`5! = 120`
# classes for 300 samples, and its errors cannot be corrected by other subsets.
# With small subsets, each classifier has few classes, but it only sees part of the
# ranking. The differences depend on the data and on the classifier, so in practice
# ``subset_size`` is chosen by cross-validation, as described in the
# :ref:`user guide <multiclass_reduction>`.
