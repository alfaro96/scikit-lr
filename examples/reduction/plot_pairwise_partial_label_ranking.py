"""
===========================================
Pairwise learning for partial label ranking
===========================================

This example shows how :class:`~sklr.reduction.PairwisePartialLabelRanker`, which
fits a classifier to the relation between each pair of labels, turns the
probabilities of the pairs into a bucket order, and compares its estimators with the
other partial label rankers on synthetic data, with complete and incomplete training
rankings.
"""

# %%
# Synthetic bucket orders
# -----------------------
#
# Each sample has two features and a utility for each of five labels, which is a
# nonlinear function of the features plus some noise. The labels whose utilities
# round to the same value are tied, so the ranking of a sample is a bucket order
# that sorts the buckets by decreasing utility. It holds the dense position of each
# label, as described in :ref:`ranking_representation`.

import numpy as np
from scipy.stats import rankdata

rng = np.random.RandomState(0)
n_samples, n_features, n_labels = 300, 2, 5
X = rng.uniform(-1, 1, size=(n_samples, n_features))
coef = rng.normal(size=(n_features, n_labels))
utilities = np.sin(3 * X) @ coef + 0.3 * rng.normal(size=(n_samples, n_labels))
y = rankdata(-np.round(utilities), method="dense", axis=1)
print(y[:3])

# %%
# From the pairs to a bucket order
# --------------------------------
#
# The classifier of each pair of labels :math:`y_i` and :math:`y_j`, with
# :math:`i < j`, predicts the probabilities that :math:`y_i` is ahead of (class
# ``1``), tied with (class ``0``) or behind (class ``-1``) :math:`y_j`. A logistic
# regression gives probabilities between zero and one for the first sample:

from sklearn.linear_model import LogisticRegression

from sklr.reduction import PairwisePartialLabelRanker

ranker = PairwisePartialLabelRanker(LogisticRegression()).fit(X, y)
pairs = list(zip(*np.triu_indices(n_labels, k=1)))
for (i, j), estimator in list(zip(pairs, ranker.estimators_))[:4]:
    proba = estimator.predict_proba(X[:1])[0].round(2)
    print(
        f"y_{i + 1} vs y_{j + 1}:",
        dict(zip(estimator.classes_.tolist(), proba.tolist())),
    )

# %%
# The probability that :math:`y_i` is ahead of :math:`y_j` plus half the probability
# that both are tied is the entry :math:`C(y_i, y_j)` of a pair order matrix, with
# :math:`C(y_j, y_i) = 1 - C(y_i, y_j)`. The heat map shows this matrix for the first
# sample, and the predicted bucket order is the one that the Bucket Pivot Algorithm
# finds from it: an entry close to one puts the label of the row ahead of the label
# of the column, and an entry close to one half ties them.

import matplotlib.pyplot as plt

matrix = np.full((n_labels, n_labels), 0.5)
for (i, j), estimator in zip(pairs, ranker.estimators_):
    proba = dict(zip(estimator.classes_, estimator.predict_proba(X[:1])[0]))
    matrix[i, j] = proba.get(1, 0) + 0.5 * proba.get(0, 0)
    matrix[j, i] = 1 - matrix[i, j]
labels = [f"$y_{label + 1}$" for label in range(n_labels)]

fig, ax = plt.subplots(figsize=(4.5, 4))
image = ax.imshow(matrix, cmap="RdBu", vmin=0, vmax=1)
ax.set(xticks=range(n_labels), yticks=range(n_labels))
ax.set(xticklabels=labels, yticklabels=labels)
for i in range(n_labels):
    for j in range(n_labels):
        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(image, ax=ax, label="$C(y_i, y_j)$")
ax.set_title(f"Predicted {ranker.predict(X[:1])[0]}, true {y[0]}")
fig.tight_layout()

# %%
# Estimators
# ----------
#
# The ranker is scored by 5-fold cross-validation with the :math:`\tau_x`
# coefficient, its default score, with four classifiers: the default
# :class:`~sklearn.tree.DecisionTreeClassifier`, a tree whose leaves hold at least
# 10 samples, :class:`~sklearn.svm.SVC`, whose decisions are turned into
# probabilities by :class:`~sklearn.calibration.CalibratedClassifierCV`, as in the
# experiments of the paper that proposes the method, and
# :class:`~sklearn.linear_model.LogisticRegression`. The calibration splits the
# samples of each pair by an inner cross-validation, which may fail for a pair with
# too few samples of its relations, and ``error_fallback="prior"`` makes such a pair
# predict the relative frequency of each relation instead. They are compared
# with the other partial label rankers of scikit-lr and, as a baseline, with
# :class:`~sklr.dummy.DummyPartialLabelRanker`, which predicts the consensus of the
# training rankings for every sample.

from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklr.dummy import DummyPartialLabelRanker
from sklr.neighbors import KNeighborsPartialLabelRanker
from sklr.tree import DecisionTreePartialLabelRanker

rankers = {
    "Pairwise,\nDecisionTreeClassifier": PairwisePartialLabelRanker(random_state=0),
    "Pairwise,\nDecisionTreeClassifier\n(min_samples_leaf=10)": (
        PairwisePartialLabelRanker(
            DecisionTreeClassifier(min_samples_leaf=10), random_state=0
        )
    ),
    "Pairwise,\ncalibrated SVC": PairwisePartialLabelRanker(
        CalibratedClassifierCV(SVC()), error_fallback="prior"
    ),
    "Pairwise,\nLogisticRegression": PairwisePartialLabelRanker(LogisticRegression()),
    "DecisionTreePartialLabelRanker": DecisionTreePartialLabelRanker(
        max_depth=5, random_state=0
    ),
    "KNeighborsPartialLabelRanker": KNeighborsPartialLabelRanker(n_neighbors=15),
}
cv = KFold(n_splits=5, shuffle=True, random_state=0)
scores = {
    name: cross_val_score(ranker, X, y, cv=cv).mean()
    for name, ranker in rankers.items()
}
baseline = cross_val_score(DummyPartialLabelRanker(), X, y, cv=cv).mean()

fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
ax.barh(list(scores), list(scores.values()))
ax.axvline(baseline, color="gray", linestyle="--", label="DummyPartialLabelRanker")
ax.invert_yaxis()
ax.set(xlabel=r"$\tau_x$ (5-fold CV)")
ax.tick_params(axis="y", labelsize="small")
# The bars leave no room for the legend inside the axes
fig.legend(loc="outside lower center")

# %%
# The utilities are nonlinear functions of the features, so the logistic regression,
# whose pairs are separated by a line, scores below the classifiers that follow the
# nonlinearity. The default tree grows until its leaves are pure, so it fits the
# noise of the rankings, and limiting the size of its leaves smooths its
# probabilities. In practice, the estimator and its parameters are chosen by
# cross-validation, as described in the
# :ref:`user guide <pairwise_partial_label_ranking>`.
#
# Incomplete training rankings
# ----------------------------
#
# Labels are now removed at random from the training rankings, with a probability
# of 0, 0.3 and 0.6 for each label, and the positions of the remaining ones are
# made dense again. The classifier of each pair is fitted to the training rankings
# that rank both of its labels. The test rankings stay complete, because
# :math:`\tau_x` only compares complete rankings.


def remove_labels(y, probability, random_state):
    """Remove each label of each ranking with the given probability."""
    y = y.copy()
    y[random_state.rand(*y.shape) < probability] = np.nan
    return rankdata(y, method="dense", axis=1, nan_policy="omit")


probabilities = [0, 0.3, 0.6]
selected = [
    "Pairwise,\nDecisionTreeClassifier\n(min_samples_leaf=10)",
    "Pairwise,\ncalibrated SVC",
    "DecisionTreePartialLabelRanker",
    "KNeighborsPartialLabelRanker",
]
fig, ax = plt.subplots(figsize=(5, 4))
for name in selected:
    fold_scores = []
    for probability in probabilities:
        scores = [
            rankers[name]
            .fit(X[train], remove_labels(y[train], probability, rng))
            .score(X[test], y[test])
            for train, test in cv.split(X)
        ]
        fold_scores.append(np.mean(scores))
    ax.plot(probabilities, fold_scores, marker="o", label=name.replace("\n", " "))
ax.set(
    xlabel="Probability of removing each training label",
    ylabel=r"$\tau_x$ (5-fold CV)",
    xticks=probabilities,
)
ax.legend(fontsize="small")
fig.tight_layout()
plt.show()

# %%
# All the rankers lose accuracy as fewer labels are ranked, since each ranking
# holds less information. The pairs of labels that a ranking still ranks keep
# their relation, so the pairwise ranker uses every one of them, and with the tree
# it keeps most of its accuracy. The support vector machine loses much more with
# 60% of the labels removed: each pair keeps few samples, and its calibrated
# probabilities are less decisive, so many entries of the pair order matrix fall
# between 0.25 and 0.75, where the Bucket Pivot Algorithm ties the labels, and the
# predicted bucket orders have far fewer buckets than the true ones.
