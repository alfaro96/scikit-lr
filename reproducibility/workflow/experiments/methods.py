"""Methods and base learners that several papers configure in the same way."""

from functools import partial

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.search import doubling_search, grid_search, inner_train_size
from sklr.neighbors import KNeighborsPartialLabelRanker
from sklr.tree import DecisionTreePartialLabelRanker

# The ridge of the default logistic regression of Weka. Weka adds the ridge times the
# squared norm of the coefficients, but not of the intercept, to the negative
# log-likelihood, so it is half the alpha of LogisticRegression, or the inverse of
# twice its C
WEKA_RIDGE = 1e-8


def weka_logistic_regression():
    """Build the default logistic regression of Weka, fitted until it converges.

    Weka standardizes the features. The older releases of scikit-learn have no
    alpha, but its inverse, C, and the newer ones warn when C is set.
    """
    if "alpha" in LogisticRegression().get_params():
        regression = LogisticRegression(alpha=2 * WEKA_RIDGE, max_iter=10_000)
    else:
        regression = LogisticRegression(C=1 / (2 * WEKA_RIDGE), max_iter=10_000)
    return make_pipeline(StandardScaler(), regression)


def min_samples_split_twice_n_labels(X, y):
    """Set ``min_samples_split`` to twice the number of labels of the rankings."""
    return {"min_samples_split": 2 * y.shape[1]}


# The grid of numbers of neighbors of [cheng_label_2010] (p. 5)
NEIGHBORS_GRID_SEARCH = partial(grid_search, grid={"n_neighbors": [5, 10, 15, 20]})

# IBPLR of [alfaro_learning_2021], with the Euclidean distance and the inverse
# distance weights, and the number of neighbors chosen from five by doubling it and
# then by a binary search (p. 905). The paper does not bound it, so it is bounded by
# the training samples of the inner folds
IBPLR = {
    "label": "IBPLR",
    "estimator": KNeighborsPartialLabelRanker,
    "params": {"weights": "distance"},
    "search": partial(
        doubling_search, param="n_neighbors", start=5, upper=inner_train_size
    ),
}

# PLRT-A, PLRT-D, PLRT-E and PLRT-G of [alfaro_learning_2021], with the four criteria
# (p. 906). The trees stop growing on consistent nodes and, as the label ranking
# trees, on nodes with fewer than 2n samples, where n is the number of labels (pp. 897
# and 901)
PLRT = {
    method: {
        "label": method.upper().replace("_", "-"),
        "estimator": DecisionTreePartialLabelRanker,
        "params": {"criterion": criterion, "random_state": 0},
        "data_params": min_samples_split_twice_n_labels,
    }
    for method, criterion in [
        ("plrt_a", "disagreements"),
        ("plrt_d", "distance"),
        ("plrt_e", "entropy"),
        ("plrt_g", "gini"),
    ]
}
