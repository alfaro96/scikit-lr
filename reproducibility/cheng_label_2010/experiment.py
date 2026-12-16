"""Protocol of [cheng_label_2010] for IB-PL and IB-Mal."""

from experiments.datasets import missing_labels_scenarios
from experiments.methods import NEIGHBORS_GRID_SEARCH
from sklearn.model_selection import KFold, RepeatedKFold

from sklr.neighbors import KNeighborsLabelRanker

PAPER = {
    "citation": "Cheng et al. (2010)",
    "title": "Label ranking methods based on the Plackett-Luce model",
    # The datasets of Table 1 (p. 6)
    "datasets": {
        "tag": "label-ranking",
        "names": [
            "authorship",
            "bodyfat",
            "calhousing",
            "cpu",
            "elevators",
            "fried",
            "glass",
            "housing",
            "iris",
            "pendigits",
            "segment",
            "stock",
            "vehicle",
            "vowel",
            "wine",
            "wisconsin",
        ],
    },
    # Complete training rankings and 30% and 60% of their labels removed at random
    # (p. 6)
    "scenarios": missing_labels_scenarios([0, 0.3, 0.6]),
    # Kendall's tau (p. 6)
    "metrics": ["kendall_tau"],
    # Five repetitions of a ten-fold cross-validation (p. 6). The paper does not say
    # how many folds the inner cross-validation has, so it has five
    "cross_validation": {
        "outer": RepeatedKFold(n_splits=10, n_repeats=5, random_state=0),
        "inner": KFold(n_splits=5, shuffle=True, random_state=0),
    },
    "methods": {
        # The number of neighbors is chosen in the grid of p. 5
        "ib_pl": {
            "label": "IB-PL",
            "estimator": KNeighborsLabelRanker,
            "params": {"model": "plackett_luce", "weights": "uniform"},
            "search": NEIGHBORS_GRID_SEARCH,
        },
        # The paper disables the distance weights of IB-Mal for a fair comparison
        # with IB-PL, and chooses its number of neighbors in the same grid
        "ib_mal": {
            "label": "IB-Mal",
            "estimator": KNeighborsLabelRanker,
            "params": {"model": "mallows", "weights": "uniform"},
            "search": NEIGHBORS_GRID_SEARCH,
        },
    },
}
