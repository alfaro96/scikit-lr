"""Protocol of [cheng_decision_2009] for IBLR and LRT."""

from experiments.datasets import missing_labels_scenarios
from experiments.methods import NEIGHBORS_GRID_SEARCH, min_samples_split_twice_n_labels
from sklearn.model_selection import KFold, RepeatedKFold

from sklr.neighbors import KNeighborsLabelRanker
from sklr.tree import DecisionTreeLabelRanker

PAPER = {
    "citation": "Cheng et al. (2009)",
    "title": "Decision tree and instance-based learning for label ranking",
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
    # (p. 7)
    "scenarios": missing_labels_scenarios([0, 0.3, 0.6]),
    # Kendall's tau (p. 7)
    "metrics": ["kendall_tau"],
    # Five repetitions of a ten-fold cross-validation (p. 7). The paper does not say
    # how many folds the inner cross-validation has, so it has five
    "cross_validation": {
        "outer": RepeatedKFold(n_splits=10, n_repeats=5, random_state=0),
        "inner": KFold(n_splits=5, shuffle=True, random_state=0),
    },
    "methods": {
        # The paper gives no grid of numbers of neighbors, so that of
        # [cheng_label_2010] is used
        "iblr": {
            "label": "IBLR",
            "estimator": KNeighborsLabelRanker,
            "params": {"model": "mallows", "weights": "dudani"},
            "search": NEIGHBORS_GRID_SEARCH,
        },
        # The tree stops growing on consistent nodes and on nodes with fewer than
        # 2|Y| labels, where Y is the set of labels (p. 5), read as fewer than 2|Y|
        # samples. The paper tunes no parameter
        "lrt": {
            "label": "LRT",
            "estimator": DecisionTreeLabelRanker,
            "params": {"random_state": 0},
            "data_params": min_samples_split_twice_n_labels,
        },
    },
}
