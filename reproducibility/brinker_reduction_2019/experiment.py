"""Protocol of [brinker_reduction_2019] for RPC and LR2MC."""

from experiments.datasets import missing_labels_scenarios
from sklearn.model_selection import RepeatedKFold
from sklearn.tree import DecisionTreeClassifier

from sklr.reduction import MulticlassLabelRanker, PairwiseLabelRanker

# The number of labels of each dataset of Table 1 (p. 213), which bounds the size of
# the subsets of LR2MC
N_LABELS = {
    "authorship": 4,
    "bodyfat": 7,
    "calhousing": 4,
    "cpu": 5,
    "fried": 5,
    "glass": 6,
    "housing": 6,
    "iris": 3,
    "segment": 7,
    "stock": 5,
    "vehicle": 4,
    "wine": 3,
}

PAPER = {
    "citation": "Brinker and Hüllermeier (2019)",
    "title": "A reduction of label ranking to multiclass classification",
    # The datasets of Table 1 (p. 213), those of [cheng_label_2010] with at most seven
    # labels
    "datasets": {"tag": "label-ranking", "names": list(N_LABELS)},
    # Complete training rankings (p. 206)
    "scenarios": missing_labels_scenarios([0]),
    # Kendall's tau, that of Table 2 (p. 214)
    "metrics": ["kendall_tau"],
    # Five repetitions of a ten-fold cross-validation (p. 213)
    "cross_validation": {
        "outer": RepeatedKFold(n_splits=10, n_repeats=5, random_state=0),
    },
    "methods": {
        # The decision tree of scikit-learn stands for J48 of Weka, the base learner
        # of Table 2 (p. 214). The paper tunes no parameter
        "rpc": {
            "label": "RPC",
            "estimator": PairwiseLabelRanker,
            "params": {"estimator": DecisionTreeClassifier(random_state=0)},
        },
        # Each one only on the datasets with at least as many labels (p. 214), with
        # the decision tree of scikit-learn, its default estimator, in place of J48.
        # The paper tunes no parameter
        **{
            f"lr2mc_{k}": {
                "label": f"LR2MC-{k}",
                "estimator": MulticlassLabelRanker,
                "params": {"subset_size": k, "random_state": 0},
                "datasets": [name for name, n in N_LABELS.items() if n >= k],
            }
            for k in range(2, 8)
        },
    },
}
