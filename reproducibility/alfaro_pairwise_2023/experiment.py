"""Protocol of [alfaro_pairwise_2023] for IBPLR, RPC and PLRT."""

from functools import partial

from experiments.datasets import missing_labels_scenarios
from experiments.search import doubling_search, inner_train_size
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklr.neighbors import KNeighborsPartialLabelRanker
from sklr.reduction import PairwisePartialLabelRanker
from sklr.tree import DecisionTreePartialLabelRanker

PAPER = {
    "citation": "Alfaro et al. (2023)",
    "title": "Pairwise learning for the partial label ranking problem",
    # The same datasets as [alfaro_learning_2021] (Table 3, p. 4)
    "datasets": {
        "tag": "partial-label-ranking",
        "names": [
            "authorship",
            "blocks",
            "breast",
            "ecoli",
            "glass",
            "iris",
            "letter",
            "libras",
            "pendigits",
            "satimage",
            "segment",
            "vehicle",
            "vowel",
            "wine",
            "yeast",
        ],
    },
    # Complete training rankings and 30% and 60% of their labels removed (p. 5)
    "scenarios": missing_labels_scenarios([0, 0.3, 0.6]),
    "metrics": ["tau_x"],
    # Five repetitions of a ten-fold cross-validation (p. 5), and the inner five-fold
    # one of IBPLR in [alfaro_learning_2021], with the same seeds as for the other
    # papers
    "cross_validation": {
        "outer": RepeatedKFold(n_splits=10, n_repeats=5, random_state=0),
        "inner": KFold(n_splits=5, shuffle=True, random_state=0),
    },
    "methods": {
        # IBPLR and PLRT are configured as in [alfaro_learning_2021], which the
        # paper refers to for them (p. 4)
        "ibplr": {
            "label": "IBPLR",
            "estimator": KNeighborsPartialLabelRanker,
            "params": {"weights": "distance"},
            "search": partial(
                doubling_search,
                param="n_neighbors",
                start=5,
                upper=inner_train_size,
            ),
        },
        # A support vector machine with an RBF kernel and the default parameters
        # (p. 4), whose decisions are calibrated into probabilities, and no tuned
        # parameter. The inner cross-validation of the calibration fails on a pair
        # whose relations all have fewer samples than folds, or that shows two
        # relations and one of them only once, which then predicts the relative
        # frequency of each relation
        "rpc_svm": {
            "label": "RPC-SVM",
            "estimator": PairwisePartialLabelRanker,
            "params": {
                "estimator": CalibratedClassifierCV(SVC()),
                "error_fallback": "prior",
            },
        },
        # A decision tree with the default parameters (p. 4) and no tuned parameter
        "rpc_dt": {
            "label": "RPC-DT",
            "estimator": PairwisePartialLabelRanker,
            "params": {"estimator": DecisionTreeClassifier(), "random_state": 0},
        },
        # PLRT-A, PLRT-D, PLRT-E and PLRT-G, with no tuned parameter
        **{
            method: {
                "label": method.upper().replace("_", "-"),
                "estimator": DecisionTreePartialLabelRanker,
                "params": {"criterion": criterion, "random_state": 0},
                "data_params": lambda X, y: {"min_samples_split": 2 * y.shape[1]},
            }
            for method, criterion in [
                ("plrt_a", "disagreements"),
                ("plrt_d", "distance"),
                ("plrt_e", "entropy"),
                ("plrt_g", "gini"),
            ]
        },
    },
}
