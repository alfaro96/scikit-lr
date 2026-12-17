"""Protocol of [alfaro_pairwise_2023] for IBPLR, RPC and PLRT."""

from experiments.datasets import missing_labels_scenarios
from experiments.methods import IBPLR, PLRT
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklr.reduction import PairwisePartialLabelRanker

PAPER = {
    "citation": "Alfaro et al. (2023)",
    "title": "Pairwise learning for the partial label ranking problem",
    # The datasets of Table 3 (p. 4), the same as in [alfaro_learning_2021], and the
    # real-world ones of Section 5.6 (pp. 7-8)
    "datasets": {
        "tag": "partial-label-ranking",
        "names": [
            "algae",
            "authorship",
            "blocks",
            "breast",
            "ecoli",
            "glass",
            "iris",
            "letter",
            "libras",
            "movies",
            "pendigits",
            "satimage",
            "segment",
            "vehicle",
            "vowel",
            "wine",
            "yeast",
        ],
    },
    # Complete training rankings and 30% and 60% of their labels removed at random
    # (p. 5)
    "scenarios": missing_labels_scenarios([0, 0.3, 0.6]),
    # The tau_x coefficient (p. 5)
    "metrics": ["tau_x"],
    # Five repetitions of a ten-fold cross-validation (p. 5), and the inner five-fold
    # one of IBPLR in [alfaro_learning_2021]
    "cross_validation": {
        "outer": RepeatedKFold(n_splits=10, n_repeats=5, random_state=0),
        "inner": KFold(n_splits=5, shuffle=True, random_state=0),
    },
    "methods": {
        # As in [alfaro_learning_2021], which the paper refers to for it (p. 4)
        "ibplr": IBPLR,
        # A support vector machine with an RBF kernel and the default parameters
        # (p. 4), whose decisions are calibrated into probabilities. The inner
        # cross-validation of the calibration fails on a pair whose relations all
        # have fewer samples than folds, or that shows two relations and one of them
        # only once, which then predicts the relative frequency of each relation. The
        # paper tunes no parameter
        "rpc_svm": {
            "label": "RPC-SVM",
            "estimator": PairwisePartialLabelRanker,
            "params": {
                "estimator": CalibratedClassifierCV(SVC()),
                "error_fallback": "prior",
            },
        },
        # A decision tree with the default parameters (p. 4). The paper tunes no
        # parameter
        "rpc_dt": {
            "label": "RPC-DT",
            "estimator": PairwisePartialLabelRanker,
            "params": {"estimator": DecisionTreeClassifier(), "random_state": 0},
        },
        # As in [alfaro_learning_2021], which the paper refers to for them (p. 4).
        # The paper tunes no parameter
        **PLRT,
    },
}
