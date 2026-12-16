"""Protocol of [alfaro_learning_2021] for Zero-R, IBPLR and PLRT."""

from experiments.datasets import missing_labels_scenarios
from experiments.methods import IBPLR, PLRT
from sklearn.model_selection import KFold, RepeatedKFold

from sklr.dummy import DummyPartialLabelRanker

PAPER = {
    "citation": "Alfaro et al. (2021)",
    "title": "Learning decision trees for the partial label ranking problem",
    # The datasets of Table 5 (p. 905)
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
    # Complete training rankings and 30% and 60% of their labels removed at random,
    # as in [cheng_decision_2009] (p. 907)
    "scenarios": missing_labels_scenarios([0, 0.3, 0.6]),
    # The tau_x coefficient (p. 906)
    "metrics": ["tau_x"],
    # Five repetitions of a ten-fold cross-validation (p. 906), and an inner five-fold
    # one (p. 905)
    "cross_validation": {
        "outer": RepeatedKFold(n_splits=10, n_repeats=5, random_state=0),
        "inner": KFold(n_splits=5, shuffle=True, random_state=0),
    },
    "methods": {
        # The baseline, which predicts the consensus bucket order of all the
        # training rankings for every sample (p. 906). The paper tunes no parameter
        "zero_r": {
            "label": "Zero-R",
            "estimator": DummyPartialLabelRanker,
            "params": {},
        },
        # KNN-E-D in the tables
        "ibplr": IBPLR,
        # The paper tunes no parameter
        **PLRT,
    },
}
