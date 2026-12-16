"""Protocol of [cheng_labelwise_2013] for LWD and RPC."""

from experiments.datasets import missing_labels_scenarios
from experiments.methods import WEKA_RIDGE, weka_logistic_regression
from sklearn.model_selection import RepeatedKFold

from sklr.reduction import LabelwiseLabelRanker, PairwiseLabelRanker
from sklr.reduction._ordinal import OrdinalLogisticRegression

PAPER = {
    "citation": "Cheng et al. (2013)",
    "title": "Labelwise versus pairwise decomposition in label ranking",
    # The semi-synthetic datasets of Table 1 (p. 134). Its real-world datasets, sushi
    # and students, could not be obtained
    "datasets": {
        "tag": "label-ranking",
        "names": [
            "authorship",
            "glass",
            "iris",
            "pendigits",
            "segment",
            "vehicle",
            "vowel",
            "wine",
        ],
    },
    # Complete training rankings and 30% and 60% of their labels removed at random
    # (p. 134), the scenarios of the upper half of Table 2 (p. 135)
    "scenarios": missing_labels_scenarios([0, 0.3, 0.6]),
    # Kendall's tau (p. 134)
    "metrics": ["kendall_tau"],
    # Five repetitions of a ten-fold cross-validation (p. 134)
    "cross_validation": {
        "outer": RepeatedKFold(n_splits=10, n_repeats=5, random_state=0),
    },
    "methods": {
        # The ordinal logistic regression of p. 133, which the paper does not say how
        # it fits, so it has the ridge of the default logistic regression of Weka on
        # its coefficients, but not on its thresholds, which is half its alpha, and it
        # is fitted until it converges. The paper does not say which loss its rankings
        # minimize, so it is the default one. The paper tunes no parameter
        "lwd": {
            "label": "LWD",
            "estimator": LabelwiseLabelRanker,
            "params": {
                "estimator": OrdinalLogisticRegression(
                    alpha=2 * WEKA_RIDGE, max_iter=10_000
                )
            },
        },
        # The logistic regression of all the methods (p. 134), which the paper does
        # not describe further, so it is the default logistic regression of Weka, as
        # in [hullermeier_label_2008], whose scores of RPC with complete rankings
        # Table 2 repeats on the datasets that both papers share. The paper tunes no
        # parameter
        "rpc": {
            "label": "RPC",
            "estimator": PairwiseLabelRanker,
            "params": {"estimator": weka_logistic_regression()},
        },
    },
}
