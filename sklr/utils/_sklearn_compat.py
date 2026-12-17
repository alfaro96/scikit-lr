"""Private API of scikit-learn used by scikit-lr.

The private API of scikit-learn may change without deprecation, so the rest of
:mod:`sklr` imports it only from this module, and the ``no-private-sklearn-imports``
pre-commit hook enforces it. scikit-lr is built and run against a single minor
release of scikit-learn, so each name is imported here as that release defines it.
When moving to a new minor release, the names that have changed are adapted here,
keeping the interface that the rest of the package uses.

As scikit-learn does with the upcoming releases of its own dependencies, a change
of the upcoming release that breaks scikit-lr is adapted here as soon as the
"Upcoming scikit-learn" workflow finds it, with a condition on the version of
scikit-learn that keeps the code of the release that scikit-lr is built against
next to the code of the upcoming one. The former is removed when moving to the
upcoming release.
"""

from contextlib import contextmanager
from functools import partial
from unittest import mock

import sklearn
from sklearn.base import _fit_context
from sklearn.ensemble._base import _set_random_states
from sklearn.neighbors._base import KNeighborsMixin, NeighborsBase, _get_weights
from sklearn.tree._classes import BaseDecisionTree
from sklearn.utils._param_validation import (
    HasMethods,
    Interval,
    StrOptions,
    validate_params,
)
from sklearn.utils.optimize import _check_optimize_result
from sklearn.utils.validation import _check_sample_weight, _num_samples

__all__ = [
    "BaseDecisionTree",
    "HasMethods",
    "Interval",
    "KNeighborsMixin",
    "NeighborsBase",
    "StrOptions",
    "_check_optimize_result",
    "_check_sample_weight",
    "_fit_context",
    "_fit_tree",
    "_get_weights",
    "_num_samples",
    "_patch_enforce_estimator_tags_y",
    "_set_random_states",
    "_validate_tree_X_predict",
    "validate_params",
]

# The development versions count as the release that they prepare, as the base
# versions of the dependencies of scikit-learn do in sklearn.utils.fixes
SKLEARN_VERSION = tuple(int(part) for part in sklearn.__version__.split(".")[:2])


def _fit_tree(tree, X, y, sample_weight):
    """Build a decision tree of scikit-learn from validated data.

    `X` is a float32 array, which may have missing values, or a CSC matrix with
    sorted indices of type ``intc``.
    """
    if SKLEARN_VERSION < (1, 11):
        tree._fit(
            X,
            y,
            sample_weight=sample_weight,
            check_input=False,
            missing_values_in_feature_mask=(
                tree._compute_missing_values_in_feature_mask(X)
            ),
        )
    else:
        X, y, sample_weight, fit_kwargs = tree._validate_and_preprocess_input(
            X, y, sample_weight, reset=True, check_input=False
        )
        tree._fit_validated(X, y, sample_weight, **fit_kwargs)


def _validate_tree_X_predict(tree, X, check_input):
    """Validate the samples to predict with a fitted decision tree of scikit-learn."""
    if SKLEARN_VERSION < (1, 11):
        return tree._validate_X_predict(X, check_input)
    return tree._validate_and_preprocess_input(X, reset=False, check_input=check_input)


@contextmanager
def _patch_enforce_estimator_tags_y(enforce_estimator_tags_y):
    """Make the common checks of scikit-learn adapt their targets with another function.

    The common checks build their targets for classifiers and regressors, and adapt
    them to the tags of the estimator with a private function that they look up in
    their module at each call. While the context is active, it is replaced by
    `enforce_estimator_tags_y`, which receives the replaced function as its first
    argument, followed by the estimator and the target.
    """
    # The module of the checks imports pytest, so it is only imported when the
    # checks run, instead of whenever this module is imported
    from sklearn.utils import estimator_checks

    replaced = estimator_checks._enforce_estimator_tags_y
    with mock.patch.object(
        estimator_checks,
        "_enforce_estimator_tags_y",
        partial(enforce_estimator_tags_y, replaced),
    ):
        yield
