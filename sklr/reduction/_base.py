"""Common code of the rankers that reduce ranking to standard learning problems."""

import warnings
from collections import Counter

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import FitFailedWarning
from sklearn.utils import check_random_state
from sklearn.utils.validation import has_fit_parameter

from sklr.utils._sklearn_compat import _check_sample_weight, _set_random_states


def _check_estimator_sample_weight(estimator, sample_weight, X):
    """Validate the sample weights, which the estimator has to support if given."""
    if sample_weight is None:
        return None
    if not has_fit_parameter(estimator, "sample_weight"):
        raise ValueError(
            f"The estimator {estimator!r} does not support sample weights."
        )
    return _check_sample_weight(
        sample_weight, X, dtype=np.float64, ensure_non_negative=True
    )


def _clone_estimators(estimator, n_estimators, random_state):
    """Clone the estimator, with its own random seeds for each clone.

    The ``random_state`` parameters of each clone, if any, are set to seeds drawn
    from `random_state`.
    """
    random_state = check_random_state(random_state)
    estimators = []
    for _ in range(n_estimators):
        estimators.append(clone(estimator))
        _set_random_states(estimators[-1], random_state)
    return estimators


def _fit_classifier(estimator, X, y, sample_weight, *, error_fallback):
    """Fit the estimator to some classes, falling back on their relative frequency.

    A :class:`~sklearn.dummy.DummyClassifier` is fitted instead if all the samples
    are of the same class, because many classifiers cannot be fitted to a single
    class, and if the estimator raises an error and `error_fallback` is
    ``"prior"``. Along with the fitted estimator, it returns that error, or
    ``None``, and whether the estimator was tried, which it is not for a single
    class.
    """
    kwargs = {} if sample_weight is None else {"sample_weight": sample_weight}
    prior = DummyClassifier(strategy="prior")
    if np.all(y == y[0]):
        return prior.fit(X, y, **kwargs), None, False
    try:
        return estimator.fit(X, y, **kwargs), None, True
    except Exception as error:
        if error_fallback == "raise":
            raise
        return prior.fit(X, y, **kwargs), error, True


def _check_fit_failures(results, tasks, name):
    """Check the results of the fits of the estimators of some tasks.

    Each result is a fitted estimator, the error that it raised or ``None``, and
    whether it was tried, as :func:`_fit_classifier` returns them, and `name`
    names the tasks in the messages. It warns with a
    :class:`~sklearn.exceptions.FitFailedWarning` about the tasks whose estimator
    failed, unless all the tried ones failed, which raises a :class:`ValueError`.
    Returns the fitted estimators.
    """
    estimators, errors, tried = zip(*results)
    failed = [task for task, error in zip(tasks, errors) if error is not None]
    if failed:
        # As scikit-learn does when the fits of a model selection fail, the
        # distinct errors are listed with how many tasks raised each of them
        messages = Counter(
            f"{type(error).__name__}: {error}" for error in errors if error is not None
        )
        details = "\n".join(
            f"{count} of them failed with {message}"
            for message, count in messages.items()
        )
        if len(failed) == sum(tried):
            raise ValueError(
                f"The estimator failed to fit all the {len(failed)} {name} with "
                f"more than one class.\n{details}"
            )
        warnings.warn(
            f"The estimator failed to fit the {name} {failed}, so they predict the "
            f"relative frequency of each class in their training data.\n{details}",
            FitFailedWarning,
        )
    return list(estimators)
