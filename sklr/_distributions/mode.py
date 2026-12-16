"""Mode of the Mallows or the Plackett-Luce model of possibly incomplete rankings.

The arguments are not checked: the rankings must be valid and without ties, the
weights non-negative and not all zero, and the other arguments within their range.
"""

import numpy as np
from scipy.stats import rankdata

from sklr._distributions import mallows, plackett_luce


def estimate_mode_batch(
    y, sample_weight, *, model, max_iter=None, tol=1e-6, n_threads=1
):
    """Estimate the mode of the probability model of each group of rankings.

    The mode of the Mallows model is its center ranking, and that of the
    Plackett-Luce model ranks the labels by decreasing parameters, with the label of
    smaller index first on ties. ``max_iter=None`` means the default number of
    iterations of `model`. `y` has shape ``(n_groups, n_samples, n_labels)`` and
    `sample_weight` shape ``(n_groups, n_samples)``. Returns the mode of each group,
    of shape ``(n_groups, n_labels)``.
    """
    module = mallows if model == "mallows" else plackett_luce
    if max_iter is None:
        max_iter = module.DEFAULT_MAX_ITER
    if model == "mallows":
        return mallows.estimate_center_batch(
            y, sample_weight, max_iter=max_iter, n_threads=n_threads
        )
    parameters = plackett_luce.estimate_parameters_batch(
        y, sample_weight, max_iter=max_iter, tol=tol, n_threads=n_threads
    )
    return rankdata(-parameters, method="ordinal", axis=1).astype(np.intp)
