"""Datasets, scenarios, metrics, cross-validation and methods of each paper.

Each paper has a directory named by its citation key, whose ``experiment.py``
declares its protocol in ``PAPER``, collected here in ``PAPERS``. It declares the
short citation and the title of the paper, which the documentation shows, and the
tag of its datasets in OpenML and their names there, and its scenarios, each with a
description and the function that transforms the training rankings in it, which
receives them and a random state, or ``None`` to train with them as they are. It
also declares the names of its metrics in ``METRICS``, the first of which chooses
the parameters in the inner cross-validation, and its cross-validation: the outer
splitter, each fold of each of whose repetitions is run as a separate job, and, if
some method has a search, the inner splitter that chooses its parameters in each
outer training fold. Finally, it declares the name of each method in the paper, its
estimator, its fixed parameters, those that depend on the training data, if any, as
a function that receives the samples and rankings of each training fold and returns
them, the search that chooses the others with the inner cross-validation, if any, as
described in ``experiments.search``, and the names of the datasets that the method
applies to, if it does not apply to all of them. The methods that several papers
configure in the same way are in ``experiments.methods``.
"""

import importlib.util
from pathlib import Path

from experiments.datasets import load_dataset
from experiments.metrics import METRICS

__all__ = [
    "METRICS",
    "PAPERS",
    "load_dataset",
    "make_ranker",
    "n_folds",
    "n_repetitions",
]


def load_paper(path):
    """Load the protocol of a paper from its ``experiment.py``."""
    spec = importlib.util.spec_from_file_location(path.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PAPER


PAPERS = {
    path.parent.name: load_paper(path)
    for path in sorted(Path(__file__).parents[2].glob("*/experiment.py"))
}


def n_repetitions(splitter):
    """Count the repetitions of a splitter, one if it does not repeat its splits."""
    return getattr(splitter, "n_repeats", 1)


def n_folds(splitter):
    """Count the folds of each repetition of a splitter."""
    return splitter.get_n_splits() // n_repetitions(splitter)


def make_ranker(paper, method, n_jobs):
    """Build the ranker of a method of a paper, with its fixed parameters.

    `n_jobs` is passed to the rankers that have that parameter.
    """
    method = PAPERS[paper]["methods"][method]
    ranker = method["estimator"](**method["params"])
    if "n_jobs" in ranker.get_params():
        ranker.set_params(n_jobs=n_jobs)
    return ranker
