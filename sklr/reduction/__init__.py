"""Rankers that decompose ranking problems into standard learning problems."""

from sklr.reduction._labelwise import LabelwiseLabelRanker
from sklr.reduction._multiclass import MulticlassLabelRanker
from sklr.reduction._pairwise import PairwiseLabelRanker, PairwisePartialLabelRanker

__all__ = [
    "LabelwiseLabelRanker",
    "MulticlassLabelRanker",
    "PairwiseLabelRanker",
    "PairwisePartialLabelRanker",
]
