"""Label rankers and partial label rankers based on the nearest neighbors."""

from sklr.neighbors._label_ranking import KNeighborsLabelRanker
from sklr.neighbors._partial_label_ranking import KNeighborsPartialLabelRanker

__all__ = ["KNeighborsLabelRanker", "KNeighborsPartialLabelRanker"]
