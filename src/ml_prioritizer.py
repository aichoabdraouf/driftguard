"""ML prioritizer WITHOUT context (comparison 3): sees drift flags and measurements only."""
import numpy as np

from .models import ItemRankModel
from .prioritizer import BasePrioritizer


class MLPrioritizer(BasePrioritizer):
    name = "ml"
    with_context = False

    def fit(self, snaps, items):
        self.model = ItemRankModel(self.cfg, self.with_context).fit(items)
        return self

    def score_items(self, items):
        return self.model.predict(items)
