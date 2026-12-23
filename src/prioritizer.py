"""Prioritizers: how drift items are ordered.
  simple_diff : baseline order, no judgement (what a plain diff tool gives)
  rules       : baseline weight x criticality multiplier (the existing rule-based approach)
  ml          : ML without context            (src/ml_prioritizer.py)
  ml_context  : ML with context               (src/ml_context_prioritizer.py)
Every prioritizer works on a frame with one row per drift item (columns: setting + state + context)
and exposes fit(snaps, items) and score_items(items) -> np.ndarray (higher = fix first)."""
from typing import Dict, List

import numpy as np
import pandas as pd

from .features import FLAGS, derive_flags


class BasePrioritizer:
    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg

    def fit(self, snaps: pd.DataFrame, items: pd.DataFrame):
        return self

    def score_items(self, items: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def rank(self, violations, state: Dict, context: Dict) -> List[Dict]:
        """violations: list of Drift. Returns items sorted by priority."""
        if not violations:
            return []
        flags = derive_flags(state, self.cfg.thresholds)
        frame = pd.DataFrame([{**state, **flags, **context, "setting": v.setting} for v in violations])
        frame["priority"] = self.score_items(frame)
        out = []
        for v, p in zip(violations, frame["priority"]):
            out.append({"setting": v.setting, "title": v.title, "priority": float(round(p, 2)),
                        "cis": v.cis, "nist": v.nist})
        out.sort(key=lambda r: -r["priority"])
        for i, r in enumerate(out, 1):
            r["rank"] = i
        return out


class SimpleDiffPrioritizer(BasePrioritizer):
    name = "simple_diff"

    def score_items(self, items):
        pos = {s: i for i, s in enumerate(FLAGS)}
        return np.array([-pos[s] for s in items["setting"]], dtype=float)


class RulePrioritizer(BasePrioritizer):
    name = "rules"

    def score_items(self, items):
        w = {s: self.cfg.meta(s)["weight"] for s in FLAGS}
        return np.array([w[s] * self.cfg.criticality_multiplier(c)
                         for s, c in zip(items["setting"], items["asset_criticality"])], dtype=float)


def get_prioritizer(name: str, cfg):
    from .ml_context_prioritizer import MLContextPrioritizer
    from .ml_prioritizer import MLPrioritizer
    table = {"simple_diff": SimpleDiffPrioritizer, "rules": RulePrioritizer,
             "ml": MLPrioritizer, "ml_context": MLContextPrioritizer}
    if name not in table:
        raise ValueError(f"unknown prioritizer {name!r}; choose from {list(table)}")
    return table[name](cfg)
