"""Diff of the current state against baseline.json."""
from dataclasses import dataclass
from typing import Dict, List

from .features import derive_flags


@dataclass
class Drift:
    setting: str
    expected: int
    current: int
    title: str
    cis: str
    nist: str
    weight: int


class DriftDetector:
    def __init__(self, cfg):
        self.cfg = cfg

    def flags(self, state: Dict) -> Dict[str, int]:
        return derive_flags(state, self.cfg.thresholds)

    def detect(self, state: Dict) -> List[Drift]:
        flags = self.flags(state)
        out = []
        for name in self.cfg.setting_names:  # baseline order
            m = self.cfg.meta(name)
            if flags[name] != m["expected"]:
                out.append(Drift(name, m["expected"], flags[name], m["title"], m["cis"], m["nist"], m["weight"]))
        return out
