"""Loads every JSON config file once."""
import json
from pathlib import Path

from .paths import CONFIG


def _load(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


class BaselineLoader:
    def __init__(self, config_dir=None):
        d = Path(config_dir) if config_dir else CONFIG
        self.baseline = _load(d / "baseline.json")
        self.context_schema = _load(d / "context_schema.json")
        self.remediation = _load(d / "remediation_rules.json")
        self.settings = _load(d / "settings.json")
        self.asset_profile = _load(d / "asset_profile.json")

    @property
    def setting_names(self):
        return list(self.baseline["settings"].keys())

    @property
    def thresholds(self):
        return self.baseline["thresholds"]

    def meta(self, setting: str) -> dict:
        return self.baseline["settings"][setting]

    def criticality_multiplier(self, level) -> float:
        return float(self.baseline["criticality_multiplier"][str(int(level))])

    def label_for(self, score: float) -> str:
        t = self.baseline["label_thresholds"]
        names = self.baseline["label_names"]
        return names[sum(score >= x for x in t)]
