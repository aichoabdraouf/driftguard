"""Independent verification: re-reads the machine and compares with the baseline.
It never looks at what the remediation command reported (exit code or message)."""
from typing import Dict, List

from .features import derive_flags


class Verifier:
    def __init__(self, collector, cfg):
        self.collector, self.cfg = collector, cfg

    def verify(self, settings: List[str]) -> Dict:
        flags = derive_flags(self.collector.collect(), self.cfg.thresholds)  # fresh read
        details = {}
        for s in settings:
            exp = self.cfg.meta(s)["expected"]
            details[s] = {"expected": exp, "current": flags[s], "verified": flags[s] == exp}
        return {"all_verified": all(d["verified"] for d in details.values()), "details": details}
