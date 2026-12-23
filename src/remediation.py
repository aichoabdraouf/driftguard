"""Applies fixes from config/remediation_rules.json. dry_run=True (default) executes nothing."""
from typing import Dict, List


class Remediator:
    def __init__(self, system, cfg, dry_run: bool = True):
        self.system, self.cfg, self.dry_run = system, cfg, dry_run

    def remediate(self, settings: List[str]) -> List[Dict]:
        out = []
        for s in settings:
            rule = self.cfg.remediation.get(s)
            if rule is None or rule.get("manual"):
                out.append({"setting": s, "status": "manual_required",
                            "note": (rule or {}).get("explanation", "no rule")})
                continue
            if self.dry_run:
                out.append({"setting": s, "status": "dry_run", "command": rule["fix"]})
                continue
            res = self.system.run_fix(s, rule["fix"])
            out.append({"setting": s, "status": "executed", "command": rule["fix"],
                        "exit_code": res.exit_code, "message": res.message})
        return out
