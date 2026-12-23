"""The five stages: collect -> detect -> assess (context + SHAP) -> prioritize -> remediate & verify."""
from typing import Dict, Optional

import pandas as pd

from .baseline_loader import BaselineLoader
from .collector import SettingsCollector
from .context_builder import ContextBuilder
from .db import ScanDB
from .drift_detector import DriftDetector
from .features import load_items, load_snapshots
from .impact_analyzer import ImpactAnalyzer
from .models import DeviceRiskModel
from .prioritizer import get_prioritizer
from .remediation import Remediator
from .verifier import Verifier


def train_components(cfg, prioritizer: str = "ml_context", exclude_scenario: Optional[str] = None):
    """Trains what the pipeline needs. exclude_scenario keeps one scenario out (honest demo)."""
    snaps = load_snapshots()
    items = load_items(snaps)
    if exclude_scenario:
        snaps = snaps[snaps.scenario_id != exclude_scenario]
        items = items[items.scenario_id != exclude_scenario]
    device = DeviceRiskModel(cfg, with_context=True).fit(snaps)
    prio = get_prioritizer(prioritizer, cfg).fit(snaps, items)
    return device, prio


class DriftGuardPipeline:
    def __init__(self, system, device_model, prioritizer, cfg: BaselineLoader = None,
                 context: Dict = None, save_to_db: bool = False):
        self.cfg = cfg or BaselineLoader()
        self.system = system
        self.collector = SettingsCollector(system)
        self.detector = DriftDetector(self.cfg)
        self.context = ContextBuilder(self.cfg).build(context)
        self.analyzer = ImpactAnalyzer(self.cfg, device_model)
        self.prioritizer = prioritizer
        self.verifier = Verifier(self.collector, self.cfg)
        self.db = ScanDB(self.cfg) if save_to_db else None

    def run(self, remediate: bool = False, top_k: int = None, dry_run: bool = None) -> Dict:
        rem_cfg = self.cfg.settings["remediation"]
        top_k = rem_cfg["top_k"] if top_k is None else top_k
        dry_run = rem_cfg["dry_run"] if dry_run is None else dry_run

        state = self.collector.collect()                                  # 1 collect
        violations = self.detector.detect(state)                          # 2 detect
        risk = self.analyzer.analyze(state, self.context, violations)     # 3 assess
        ranking = self.prioritizer.rank(violations, state, self.context)  # 4 prioritize
        for r in ranking:
            r["risk_drop_if_fixed"] = risk["risk_drop_if_fixed"].get(r["setting"])
            r["explanation"] = self.cfg.remediation.get(r["setting"], {}).get("explanation", "")
        report = {"prioritizer": self.prioritizer.name, "context": self.context, "state": state,
                  "n_drifts": len(violations), "risk": risk, "ranking": ranking,
                  "remediation": None, "verification": None, "risk_after": None}

        if remediate and ranking:                                         # 5 remediate + verify
            targets = [r["setting"] for r in ranking[:top_k]]
            report["remediation"] = Remediator(self.system, self.cfg, dry_run).remediate(targets)
            if dry_run:
                report["verification"] = {"skipped": "dry run: nothing was changed"}
            else:
                attempted = [x["setting"] for x in report["remediation"] if x["status"] == "executed"]
                report["verification"] = self.verifier.verify(attempted)
                after_state = self.collector.collect()
                after_viol = self.detector.detect(after_state)
                report["risk_after"] = self.analyzer.analyze(after_state, self.context, after_viol)["risk_score"]
        if self.db:
            report["scan_id"] = self.db.save(report)
        return report


def to_text(report: Dict) -> str:
    c = report["context"]
    L = [f"Prioritizer: {report['prioritizer']}  |  context: {c['asset_role']}, criticality {c['asset_criticality']}, "
         f"{c['network_exposure']}, {c['user_privilege']}",
         f"Drifts: {report['n_drifts']}  |  risk {report['risk']['risk_score']} ({report['risk']['risk_label']})",
         "", "Priority list (fix first at the top):"]
    for r in report["ranking"]:
        L.append(f"  {r['rank']}. {r['setting']:<24} priority {r['priority']:>5}   risk drop if fixed: "
                 f"{r['risk_drop_if_fixed']}   [{r['nist']}]")
    L += ["", f"Main drivers of the risk score ({report['risk']['explanation_backend']}):"]
    for d in report["risk"]["drivers"]:
        L.append(f"  {d['feature']:<34} = {d['value']:<7} contribution {d['contribution']:+}")
    if report["remediation"]:
        L += ["", "Remediation:"]
        for x in report["remediation"]:
            L.append(f"  {x['setting']:<24} {x['status']}" + (f" (reported exit code {x['exit_code']})" if "exit_code" in x else ""))
    v = report["verification"]
    if v:
        L += ["", "Independent verification (state re-read from the machine):"]
        if "skipped" in v:
            L.append(f"  {v['skipped']}")
        else:
            for s, d in v["details"].items():
                L.append(f"  {s:<24} {'VERIFIED' if d['verified'] else 'NOT FIXED'}")
            L.append(f"  risk after remediation: {report['risk_after']}")
    return "\n".join(L)
