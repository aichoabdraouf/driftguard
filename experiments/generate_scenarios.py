"""Builds the remediation scenarios used to test the independent verifier (RQ4).
12 scenarios x 3 outcomes -> data/scenarios/scenario_001.json ... scenario_012.json + scenarios_index.csv
  full    : every targeted fix really applied
  partial : first target fixed; second target only half fixed when its fix has two parts
            (password length but not complexity / NLA but RDP still on), otherwise not applied; rest untouched
  failed  : nothing changed, although every command reports success (exit code 0)
Deterministic: same input data -> same files.   python experiments/generate_scenarios.py"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline_loader import BaselineLoader
from src.features import FIX_EFFECT, STATE_KEYS, derive_flags, load_items, load_snapshots

HALF_FIX = {  # settings whose fix has two parts: only the first part is applied in a 'partial' outcome
    "weak_password_policy": {"min_password_length": 12},
    "rdp_enabled": {"rdp_nla_enabled": 1},
}
N_TARGETS = 3


def build(out_dir=None):
    cfg = BaselineLoader()
    out = Path(out_dir) if out_dir else ROOT / "data" / "scenarios"
    out.mkdir(parents=True, exist_ok=True)
    snaps, items = load_snapshots(), load_items()
    fixable = {s for s, r in cfg.remediation.items() if not r.get("manual")}
    ctx_keys = list(cfg.context_schema["categorical"]) + list(cfg.context_schema["numeric"])
    rows, n = [], 0
    for scn in sorted(snaps.scenario_id.unique()):
        g = items[(items.scenario_id == scn) & items.setting.isin(fixable)]
        cnt = g.groupby("snapshot_id").size().sort_values(ascending=False, kind="stable")
        best = sorted(cnt[cnt == cnt.max()].index)[0]  # most fixable drifts, ties -> lowest id
        sub = g[g.snapshot_id == best].sort_values("rank_gt")
        targets = list(sub.setting[:N_TARGETS])
        if len(targets) < 2:
            continue
        row = snaps[snaps.snapshot_id == best].iloc[0].to_dict()
        pre = {k: (int(row[k]) if isinstance(row[k], (int, float)) else row[k]) for k in STATE_KEYS}

        def apply(effects):
            s = dict(pre)
            for e in effects:
                s.update(e)
            return s

        full = apply([FIX_EFFECT[t] for t in targets])
        partial_eff, expected_partial = [FIX_EFFECT[targets[0]]], {targets[0]: True}
        for i, t in enumerate(targets[1:], 1):
            expected_partial[t] = False
            if i == 1 and t in HALF_FIX:
                # a half fix only counts if it really leaves the setting drifted (e.g. password length 12
                # but complexity still off); if one part alone would fix it, nothing is applied
                if derive_flags(apply(partial_eff + [HALF_FIX[t]]), cfg.thresholds)[t] == 1:
                    partial_eff.append(HALF_FIX[t])
        partial = apply(partial_eff)
        n += 1
        reported = {t: {"exit_code": 0, "message": "OK"} for t in targets}  # every command claims success
        doc = {"scenario": f"scenario_{n:03d}", "source_snapshot": best, "source_scenario_id": scn,
               "context": {k: row[k] for k in ctx_keys}, "targets": targets, "pre_state": pre,
               "outcomes": {
                   "full": {"post_state": full, "command_reported": reported,
                            "expected_verified": {t: True for t in targets}},
                   "partial": {"post_state": partial, "command_reported": reported, "expected_verified": expected_partial},
                   "failed": {"post_state": dict(pre), "command_reported": reported,
                              "expected_verified": {t: False for t in targets}}}}
        # sanity: the expected labels must agree with the raw states (guards against a wrong construction)
        for name, o in doc["outcomes"].items():
            fl = derive_flags(o["post_state"], cfg.thresholds)
            for t, exp in o["expected_verified"].items():
                assert (fl[t] == 0) == exp, (doc["scenario"], name, t)
        (out / f"{doc['scenario']}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        rows.append({"scenario": doc["scenario"], "source_snapshot": best, "source_scenario_id": scn,
                     "n_targets": len(targets), "targets": " ".join(targets),
                     "half_fix_used": len(partial_eff) > 1})
    pd.DataFrame(rows).to_csv(out / "scenarios_index.csv", index=False)
    return rows


if __name__ == "__main__":
    r = build()
    print(len(r), "scenarios written to data/scenarios/")
