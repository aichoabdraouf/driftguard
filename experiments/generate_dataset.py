"""Generates data/ground_truth/driftguard_snapshots.csv and driftguard_drift_items.csv
from config/ground_truth_criteria.json (seed fixed, output reproducible).
Run from anywhere:  python experiments/generate_dataset.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def generate(out_dir=None):
    crit = json.load(open(ROOT / "config" / "ground_truth_criteria.json", encoding="utf-8"))
    out = Path(out_dir) if out_dir else ROOT / "data" / "ground_truth"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(crit["seed"])
    ITEMS = {k: (v["exploitability"], v["impact"], int(v["network_based"])) for k, v in crit["settings"].items()}
    EXPO = crit["exposure_multiplier"]
    t1, t2, t3 = crit["label_thresholds"]
    c1, c2, c3, c4 = crit["relevance_cutoffs"]
    rows, items, sid = [], [], 0
    for sc_def in crit["scenarios"]:
        sc, role = sc_def["scenario_id"], sc_def["asset_role"]
        crit_lvl, expo, priv = sc_def["asset_criticality"], sc_def["network_exposure"], sc_def["user_privilege"]
        sens, dom, p, mob = sc_def["data_sensitivity"], sc_def["domain_joined"], sc_def["drift_probability"], sc_def["is_mobile"]
        for _ in range(crit["snapshots_per_scenario"]):
            sid += 1
            snap = f"SN{sid:05d}"
            d = {k: int(rng.random() < p * (0.6 if k in ("guest_account_enabled", "audit_policy_disabled") else 1))
                 for k in ITEMS if k not in ("weak_password_policy", "patch_overdue", "bitlocker_disabled")}
            min_len = int(rng.choice([4, 6, 8, 10, 12, 14], p=[.08, .12, .25, .25, .2, .1])) if rng.random() > p * .5 else int(rng.choice([0, 4, 6]))
            complexity = int(rng.random() > p * .6)
            d["weak_password_policy"] = int(min_len < 8 or complexity == 0)
            days = int(rng.gamma(2.0, 12 + 60 * p))
            d["patch_overdue"] = int(days > 45)
            d["bitlocker_disabled"] = int(rng.random() < p * (1.3 if mob else .8))
            nla = int(rng.random() > p) if d["rdp_enabled"] else 1
            admins = int(rng.poisson(1 + 2 * p + (1 if priv == "admin" else 0)))
            ports = int(rng.poisson(3 + (6 if expo in ("dmz", "internet_facing") else 2) + 6 * p))
            sc_item = {}
            for k, v in d.items():
                if not v:
                    continue
                E, I, net = ITEMS[k]
                if k == "rdp_enabled" and not nla: E = min(1, E + .15)
                if k == "weak_password_policy": E = min(1, E + (.1 if min_len < 6 else 0))
                if k == "patch_overdue": E = min(1, E + min(.3, days / 600))
                if k == "bitlocker_disabled": E = E + (.35 if mob else 0)
                e = E * (EXPO[expo] if net else (1.2 if mob and k == "bitlocker_disabled" else 1))
                if k in ("weak_password_policy", "guest_account_enabled") and priv in ("admin", "service"): I = min(1, I + .15)
                if k == "smbv1_enabled" and role in ("domain_controller", "file_server", "backup_server"): I = min(1, I + .1)
                i = min(1, I * (0.6 + 0.2 * sens) * (0.7 + 0.15 * crit_lvl))
                s = 100 * min(1, e / 1.5) * i * crit["item_scale"] + rng.normal(0, crit["item_noise_sd"])
                sc_item[k] = float(np.clip(s, 1, 100))
            prod = 1.0
            for s in sc_item.values():
                prod *= 1 - s / 100 * crit["device_combine_factor"]
            dev = 100 * (1 - prod)
            dev = float(np.clip(dev + rng.normal(0, crit["device_noise_sd"]), 0, 100))
            lab = "Low" if dev < t1 else "Medium" if dev < t2 else "High" if dev < t3 else "Critical"
            r = dict(snapshot_id=snap, scenario_id=sc, asset_role=role, asset_criticality=crit_lvl, network_exposure=expo,
                     user_privilege=priv, data_sensitivity=sens, domain_joined=dom, is_mobile=mob, open_ports=ports,
                     local_admin_count=admins, days_since_patch=days, min_password_length=min_len,
                     password_complexity=complexity, rdp_nla_enabled=nla, **d)
            r["n_drifts"] = sum(d.values())
            r["risk_score_gt"] = round(dev, 2)
            r["risk_label_gt"] = lab
            rows.append(r)
            for rk, (k, s) in enumerate(sorted(sc_item.items(), key=lambda x: -x[1]), 1):
                rel = 0 if s < c1 else 1 if s < c2 else 2 if s < c3 else 3 if s < c4 else 4
                items.append(dict(snapshot_id=snap, scenario_id=sc, setting=k, item_score_gt=round(s, 2),
                                  relevance_grade_gt=rel, rank_gt=rk))
    df, it = pd.DataFrame(rows), pd.DataFrame(items)
    df.to_csv(out / "driftguard_snapshots.csv", index=False, encoding="utf-8")
    it.to_csv(out / "driftguard_drift_items.csv", index=False, encoding="utf-8")
    return df, it


if __name__ == "__main__":
    df, it = generate()
    print("snapshots", df.shape, "items", it.shape)
    print(df.risk_label_gt.value_counts().to_string())
