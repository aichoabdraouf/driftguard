"""Single definition of the feature columns (used by training, evaluation and the pipeline)."""
import json
from typing import Dict

import numpy as np
import pandas as pd

from .paths import CONFIG, GROUND_TRUTH

_SCHEMA = json.load(open(CONFIG / "context_schema.json", encoding="utf-8"))
_BASE = json.load(open(CONFIG / "baseline.json", encoding="utf-8"))

FLAGS = list(_BASE["settings"].keys())  # 10 drift flags, same order as baseline.json
RAW_NUM = ["rdp_nla_enabled", "min_password_length", "password_complexity",
           "days_since_patch", "open_ports", "local_admin_count"]
CTX_NUM = list(_SCHEMA["numeric"].keys())
CTX_CAT = _SCHEMA["categorical"]  # name -> allowed values
# raw measurements a collector must return (flags weak_password_policy and patch_overdue are derived)
RAW_FLAGS = [f for f in FLAGS if f not in ("weak_password_policy", "patch_overdue")]
STATE_KEYS = RAW_FLAGS + RAW_NUM


def derive_flags(state: Dict, thresholds: Dict) -> Dict[str, int]:
    """raw state -> the 10 drift flags (1 = deviates from baseline)."""
    f = {k: int(state[k]) for k in RAW_FLAGS}
    f["weak_password_policy"] = int(state["min_password_length"] < thresholds["min_password_length"]
                                    or state["password_complexity"] == 0)
    f["patch_overdue"] = int(state["days_since_patch"] > thresholds["patch_max_days"])
    return {k: f[k] for k in FLAGS}


def device_columns(with_context: bool):
    cols = list(FLAGS) + list(RAW_NUM)
    if with_context:
        cols += list(CTX_NUM)
        for c, vals in CTX_CAT.items():
            cols += [f"{c}={v}" for v in vals]
    return cols


def device_frame(df: pd.DataFrame, with_context: bool) -> pd.DataFrame:
    """Numeric matrix with a fixed column order (one-hot built from the schema, not inferred)."""
    out = pd.DataFrame(index=df.index)
    for c in FLAGS + RAW_NUM:
        out[c] = df[c].astype(float)
    if with_context:
        for c in CTX_NUM:
            out[c] = df[c].astype(float)
        for c, vals in CTX_CAT.items():
            for v in vals:
                out[f"{c}={v}"] = (df[c] == v).astype(float)
    return out[device_columns(with_context)]


def item_columns(with_context: bool):
    return device_columns(with_context) + [f"setting={s}" for s in FLAGS]


def item_frame(items: pd.DataFrame, with_context: bool) -> pd.DataFrame:
    out = device_frame(items, with_context)
    for s in FLAGS:
        out[f"setting={s}"] = (items["setting"] == s).astype(float)
    return out[item_columns(with_context)]


def load_snapshots() -> pd.DataFrame:
    return pd.read_csv(GROUND_TRUTH / "driftguard_snapshots.csv")


def load_items(snaps: pd.DataFrame = None) -> pd.DataFrame:
    snaps = load_snapshots() if snaps is None else snaps
    it = pd.read_csv(GROUND_TRUTH / "driftguard_drift_items.csv")
    return it.merge(snaps.drop(columns=["scenario_id"]), on="snapshot_id", how="left").reset_index(drop=True)


# what fixing each setting changes in the raw state (used by the simulated system and by what-if analysis)
FIX_EFFECT = {
    "firewall_disabled": {"firewall_disabled": 0},
    "rdp_enabled": {"rdp_enabled": 0, "rdp_nla_enabled": 1},
    "weak_password_policy": {"min_password_length": 12, "password_complexity": 1},
    "smbv1_enabled": {"smbv1_enabled": 0},
    "guest_account_enabled": {"guest_account_enabled": 0},
    "defender_disabled": {"defender_disabled": 0},
    "bitlocker_disabled": {"bitlocker_disabled": 0},
    "audit_policy_disabled": {"audit_policy_disabled": 0},
    "secure_boot_disabled": {"secure_boot_disabled": 0},
    "patch_overdue": {"days_since_patch": 0},
}
