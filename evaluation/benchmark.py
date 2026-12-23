"""Runs one prioritizer through leave-one-scenario-out and scores it against the ground truth."""
import json
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.baseline_loader import BaselineLoader
from src.features import load_items, load_snapshots
from src.models import DeviceRiskModel
from src.paths import RESULTS
from src.prioritizer import get_prioritizer

from .metrics import kendall_tau, ndcg_at_k, precision_at_k, top1_hit
from .split import leave_one_scenario_out

METHODS = ["simple_diff", "rules", "ml", "ml_context"]


def _per_snapshot(items: pd.DataFrame, k: int) -> pd.DataFrame:
    rows = []
    for sid, g in items.groupby("snapshot_id", sort=False):
        if len(g) < 2:
            continue  # ranking one item is meaningless
        p, rel, truth = g["pred"].values, g["relevance_grade_gt"].values, g["item_score_gt"].values
        rows.append(dict(snapshot_id=sid, scenario_id=g["scenario_id"].iloc[0], n_items=len(g),
                         ndcg=ndcg_at_k(p, rel, k), kendall=kendall_tau(p, truth),
                         precision=precision_at_k(p, truth, k), top1=top1_hit(p, rel)))
    return pd.DataFrame(rows)


def _ci(x, n_boot, seed):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x)).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_method(name: str, cfg: BaselineLoader = None) -> Dict:
    cfg = cfg or BaselineLoader()
    k, n_boot = cfg.settings["evaluation"]["k"], cfg.settings["evaluation"]["bootstrap"]
    snaps = load_snapshots()
    items = load_items(snaps)
    items["pred"] = np.nan
    dev_pred = pd.Series(np.nan, index=snaps.index)

    for scn, tr, te in leave_one_scenario_out(snaps["scenario_id"]):
        tr_snaps, te_snaps = snaps.iloc[tr], snaps.iloc[te]
        tr_items = items[items.scenario_id != scn]
        te_mask = items.scenario_id == scn
        prio = get_prioritizer(name, cfg).fit(tr_snaps, tr_items)
        items.loc[te_mask, "pred"] = prio.score_items(items[te_mask])
        # device-level score, only for the ML variants (rules/simple have no device score)
        if name in ("ml", "ml_context"):
            dm = DeviceRiskModel(cfg, with_context=(name == "ml_context")).fit(tr_snaps)
            dev_pred.iloc[te] = dm.predict(te_snaps)

    per = _per_snapshot(items, k)
    res = {"method": name, "k": k, "n_snapshots_ranked": int(len(per))}
    for m in ["ndcg", "kendall", "precision", "top1"]:
        lo, hi = _ci(per[m], n_boot, cfg.settings["seed"])
        res[m] = {"mean": round(float(per[m].mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    if dev_pred.notna().all():
        res["device"] = {"mae": round(float(np.mean(np.abs(dev_pred - snaps.risk_score_gt))), 3),
                         "spearman": round(float(spearmanr(dev_pred, snaps.risk_score_gt)[0]), 4)}
    per_scn = per.groupby("scenario_id")[["ndcg", "kendall", "precision", "top1"]].mean().round(4)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    per_scn.to_csv(RESULTS / f"{name}_per_scenario.csv")
    return res
