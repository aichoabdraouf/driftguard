"""How stable are the SHAP rankings when a whole scenario is left out of training?
Trains the context-aware device model once per held-out scenario, ranks features by mean |SHAP|
on the data it was trained on, and compares the rankings across folds."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.baseline_loader import BaselineLoader
from src.explainer import Explainer
from src.features import load_snapshots
from src.models import DeviceRiskModel
from src.paths import RESULTS

from .split import leave_one_scenario_out


def run(top_n: int = 5):
    cfg = BaselineLoader()
    snaps = load_snapshots()
    imps = {}
    for scn, tr, _ in leave_one_scenario_out(snaps["scenario_id"]):
        sub = snaps.iloc[tr]
        model = DeviceRiskModel(cfg, with_context=True).fit(sub)
        ex = Explainer(model)
        imps[scn] = ex.global_importance(sub.sample(min(400, len(sub)), random_state=cfg.settings["seed"]))
    table = pd.DataFrame(imps)  # rows: features, columns: folds
    rho = [spearmanr(table[a], table[b])[0] for a, b in combinations(table.columns, 2)]
    tops = [set(table[c].nlargest(top_n).index) for c in table.columns]
    freq = pd.Series([f for t in tops for f in t]).value_counts()
    out = {"backend": ex.backend, "folds": len(table.columns),
           "mean_pairwise_spearman": round(float(np.mean(rho)), 4), "min_pairwise_spearman": round(float(np.min(rho)), 4),
           f"top{top_n}_feature_frequency": {k: int(v) for k, v in freq.items()},
           "mean_abs_shap": table.mean(axis=1).sort_values(ascending=False).round(3).head(10).to_dict()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "shap_stability.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    table.round(4).to_csv(RESULTS / "shap_importance_per_fold.csv")
    return out
