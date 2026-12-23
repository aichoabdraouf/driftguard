"""Model-family check: same features, same LOSO split, only the learner changes.
Also: SHAP top-k Jaccard across 5 seeds, and SHAP fidelity vs permutation ablation."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.baseline_loader import BaselineLoader
from src.features import device_frame, load_snapshots
from src.paths import RESULTS

from .split import leave_one_scenario_out


def _families(seed):
    return {"linear (Ridge)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "random_forest": RandomForestRegressor(n_estimators=200, max_depth=6, random_state=seed, n_jobs=-1),
            "gradient_boosting": GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                           subsample=0.8, random_state=seed)}


def run(top_k=5, seeds=(0, 1, 2, 3, 4)):
    cfg = BaselineLoader()
    snaps = load_snapshots()
    y = snaps["risk_score_gt"].values
    out = {"families": {}}
    for ctx in (False, True):
        X = device_frame(snaps, ctx)
        for name in _families(0):
            pred = np.zeros(len(y))
            for _, tr, te in leave_one_scenario_out(snaps["scenario_id"]):
                m = _families(cfg.settings["seed"])[name].fit(X.values[tr], y[tr])
                pred[te] = np.clip(m.predict(X.values[te]), 0, 100)
            out["families"][f"{name} | {'context' if ctx else 'no_context'}"] = {
                "MAE": round(float(np.mean(np.abs(pred - y))), 2),
                "spearman": round(float(spearmanr(pred, y)[0]), 3)}
    # SHAP stability over seeds + fidelity (context model, gradient boosting)
    X = device_frame(snaps, True)
    tops, imps, fid = [], [], []
    for s in seeds:
        m = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                      random_state=s).fit(X.values, y)
        sv = shap.TreeExplainer(m).shap_values(X.values)
        imp = pd.Series(np.abs(sv).mean(0), index=X.columns)
        base = np.mean(np.abs(m.predict(X.values) - y))
        rng, abl = np.random.RandomState(s), {}
        for c in X.columns:
            Xp = X.copy(); Xp[c] = rng.permutation(Xp[c].values)
            abl[c] = np.mean(np.abs(m.predict(Xp.values) - y)) - base
        fid.append(spearmanr(imp, pd.Series(abl))[0])
        tops.append(set(imp.nlargest(top_k).index)); imps.append(imp)
    jac = [len(a & b) / len(a | b) for a, b in combinations(tops, 2)]
    out["shap_seed_stability"] = {"seeds": len(seeds), f"mean_jaccard_top{top_k}": round(float(np.mean(jac)), 3),
                                  "min_jaccard": round(float(np.min(jac)), 3)}
    out["shap_fidelity_vs_ablation_spearman"] = round(float(np.mean(fid)), 3)
    out["note"] = "in-sample SHAP/ablation (explanations of the fitted model, not generalisation)"
    (RESULTS / "model_families.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
