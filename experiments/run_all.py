"""Runs the four comparisons + SHAP stability and writes results/comparison.csv.
   python experiments/run_all.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from evaluation import shap_stability
from evaluation.benchmark import METHODS, run_method
from src.paths import RESULTS

if __name__ == "__main__":
    rows = []
    for m in METHODS:
        r = run_method(m)
        row = {"method": m}
        for k in ("ndcg", "kendall", "precision", "top1"):
            row[k] = r[k]["mean"]
            row[k + "_ci95"] = f"[{r[k]['ci95'][0]}, {r[k]['ci95'][1]}]"
        row["device_mae"] = r.get("device", {}).get("mae")
        row["device_spearman"] = r.get("device", {}).get("spearman")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "comparison.csv", index=False)
    print(df.to_string(index=False))
    print("\nSHAP stability:", shap_stability.run())
