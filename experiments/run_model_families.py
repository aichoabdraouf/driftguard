"""Linear vs RF vs GBR (same features, LOSO) + SHAP seed stability. python experiments/run_model_families.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.model_families import run
if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
