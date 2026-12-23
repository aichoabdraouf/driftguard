"""Comparison: ml_context.  Run from anywhere:  python experiments/run_ml_with_context.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.benchmark import run_method

if __name__ == "__main__":
    print(json.dumps(run_method("ml_context"), indent=2))
