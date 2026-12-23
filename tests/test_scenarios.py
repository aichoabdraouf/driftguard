import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

from evaluation.split import leave_one_scenario_out
from src.baseline_loader import BaselineLoader
from src.collector import SettingsCollector
from src.system import SimulatedSystem
from src.verifier import Verifier

CFG = BaselineLoader()
FILES = sorted((ROOT / "data" / "scenarios").glob("scenario_*.json"))


def test_twelve_scenarios_three_outcomes():
    assert len(FILES) == 12
    for f in FILES:
        assert set(json.loads(f.read_text())["outcomes"]) == {"full", "partial", "failed"}


@pytest.mark.parametrize("f", FILES, ids=[f.stem for f in FILES])
def test_verifier_matches_expected(f):
    sc = json.loads(f.read_text())
    for name, o in sc["outcomes"].items():
        res = Verifier(SettingsCollector(SimulatedSystem(o["post_state"])), CFG).verify(sc["targets"])
        for t, exp in o["expected_verified"].items():
            assert res["details"][t]["verified"] == exp, (f.stem, name, t)
        # the commands claimed success in every outcome; only the state tells the truth
        assert all(r["exit_code"] == 0 for r in o["command_reported"].values())
    assert any(not v for v in sc["outcomes"]["partial"]["expected_verified"].values())


def test_verifier_is_independent_of_models():
    """Importing the verifier must not pull in prioritizers, explainers, models or ML libraries."""
    code = ("import sys, src.verifier, src.collector;"
            "bad=[m for m in sys.modules if m.split('.')[0] in ('sklearn','shap') or m in "
            "('src.models','src.prioritizer','src.explainer','src.ml_prioritizer','src.ml_context_prioritizer','src.impact_analyzer')];"
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_split_never_shares_a_scenario():
    ids = np.repeat([f"S{i:02d}" for i in range(12)], 5)
    for _, tr, te in leave_one_scenario_out(ids):
        assert set(ids[tr]).isdisjoint(set(ids[te]))
