import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import kendall_tau, ndcg_at_k
from experiments.generate_dataset import generate
from src.baseline_loader import BaselineLoader
from src.context_builder import ContextBuilder
from src.features import CTX_CAT, FLAGS, derive_flags, device_columns, load_snapshots
from src.pipeline import DriftGuardPipeline, train_components
from src.system import SimulatedSystem

CFG = BaselineLoader()


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_flags_match_baseline_and_schema():
    assert FLAGS == CFG.setting_names
    assert CTX_CAT == CFG.context_schema["categorical"]
    assert len(device_columns(True)) > len(device_columns(False))


def test_derive_flags_thresholds():
    row = load_snapshots().iloc[0].to_dict()
    row.update(min_password_length=7, password_complexity=1, days_since_patch=46)
    f = derive_flags(row, CFG.thresholds)
    assert f["weak_password_policy"] == 1 and f["patch_overdue"] == 1
    row.update(min_password_length=8, days_since_patch=45)
    f = derive_flags(row, CFG.thresholds)
    assert f["weak_password_policy"] == 0 and f["patch_overdue"] == 0


def test_dataset_is_reproducible():
    with tempfile.TemporaryDirectory() as d:
        generate(d)
        for n in ("driftguard_snapshots.csv", "driftguard_drift_items.csv"):
            assert _sha(Path(d) / n) == _sha(ROOT / "data" / "ground_truth" / n)


def test_dataset_has_no_duplicate_rows():
    s = load_snapshots().drop(columns=["snapshot_id", "scenario_id", "risk_score_gt", "risk_label_gt"])
    assert not s.duplicated().any()


def test_metrics():
    assert ndcg_at_k([3, 2, 1], [4, 2, 0]) == pytest.approx(1.0)
    assert ndcg_at_k([1, 2, 3], [4, 2, 0]) < 1.0
    assert kendall_tau([3, 2, 1], [30, 20, 10]) == pytest.approx(1.0)


def test_context_validation():
    cb = ContextBuilder(CFG)
    assert cb.build()["asset_role"] in CTX_CAT["asset_role"]
    bad = dict(CFG.asset_profile, network_exposure="moon")
    with pytest.raises(ValueError):
        cb.build(bad)


@pytest.fixture(scope="module")
def parts():
    return train_components(CFG, "ml_context", exclude_scenario="S03")


def _busiest_snapshot():
    s = load_snapshots()
    return s[s.scenario_id == "S03"].sort_values("n_drifts").iloc[-1].snapshot_id


def _ctx(row):
    return {k: row[k] for k in list(CFG.context_schema["categorical"]) + list(CFG.context_schema["numeric"])}


def test_pipeline_end_to_end_and_independent_verification(parts):
    device, prio = parts
    sid = _busiest_snapshot()
    # honest system: fixes work
    system, row = SimulatedSystem.from_snapshot(sid)
    rep = DriftGuardPipeline(system, device, prio, CFG, _ctx(row)).run(remediate=True, top_k=3, dry_run=False)
    assert rep["n_drifts"] >= 3 and rep["ranking"][0]["rank"] == 1
    assert rep["verification"]["all_verified"] is True
    assert rep["risk_after"] < rep["risk"]["risk_score"]
    # lying system: the top fix reports success but changes nothing -> verifier must catch it
    top = rep["ranking"][0]["setting"]
    system2, row2 = SimulatedSystem.from_snapshot(sid, unreliable=[top])
    rep2 = DriftGuardPipeline(system2, device, prio, CFG, _ctx(row2)).run(remediate=True, top_k=3, dry_run=False)
    exe = {x["setting"]: x for x in rep2["remediation"] if x["status"] == "executed"}
    if top in exe:
        assert exe[top]["exit_code"] == 0            # command says OK
        assert rep2["verification"]["details"][top]["verified"] is False  # state says NOT fixed
        assert rep2["verification"]["all_verified"] is False


def test_dry_run_changes_nothing(parts):
    device, prio = parts
    system, row = SimulatedSystem.from_snapshot(_busiest_snapshot())
    before = system.read_state()
    rep = DriftGuardPipeline(system, device, prio, CFG, _ctx(row)).run(remediate=True, dry_run=True)
    assert system.read_state() == before
    assert "skipped" in rep["verification"]
