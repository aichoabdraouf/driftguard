"""RQ4: does independent verification catch partial and failed remediation?
Compared with trusting the command's exit code (what a naive tool does).
   python experiments/run_verification.py   ->  results/verification.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.baseline_loader import BaselineLoader
from src.collector import SettingsCollector
from src.paths import RESULTS
from src.system import SimulatedSystem
from src.verifier import Verifier


def main():
    cfg = BaselineLoader()
    files = sorted((ROOT / "data" / "scenarios").glob("scenario_*.json"))
    if not files:
        raise SystemExit("no scenarios: run experiments/generate_scenarios.py first")
    rows = []
    for f in files:
        sc = json.loads(f.read_text(encoding="utf-8"))
        for outcome, o in sc["outcomes"].items():
            ver = Verifier(SettingsCollector(SimulatedSystem(o["post_state"])), cfg)  # reads ONLY the state
            res = ver.verify(sc["targets"])
            for t in sc["targets"]:
                rows.append({"scenario": sc["scenario"], "outcome": outcome, "setting": t,
                             "expected_fixed": o["expected_verified"][t],
                             "verifier_says_fixed": res["details"][t]["verified"],
                             "exit_code_says_fixed": o["command_reported"][t]["exit_code"] == 0})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "verification_items.csv", index=False)
    summ = {"n_scenarios": len(files), "n_items": len(df)}
    for name, col in [("independent_verifier", "verifier_says_fixed"), ("trust_exit_code", "exit_code_says_fixed")]:
        bad = df[~df.expected_fixed]   # items that were NOT really fixed
        good = df[df.expected_fixed]
        summ[name] = {
            "accuracy": round(float((df[col] == df.expected_fixed).mean()), 4),
            "detects_unfixed (recall)": round(float((~bad[col]).mean()), 4),
            "false_alarms_on_fixed": round(float((~good[col]).mean()), 4)}
    by = df.groupby("outcome").apply(lambda g: round(float((g.verifier_says_fixed == g.expected_fixed).mean()), 4),
                                     include_groups=False)
    summ["verifier_accuracy_by_outcome"] = by.to_dict()
    summ["note"] = ("Constructed cases: this checks that the verification logic is correct, it is not a statistical "
                    "result. Real evidence needs runs on a Windows 11 VM.")
    (RESULTS / "verification.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
