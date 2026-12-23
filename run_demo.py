"""End-to-end demo.  Examples (run from this folder, no path to edit):
  python run_demo.py --snapshot SN00500 --remediate --live
  python run_demo.py --snapshot SN00500 --remediate --live --unreliable firewall_disabled
  python run_demo.py --mode windows                 (real machine, PowerShell as Administrator)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.baseline_loader import BaselineLoader
from src.features import load_snapshots
from src.pipeline import DriftGuardPipeline, to_text, train_components
from src.system import SimulatedSystem, WindowsSystem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["simulate", "windows"], default="simulate")
    ap.add_argument("--snapshot", default="SN00500", help="snapshot from data/ground_truth (simulate mode)")
    ap.add_argument("--prioritizer", default="ml_context", choices=["simple_diff", "rules", "ml", "ml_context"])
    ap.add_argument("--remediate", action="store_true")
    ap.add_argument("--live", action="store_true", help="really execute fixes (default: dry run)")
    ap.add_argument("--unreliable", nargs="*", default=[], help="simulated fixes that lie about success")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--save-db", action="store_true")
    a = ap.parse_args()

    cfg = BaselineLoader()
    if a.mode == "simulate":
        system, row = SimulatedSystem.from_snapshot(a.snapshot, a.unreliable)
        context = {k: row[k] for k in list(cfg.context_schema["categorical"]) + list(cfg.context_schema["numeric"])}
        exclude = row["scenario_id"]   # the model never saw this machine's scenario
        print(f"Snapshot {a.snapshot} (scenario {exclude}); models trained WITHOUT that scenario.\n")
    else:
        system, context, exclude = WindowsSystem(), None, None  # context from config/asset_profile.json

    device, prio = train_components(cfg, a.prioritizer, exclude)
    pipe = DriftGuardPipeline(system, device, prio, cfg, context, save_to_db=a.save_db)
    print(to_text(pipe.run(remediate=a.remediate, top_k=a.top_k, dry_run=not a.live)))


if __name__ == "__main__":
    main()
