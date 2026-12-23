# DriftGuard (driftguard_new)

Detects security-configuration drift on Windows 11, ranks drifts **with context**, explains the risk with SHAP,
and verifies remediation **independently** (re-reads the machine, never trusts the command's exit code).

Every path is relative to this folder. Nothing needs editing after you download or move it.

## Run (Colab or local, from this folder)

```
pip install -r requirements.txt
python run_demo.py --snapshot SN00444 --remediate --live                   # end-to-end on a simulated machine
python run_demo.py --snapshot SN00444 --remediate --live --unreliable smbv1_enabled   # a fix that lies: verifier catches it
python experiments/run_all.py                                              # the four comparisons + SHAP stability
python -m pytest -q tests                                                  # 23 tests
python experiments/generate_dataset.py                                     # regenerates data/ground_truth (identical output)
python experiments/generate_scenarios.py                                   # regenerates data/scenarios (12 x 3 remediation outcomes)
python experiments/run_verification.py                                     # RQ4: independent verifier vs trusting exit codes
```
Colab: `%cd "/content/drive/MyDrive/project M2/driftguard_new"` then the commands above with `!`.
Real machine (Windows 11, PowerShell **as Administrator**): `python run_demo.py --mode windows`
(describe the machine first in `config/asset_profile.json`; fixes are a dry run unless you add `--live`).

## Structure

```
driftguard_new/
├── run_demo.py                      entry point
├── requirements.txt
├── config/
│   ├── baseline.json                expected state, naive rule weights, thresholds, CIS/NIST references
│   ├── context_schema.json          allowed context values
│   ├── asset_profile.json           the machine in real mode
│   ├── remediation_rules.json       PowerShell fix / rollback per setting (3 are manual)
│   ├── ground_truth_criteria.json   rubric that produces the labels (independent of baseline.json)
│   └── settings.json                seed, model parameters, evaluation, db path
├── src/
│   ├── collect_state.ps1            raw collection on Windows
│   ├── collector.py  system.py      SimulatedSystem / WindowsSystem
│   ├── baseline_loader.py  drift_detector.py  context_builder.py
│   ├── features.py  models.py       feature definitions, gradient-boosting models
│   ├── prioritizer.py               simple_diff + rules, factory
│   ├── ml_prioritizer.py  ml_context_prioritizer.py
│   ├── impact_analyzer.py           risk score, label, what-if per drift
│   ├── explainer.py                 SHAP (occlusion fallback)
│   ├── remediation.py  verifier.py  db.py  pipeline.py
├── evaluation/   metrics.py (nDCG, Kendall tau, Precision@k)  split.py (leave-one-scenario-out)
│                 benchmark.py  shap_stability.py
├── experiments/  run_simple_diff.py  run_rules.py  run_ml_no_context.py  run_ml_with_context.py
│                 run_all.py  generate_dataset.py
├── data/ground_truth/   snapshots (1800), drift items (5785), data dictionary
├── data/scenarios/      12 remediation scenarios x 3 outcomes (full / partial / failed) for RQ4
├── results/             output of run_all.py
└── tests/
```

## Results (leave-one-scenario-out, 12 scenarios, 1800 snapshots; mean and 95% bootstrap CI)

| method | nDCG@3 | Kendall tau | Precision@3 | top-1 hit |
|---|---|---|---|---|
| simple_diff | 0.849 | 0.227 | 0.870 | 0.655 |
| rules | 0.928 | 0.532 | 0.937 | 0.801 |
| ml (no context) | 0.927 | 0.625 | 0.932 | 0.856 |
| ml_context | 0.933 | 0.672 | 0.936 | 0.873 |

Device risk score: ML without context MAE 12.1, Spearman 0.67; with context MAE 7.9, Spearman 0.85.
SHAP rankings across the 12 folds: mean pairwise Spearman 0.90 (minimum 0.77).

How to read them: nDCG@3 and Precision@3 barely separate rules from ML (most devices have only a few drifts,
so the top 3 is almost everything, and the intervals overlap). Kendall tau and top-1 hit are where
context-aware ML pulls ahead of rules and of ML without context.

## RQ4: independent verification (12 scenarios x 3 outcomes, 108 checked settings)

| checker | accuracy | detects unfixed settings | false alarms |
|---|---|---|---|
| independent verifier (re-reads the state) | 1.00 | 1.00 | 0.00 |
| trusting the command's exit code | 0.44 | 0.00 | 0.00 |

Constructed cases (see data/scenarios/README.md): this proves the logic, not real-world performance.

## Limits you must state in the thesis

1. The data is **synthetic**. Labels come from the rubric in `config/ground_truth_criteria.json`
   (exploitability x impact, adjusted by context), which is a rubric written by the authors, not an expert panel
   and not measurements on real machines. The context-aware model can recover context effects because the rubric contains them.
   Replace or complement it with expert rankings and real snapshots before claiming real-world gains.
2. `src/collect_state.ps1` and `WindowsSystem` were written but **not run on Windows** in this build.
   Test `collect_state.ps1` alone first: it must print one JSON object with 14 non-null values
   (the audit value may be null depending on the Windows language).
3. CIS section numbers are not given on purpose; fill them from the benchmark version you cite.
4. Three settings (BitLocker, Secure Boot, updates) are marked manual: DriftGuard detects and ranks them but does not fix them.
