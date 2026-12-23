# Remediation scenarios (RQ4: does independent verification catch incomplete fixes?)

12 scenarios x 3 outcomes, built by `experiments/generate_scenarios.py` from the ground-truth snapshots
(one snapshot per source scenario S01-S12, the one with the most fixable drifts; targets = its 3 highest-priority fixable drifts).

Each `scenario_NNN.json` holds: `source_snapshot`, `context`, `targets`, `pre_state` (raw state before the fix) and three outcomes:

| outcome | what really happened on the machine | what the commands reported |
|---|---|---|
| full    | all targeted fixes applied | exit code 0 |
| partial | first target fixed; the second one half fixed when its fix has two parts (password length without complexity, NLA without turning RDP off), otherwise not applied; the rest untouched | exit code 0 for all |
| failed  | nothing changed | exit code 0 for all |

`expected_verified[setting]` says whether the setting is really fixed; it is built from which fix was applied and
double-checked against the raw state when the files are generated. `scenarios_index.csv` lists the 12 scenarios.

Run: `python experiments/run_verification.py` -> `results/verification.json`.

Limit: these are constructed cases. They show that the verification logic is correct (and that trusting exit codes is not),
not a statistical result. Real evidence needs the same three outcomes produced on a Windows 11 VM.
