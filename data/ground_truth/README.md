# data/ground_truth

These three files are NOT train/validation/test splits. There is no pre-made split: evaluation is
leave-one-scenario-out (`evaluation/split.py`), which holds out a whole `scenario_id` and asserts that
train and test never share one.

| file | rows | content |
|---|---|---|
| `driftguard_snapshots.csv` | 1800 | one device state per row (10 drift flags, 6 raw measurements, 7 context columns) + `risk_score_gt`, `risk_label_gt` |
| `driftguard_drift_items.csv` | 5785 | one drifted setting per row, for ranking: `item_score_gt`, `relevance_grade_gt` (0-4), `rank_gt` |
| `driftguard_data_dictionary.csv` | 28 | column descriptions |

12 scenarios (S01-S12) x 150 snapshots. Labels come from `config/ground_truth_criteria.json`
(exploitability x impact adjusted by context). It is a rubric written by the authors, independent of the weights in
`baseline.json`, and it is synthetic: not an expert panel and not measurements on real machines.
Regenerate (identical output): `python experiments/generate_dataset.py`.
There is no labeler/kappa column because no human labeling was done.
