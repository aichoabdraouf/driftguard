"""Leave-one-scenario-out: every scenario is held out once. A random split would leak
because snapshots of the same scenario resemble each other."""
import numpy as np


def leave_one_scenario_out(scenario_ids):
    scenario_ids = np.asarray(scenario_ids)
    for s in sorted(set(scenario_ids)):
        test = scenario_ids == s
        tr, te = np.where(~test)[0], np.where(test)[0]
        # leakage guard: train and test must never share a scenario
        assert set(scenario_ids[tr]).isdisjoint(set(scenario_ids[te])), "LEAKAGE between train and test scenarios"
        yield s, tr, te
