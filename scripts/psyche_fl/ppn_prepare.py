"""Data file and audit for the per-person study (no model is trained and no outcome is scored here).

Reads the cached data set of the earlier study, removes the test participants at once, checks that the remaining rows
are exactly those of the audited five-group data file (same outcome, partition and wearable matrix), and adds the
prediction month T and the personal-history block H, computed from each participant's own monthly summaries (read
through the SensorThings layer, months <= T only). Writes
  research_datasets/psyche_fl/per_person_newly/data.npz     participant-level, git-ignored
  results/psyche_fl/per_person_newly/data_audit.json        counts only
Usage (from scripts/psyche_fl):  python ppn_prepare.py
"""
from __future__ import annotations
import hashlib, json
import numpy as np
import ppn_common as C


def main():
    from config import S, OUTCOME
    from run_experiments import dataset
    import ea_common as E, sensorthings
    assert OUTCOME == "phq10"
    d = dataset(); coh, split = d["cohort"], d["split"]; n_test = len(split["test"])
    keep = coh.pid.isin(set(split["train"]) | set(split["val"]) | set(split["public"])).to_numpy()              # test participants are dropped here
    c = coh[keep].reset_index(drop=True); W = d["W"][keep].reset_index(drop=True); del d, coh
    assert not set(c.pid) & set(split["test"])
    old = E.load()                                                                                             # audited file of the five-group study (no test rows)
    pid = c.pid.to_numpy(); pidx = np.unique(pid, return_inverse=True)[1].astype(np.int32)
    assert np.array_equal(old["y"], c.y.to_numpy()) and np.array_equal(old["pidx"], pidx) and np.array_equal(old["X_W"], W.to_numpy(float), equal_nan=True)
    assert np.array_equal(old["X_Q"][:, 0], c.phq9_score_start.to_numpy(float)) and (c.y == (c.phq9_score_end >= C.CUTOFF)).all()
    T = c["T"].to_numpy(np.int16); assert set(np.unique(T)) <= {3, 6, 9} and (c.target_month.to_numpy() == T + C.HORIZON).all()
    names = list(W.columns); stat = [n for n in names if C.is_stat(n)]; assert len(names) == 111 and len(stat) == 27 and all(x in stat for x in C.CORE)
    m = sensorthings.Store().wide(properties=stat, month_ge=1, month_le=C.MONTHS); m = m[m.pid.isin(set(pid))]   # only the participants kept above
    ix = {p: i for i, p in enumerate(np.unique(pid))}; M = np.full((len(ix), C.MONTHS, len(stat)), np.nan)
    M[m.pid.map(ix).to_numpy(), m.month.to_numpy(int) - 1] = m[stat].to_numpy(float)
    Mrow = M[pidx]
    # alignment check: the window mean of the monthly values is the ordinary W input of the same statistic
    wm = C._wmean(Mrow, T); ref = W[stat].to_numpy(float); both = ~np.isnan(wm) & ~np.isnan(ref)
    assert np.allclose(wm[both], ref[both], rtol=1e-9, atol=1e-9) and (np.isnan(wm) == np.isnan(ref)).mean() > 0.999
    H, hn, core, used = C.history_block(Mrow, T, stat)
    D = {"y": old["y"], "part": old["part"], "pidx": pidx, "T": T, "X_W": old["X_W"], "X_H": H, "X_Q": old["X_Q"], "history": core}
    C.PRIV.mkdir(parents=True, exist_ok=True); C.OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.PRIV / "data.npz", **D)
    el = C.eligible(D); dev = H[:, :-2]
    audit = {"written_before_any_training": True, "source": "cached data set of the earlier study; rows identical to research_datasets/psyche_fl/autogluon_primary/data.npz (asserted)",
             "data_sha256": hashlib.sha256((C.PRIV / "data.npz").read_bytes()).hexdigest(), "test_participants_of_the_earlier_split": int(n_test), "test_participants_in_data_file": int(len(set(pid) & set(split["test"]))),
             "participants_in_data_file": int(len(ix)), "visits_in_data_file": int(len(T)), "eligible_visits_phq9_below_10_at_T": int(el.sum()),
             "w_names": names, "h_names": hn, "statistics_used_for_deviations": stat, "min_earlier_months": C.MIN_EARLIER, "zero_is_missing": list(C.ZERO_IS_MISSING), "history_available_rule": "all of " + ", ".join(C.CORE) + " defined",
             "deviations_defined_share_among_eligible": float((~np.isnan(dev[el])).mean()), "deviations_defined_share_by_T": {int(t): float((~np.isnan(dev[el & (T == t)])).mean()) for t in (3, 6, 9)},
             "history_available_by_T": {int(t): [int(core[el & (T == t)].sum()), int((el & (T == t)).sum())] for t in (3, 6, 9)},
             "leakage_checks": {"months_read_for_H": "<= T only (deviations() slices M[:T]); checked by test_ppn.py on synthetic data", "target_visit_used_for_H": False, "outcome_column_among_inputs": False,
                                "window_mean_of_monthly_values_equals_W": True},
             "counts": C.counts(D)}
    (C.OUT / "data_audit.json").write_text(json.dumps(audit, indent=1)); print(json.dumps({k: v for k, v in audit.items() if k not in ("w_names", "h_names", "statistics_used_for_deviations")}, indent=1))


if __name__ == "__main__":
    main()
