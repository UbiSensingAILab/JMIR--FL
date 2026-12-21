"""Data file and audits for the full run with native AutoGluon NN_TORCH clients (study Python).

Protocol: results/psyche_fl/autogluon_primary/PROTOCOL.md.

Reads the cached data set of the main study, removes the test participants at once, and writes plain arrays for
the AutoGluon environment: the three input blocks, the primary outcome, the partition of every row
(fitting / inner / reference / validation), an anonymous participant index and the client of every training row
for seeds 1 to 5. Audits written before training:
  data_audit.json       counts and overlap counts between the partitions (no participant code), test participants = 0
  feature_schema.json   fixed order of the inputs, their kind (binary or not), missing values, leakage checks

Usage (from scripts/psyche_fl):  python agp_prepare.py
Research data (PSYCHE-D; REB25-1587_MOD1 handling): the data file stays under research_datasets/ (git-ignored).
"""
from __future__ import annotations
import hashlib, itertools, json
import numpy as np
from sklearn.model_selection import train_test_split
from config import S, OUTCOME, BASE_PRIVATE, ROOT, CONFIGS
import partition as P
from run_experiments import dataset
import fed_followups as FF

assert OUTCOME == "phq10"
PRIV = BASE_PRIVATE / "autogluon_primary"
OUT = ROOT / "results" / "psyche_fl" / "autogluon_primary"
SETS = ("fitting", "inner", "reference", "validation")
h = lambda *a: hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in a)).hexdigest()[:16]


def main():
    PRIV.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    d = dataset(); coh, split = d["cohort"], d["split"]
    n_test = len(split["test"])
    keep = coh.pid.isin(set(split["train"]) | set(split["val"]) | set(split["public"])).to_numpy()     # test participants are dropped here
    c = coh[keep].reset_index(drop=True); blocks = {b: d[b][keep].reset_index(drop=True) for b in "WCQ"}
    del d, coh
    assert not set(c.pid) & set(split["test"]) and (c.y == (c.phq9_score_end >= S.phq9_cutoff)).all()
    tp = c[c.pid.isin(set(split["train"]))].groupby("pid").y.max()
    fit, inner = train_test_split(tp.index.to_numpy(), test_size=FF.INNER_FRAC, random_state=FF.INNER_SEED, stratify=tp.to_numpy())
    e = FF.load_exp()                                                 # the follow-ups of 2026-12-09: same people, same wearable matrix
    assert set(fit) == set(e["fit"]) and set(inner) == set(e["inner"]) and np.array_equal(blocks["W"].to_numpy(float), e["X"], equal_nan=True)
    pids = {"fitting": set(fit), "inner": set(inner), "reference": set(split["public"]), "validation": set(split["val"])}
    y = c.y.to_numpy().astype(np.int64); pid = c.pid.to_numpy()
    part = np.full(len(c), -1, np.int8)
    for k, name in enumerate(SETS): part[np.isin(pid, list(pids[name]))] = k
    assert (part >= 0).all()
    pidx = np.unique(pid, return_inverse=True)[1].astype(np.int32)
    out = {"y": y, "part": part, "pidx": pidx}
    clients = {}
    for seed in S.seeds:
        g = P.assign_clients(split["train"], seed); cl = np.full(len(c), -1, np.int8)
        for i, members in enumerate(g): cl[np.isin(pid, members)] = i
        assert ((cl >= 0) == (part <= 1)).all(); out[f"client_s{seed}"] = cl
        clients[str(seed)] = [{"client": i + 1, "fitting_participants": int(len(set(m) & pids["fitting"])), "fitting_assessments": int(((cl == i) & (part == 0)).sum()),
                               "fitting_positive": int(y[(cl == i) & (part == 0)].sum()), "inner_participants": int(len(set(m) & pids["inner"])),
                               "inner_assessments": int(((cl == i) & (part == 1)).sum()), "inner_positive": int(y[(cl == i) & (part == 1)].sum())} for i, m in enumerate(g)]
    # ---- inputs: fixed order, neutral names in the data file, real names in the schema
    schema = {"order_note": "the column order of every configuration is the order of its blocks (W, C, Q) and, inside a block, the order below", "blocks": {}, "configurations": {}}
    fitmask = part == 0
    for b in "WCQ":
        X = blocks[b].to_numpy(float); names = list(blocks[b].columns); out[f"X_{b}"] = X
        assert not any(n in ("phq9_score_end", "phq9_cat_end", "y", "y_phq10", "y_worsening", "target_month", "pid") for n in names)
        if b in "WC": assert not any("phq" in n.lower() for n in names)
        cols = []
        for j, n in enumerate(names):
            v = X[:, j]; ok = ~np.isnan(v); vals = np.unique(v[ok])
            two = 0; allmiss = 0                                      # in how many (seed, client) fitting sets AutoGluon's own rule would not treat the input as continuous
            for seed in S.seeds:
                for i in range(S.n_clients):
                    w = v[(out[f"client_s{seed}"] == i) & fitmask]
                    two += int(len(np.unique(w[~np.isnan(w)])) + int(np.isnan(w).any()) == 2); allmiss += int(np.isnan(w).all())
            cols.append({"position": j, "code": f"{b.lower()}{j:03d}", "name": n, "distinct_values": int(len(vals)), "binary_0_1": bool(len(vals) == 2 and set(vals) <= {0.0, 1.0}),
                         "two_valued": bool(len(vals) == 2), "missing_share": float(1 - ok.mean()),
                         "client_fitting_sets_with_two_distinct_values_incl_missing": two, "client_fitting_sets_all_missing": allmiss, "of_client_fitting_sets": len(S.seeds) * S.n_clients})
        schema["blocks"][b] = {"n_inputs": len(names), "n_two_valued": sum(x["two_valued"] for x in cols), "n_binary_0_1": sum(x["binary_0_1"] for x in cols),
                               "n_inputs_that_autogluon_would_one_hot_in_at_least_one_client": sum(x["client_fitting_sets_with_two_distinct_values_incl_missing"] > 0 for x in cols),
                               "n_inputs_that_autogluon_would_one_hot_in_some_but_not_all_clients": sum(0 < x["client_fitting_sets_with_two_distinct_values_incl_missing"] < x["of_client_fitting_sets"] for x in cols),
                               "n_inputs_all_missing_in_at_least_one_client": sum(x["client_fitting_sets_all_missing"] > 0 for x in cols), "sha_inputs": h(X), "columns": cols}
    for cfg, bl in CONFIGS.items():
        schema["configurations"][cfg] = {"blocks": list(bl), "n_inputs": int(sum(schema["blocks"][b]["n_inputs"] for b in bl)),
                                         "sha_order": hashlib.sha256("|".join(x["code"] for b in bl for x in schema["blocks"][b]["columns"]).encode()).hexdigest()[:16]}
    schema["questionnaire_inputs"] = [x["name"] for x in schema["blocks"]["Q"]["columns"]]
    schema["leakage_checks"] = {"no_outcome_or_target_column_among_inputs": True, "no_phq_column_in_W_or_C": True,
                                "timing": "features.py: every input is recorded at or before the prediction time T; the PHQ-9 at T equals the previous quarter's end value (asserted when the cohort is built)",
                                "preprocessing": "statistics from the inputs of the fitting participants only; labels are not read by any preprocessing step"}
    np.savez_compressed(PRIV / "data.npz", **out)
    visit = (c.pid.astype(str) + "_" + c.target_month.astype(str)).to_numpy(); assert len(set(visit)) == len(visit)
    audit = {"written_before_training": True, "test_participants_of_the_main_study": int(n_test), "test_participants_in_data_file": int(len(set(pid) & set(split["test"]))),
             "participants_in_data_file": int(len(set(pid))), "assessments_in_data_file": int(len(c)),
             "partitions": {name: {"participants": int(len(pids[name])), "assessments": int((part == k).sum()), "positive": int(y[part == k].sum()),
                                   "prevalence": float(y[part == k].mean())} for k, name in enumerate(SETS)},
             "overlap_counts_participants": {f"{a} & {b}": int(len(pids[a] & pids[b])) for a, b in itertools.combinations(SETS, 2)},
             "overlap_counts_with_test": {name: int(len(pids[name] & set(split["test"]))) for name in SETS},
             "participants_with_assessments_in_more_than_one_partition": int((np.array([len(set(part[pidx == i])) for i in range(pidx.max() + 1)]) > 1).sum()),
             "same_labelled_fitting_pool_for_both_methods": True, "clients_by_seed": clients,
             "validation_hashes": {"visits": hashlib.sha256("|".join(visit[part == 3]).encode()).hexdigest()[:16], "labels": h(y[part == 3])},
             "matches_followups_2026_12_09": {"fitting_and_inner_participants": True, "wearable_matrix": True},
             "sha256_data_file": hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest()}
    assert audit["test_participants_in_data_file"] == 0 and not any(audit["overlap_counts_participants"].values()) and not any(audit["overlap_counts_with_test"].values())
    assert audit["participants_with_assessments_in_more_than_one_partition"] == 0
    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=1)); (OUT / "feature_schema.json").write_text(json.dumps(schema, indent=1))
    print(json.dumps({k: v for k, v in audit.items() if k != "clients_by_seed"}, indent=1))
    print(json.dumps({b: {k: v for k, v in s.items() if k != "columns"} for b, s in schema["blocks"].items()}, indent=1))
    print("two-valued inputs:", [(x["code"], x["name"], x["client_fitting_sets_with_two_distinct_values_incl_missing"]) for b in "WCQ" for x in schema["blocks"][b]["columns"] if x["client_fitting_sets_with_two_distinct_values_incl_missing"]])


if __name__ == "__main__":
    main()
