"""Checks of the per-person study on made-up data (no participant data, except the last test, which reads counts only).
Run from scripts/psyche_fl:  python -m pytest test_ppn.py -q
"""
from __future__ import annotations
import json
import numpy as np
import pytest
import torch
import ppn_common as C, ppn_fl as F, ppn_eval as V


@pytest.fixture(scope="module")
def D(): return C.synthetic(3, n_p=300)


def hist(D, monthly):
    stat = [j for j, n in enumerate(D["w_names"]) if C.is_stat(n)]
    return C.history_block(monthly[D["pidx"]][:, :, stat], D["T"], [D["w_names"][j] for j in stat])


# ---- temporal leakage
def test_history_features_ignore_months_after_T(D):
    m = D["monthly"].copy(); H0 = hist(D, m)[0]
    for t in (3, 6):                                                    # overwrite everything after month 3, then after month 6
        late2 = m.copy(); late2[:, t:] = 1e6; H = hist(D, late2)[0]; r = D["T"] == t
        assert np.array_equal(H[r], H0[r], equal_nan=True)
    early = m.copy(); early[:, 0] += 5.0; assert not np.array_equal(hist(D, early)[0], H0, equal_nan=True)      # earlier months do matter


def test_ordinary_inputs_ignore_months_after_T(D):
    late = D["monthly"].copy(); r = D["T"] == 3; late[:, 3:] = 1e6
    assert np.array_equal(C._wmean(late[D["pidx"]], D["T"])[r], D["X_W"][r], equal_nan=True)


def test_outcome_and_later_scores_are_not_inputs(D):
    E = C.synthetic(3, n_p=300); assert np.array_equal(E["X_H"], D["X_H"], equal_nan=True)
    q = D["phq"][D["pidx"], D["T"] // 3]; assert np.array_equal(D["X_Q"][:, 0], q)                               # score at T, not at T + 3
    assert np.array_equal(D["y"], (D["phq"][D["pidx"], D["T"] // 3 + 1] >= C.CUTOFF).astype(int))
    for b in ("X_W", "X_H"): assert max(abs(np.corrcoef(np.nan_to_num(D[b][:, j]), D["y"])[0, 1]) for j in range(D[b].shape[1]) if np.nanstd(D[b][:, j]) > 0) < 0.9


def test_deviation_definition_by_hand():
    M = np.full((1, C.MONTHS, 2), np.nan); M[0, :6, 0] = [10, 12, np.nan, 20, np.nan, 99]; M[0, :3, 1] = [5, np.nan, 7]
    dev, used = C.deviations(M, np.array([5]), np.array([False, False]))
    assert dev[0, 0] == 20 - 11 and used[0, 0] == 2                     # month 6 (value 99) is after T = 5 and is not read
    assert np.isnan(dev[0, 1]) and used[0, 1] == 1                      # recent value in month 3, but only 1 earlier month -> undefined, not 0


# ---- missing history
def test_missing_history_stays_missing_until_scaling(D):
    M = np.full((2, C.MONTHS, 1), np.nan); M[0, :3, 0] = [np.nan, 4, 6]; M[1, :3, 0] = [0, 0, 300]
    dev, used = C.deviations(M, np.array([3, 3]), np.array([False]))
    assert np.isnan(dev[0, 0]) and used[0, 0] == 1                      # one earlier month only: undefined
    assert dev[1, 0] == 300
    dz, _ = C.deviations(M, np.array([3, 3]), np.array([True])); assert np.isnan(dz[1, 0])   # zeros count as missing for sleep minutes
    Z = F.scaled(D, "W+H"); assert np.isfinite(Z).all()
    nan = np.isnan(C.matrix(D, "W+H")); assert nan.any() and (Z[nan] == 0).all()
    h = D["X_H"]; assert ((~np.isnan(h[:, :-2])).any(1) >= (h[:, -2:].max(1) > 0)).all() and set(np.unique(h[:, -2:])) <= {0.0, 1.0}


def test_scaling_uses_reference_participants_only(D):
    mu, sd = F.scaler(D, "W+H"); E = dict(D); E["X_W"] = D["X_W"].copy(); E["X_H"] = D["X_H"].copy(); other = D["part"] != C.REF
    E["X_W"][other] += 1000; E["X_H"][other] -= 1000; mu2, sd2 = F.scaler(E, "W+H")
    assert np.array_equal(mu, mu2) and np.array_equal(sd, sd2)
    E["y"] = 1 - D["y"]; assert np.array_equal(F.scaler(E, "W+H")[0], mu)        # labels are not read


# ---- participant separation and client mapping
def test_one_partition_per_participant(D):
    for p in np.unique(D["pidx"]): assert len(set(D["part"][D["pidx"] == p])) == 1


def test_each_client_is_exactly_one_fitting_participant(D):
    g = F.clients_of(D); el = C.eligible(D); rows = np.concatenate(g)
    assert len(rows) == len(set(rows)) and set(rows) == set(np.flatnonzero(el & (D["part"] == C.FIT)))
    owners = [set(D["pidx"][x]) for x in g]; assert all(len(o) == 1 for o in owners) and len(set.union(*owners)) == len(g)
    assert all(D["X_Q"][x, 0].max() < C.CUTOFF for x in g)
    X, Y, M = F.stack(F.scaled(D, "W"), D["y"], g)
    for i, x in enumerate(g): assert int(M[i].sum()) == len(x) and np.array_equal(Y[i, :len(x)].numpy(), D["y"][x]) and float(X[i, len(x):].abs().sum()) == 0


def test_support_is_earlier_same_person_and_already_observed(D):
    el = C.eligible(D); sup = C.supports(D["pidx"], D["T"], el)
    for i, s in enumerate(sup):
        assert i not in s and all(D["pidx"][j] == D["pidx"][i] and D["T"][j] + C.HORIZON <= D["T"][i] and el[j] for j in s)
    assert all(len(sup[i]) == 0 for i in np.flatnonzero(D["T"] == 3))
    # the outcome of the latest support visit is the score at T of the evaluation visit, which is below 10 by eligibility
    for i in np.flatnonzero(el):
        last = [j for j in sup[i] if D["T"][j] + C.HORIZON == D["T"][i]]
        assert all(D["y"][j] == 0 for j in last)


def test_evaluation_rows_are_holdout_and_validation_only(D):
    r = F.run(D, "W", 0.1, 1, rounds=2); assert set(D["part"][r["rows"]]) <= {C.INNER, C.VAL} and C.eligible(D)[r["rows"]].all()
    sup = C.supports(D["pidx"], D["T"], C.eligible(D)); assert np.array_equal(r["has_support"], np.array([len(sup[i]) > 0 for i in r["rows"]]))
    assert np.isnan(r["pred_personalized"][:, :, ~r["has_support"]]).all() and np.isnan(r["pred_local"][:, ~r["has_support"]]).all()
    assert np.isfinite(r["pred_local"][:, r["has_support"]]).all()


# ---- training code
def test_stacked_training_equals_plain_single_client_code():
    g = torch.Generator().manual_seed(0); P0 = F.init(7, 1); sizes = (3, 1, 2); X = torch.zeros(3, 3, 7, dtype=torch.float64); Y = torch.zeros(3, 3, dtype=torch.long); M = torch.zeros(3, 3, dtype=torch.float64)
    for i, m in enumerate(sizes): X[i, :m] = torch.randn(m, 7, generator=g, dtype=torch.float64); Y[i, :m] = torch.randint(0, 2, (m,), generator=g); M[i, :m] = 1
    Pk = F.local_train(P0, X, Y, M, 0.1, 3, None)
    for i, m in enumerate(sizes):
        ref = F.reference_client(P0, X[i, :m], Y[i, :m], 0.1, 3)
        for a, b in zip(Pk, ref): assert torch.allclose(a[i], b if b.dim() == 2 and a[i].shape == b.shape else b.reshape(a[i].shape), atol=1e-12)


def test_aggregation_by_hand():
    P = [torch.tensor([[[1.0]], [[3.0]], [[7.0]]], dtype=torch.float64)]; out = F.aggregate(P, [1, 1, 2])
    assert out[0].shape == (1, 1, 1) and abs(float(out[0]) - (1 + 3 + 14) / 4) < 1e-12


def test_single_client_fedavg_is_local_training():
    P0 = F.init(5, 2); g = torch.Generator().manual_seed(1); X = torch.randn(1, 2, 5, generator=g, dtype=torch.float64); Y = torch.tensor([[0, 1]]); M = torch.ones(1, 2, dtype=torch.float64)
    Pk = F.local_train(P0, X, Y, M, 0.05, 2, None); A = F.aggregate(Pk, [2])
    for a, b in zip(A, Pk): assert torch.equal(a, b)


def test_single_class_clients_train_without_failure(D):
    g = F.clients_of(D); single = [x for x in g if len(set(D["y"][x])) == 1]; assert len(single) > 0
    X, Y, M = F.stack(F.scaled(D, "W"), D["y"], single[:20]); P = F.local_train(F.init(X.shape[2], 1), X, Y, M, 0.1, 2, torch.Generator().manual_seed(0))
    assert all(torch.isfinite(p).all() for p in P)
    r = F.run(D, "W", 0.1, 1, rounds=2); assert r["log"]["single_class_clients"] == sum(len(set(D["y"][x])) == 1 for x in g) and r["log"]["clients"] == len(g)


def test_same_seed_same_result_and_sampling(D):
    a = F.run(D, "W", 0.1, 1, rounds=3, fraction=0.2); b = F.run(D, "W", 0.1, 1, rounds=3, fraction=0.2)
    assert np.array_equal(a["pred_fedavg"], b["pred_fedavg"]) and a["log"]["sampled_per_round"] == [max(1, round(0.2 * a["log"]["clients"]))] * 3


def test_modeled_bytes_by_hand():
    b = F.modeled_bytes(10, 4, [4, 2, 2], 3)
    assert b["total_upload"] == 8 * 44 and b["total_download"] == 8 * 40 + 4 * 40 and b["mean_upload_per_client"] == 88.0 and b["mean_download_per_client"] == 120.0
    d = 111; assert F.n_params(F.init(d, 1)) == d * 128 + 128 + 3 * (128 * 128 + 128) + 128 * 2 + 2 == 64130


# ---- evaluation
def test_flag_rule_is_blind_to_the_outcome():
    s = np.array([3.0, 2.0, 2.0, 2.0, 1.0]); y = np.array([1, 1, 0, 0, 1])
    assert abs(V.found(s, y, 2) - (1 + 1 / 3)) < 1e-12
    for perm in ([1, 2, 3], [3, 1, 2], [2, 3, 1]):                      # any order of the tied rows gives the same number
        idx = np.array([0] + perm + [4]); assert abs(V.found(s[idx], y[idx], 2) - (1 + 1 / 3)) < 1e-12
    assert V.found(np.zeros(5), y, 2) == 2 * y.mean()                   # a constant score equals random selection


def test_auroc_matches_scikit_learn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0); y = rng.integers(0, 2, 200); p = np.round(rng.random(200), 1)
    assert abs(V.auroc(y, p) - roc_auc_score(y, p)) < 1e-12 and np.isnan(V.auroc(np.zeros(5, int), np.arange(5.0)))


def test_real_runs_are_blocked_without_approval():
    if C.APPROVAL.exists(): pytest.skip("an approval file exists")
    with pytest.raises(AssertionError): C.approved("benchmark")
    with pytest.raises(AssertionError): C.approved("full")


def test_real_data_file_has_no_test_participants():
    f = C.OUT / "data_audit.json"
    if not f.exists(): pytest.skip("real data file not written")
    a = json.loads(f.read_text()); assert a["test_participants_in_data_file"] == 0 and a["counts"]["fitting"]["participants"] == 1243 and a["counts"]["fitting"]["visits"] == 2506


# ================================================================ added 2026-12-15 (revision 3): personalization, label timing, matched visits, accuracy
def _supports_batch(D, n=12):
    el = C.eligible(D); sup = C.supports(D["pidx"], D["T"], el); ev = [i for i in np.flatnonzero(el & np.isin(D["part"], (C.INNER, C.VAL))) if len(sup[i])][:n]
    Z = F.scaled(D, "W"); return ev, sup, F.stack(Z, D["y"], [sup[i] for i in ev])


# ---- participant isolation
def test_personal_copies_are_isolated_from_each_other_and_from_the_shared_model(D):
    ev, sup, (X, Y, M) = _supports_batch(D); shared = F.init(X.shape[2], 1); before = [p.clone() for p in shared]
    A = F.local_train(shared, X, Y, M, 0.1, 5, None)
    assert all(torch.equal(a, b) for a, b in zip(shared, before))                       # fine-tuning never writes to the shared model
    X2, Y2 = X.clone(), Y.clone(); X2[0] += 3.0; Y2[0] = 1 - Y2[0]                       # change only person 0's earlier records
    B = F.local_train(shared, X2, Y2, M, 0.1, 5, None)
    assert all(torch.equal(a[1:], b[1:]) for a, b in zip(A, B))                         # nobody else's copy moves
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(A, B))                       # person 0's copy does
    assert all(torch.equal(a, b) for a, b in zip(shared, before))


def test_fine_tuning_updates_the_whole_network_not_only_the_output_bias(D):
    ev, sup, (X, Y, M) = _supports_batch(D); shared = F.init(X.shape[2], 1); A = F.local_train(shared, X, Y, M, 0.1, 2, None)
    for layer in (0, 2, 4, 6, 8): assert not torch.equal(A[layer][0], shared[layer][0])  # weight matrices of every layer move


def test_each_copy_equals_training_that_person_alone(D):
    ev, sup, (X, Y, M) = _supports_batch(D, 5); shared = F.init(X.shape[2], 2); A = F.local_train(shared, X, Y, M, 0.05, 3, None)
    for i in range(len(ev)):
        m = int(M[i].sum()); alone = F.reference_client(shared, X[i, :m], Y[i, :m], 0.05, 3)
        for a, b in zip(A, alone): assert torch.allclose(a[i], b.reshape(a[i].shape), atol=1e-12)


def test_local_only_uses_no_shared_learned_weights(D):
    a = F.run(D, "W", 0.1, 1, rounds=5); E = dict(D); E["y"] = D["y"].copy(); fit = D["part"] == C.FIT; E["y"][fit] = 1 - E["y"][fit]
    b = F.run(E, "W", 0.1, 1, rounds=5)                                                  # other people's labels changed
    assert np.array_equal(a["pred_local"], b["pred_local"], equal_nan=True)              # local only: unchanged
    assert not np.array_equal(a["pred_fedavg"][5], b["pred_fedavg"][5])                  # shared model: changed
    assert not np.array_equal(a["pred_personalized"], b["pred_personalized"], equal_nan=True)   # personalized starts from the shared model


# ---- chronological label availability
def test_labels_not_yet_known_cannot_change_a_prediction(D):
    el = C.eligible(D); sup = C.supports(D["pidx"], D["T"], el); a = F.run(D, "W", 0.1, 1, rounds=5); ev = a["rows"]
    known = set(int(j) for i in ev for j in sup[i]); E = dict(D); E["y"] = D["y"].copy()
    later = np.array([i for i in np.flatnonzero(np.isin(D["part"], (C.INNER, C.VAL))) if i not in known])      # includes every evaluated visit's own outcome
    assert len(later) > 0 and all(int(i) not in sup[i] for i in ev)                      # a visit's own outcome is never among its earlier labels
    last = [int(i) for i in ev if not any(int(i) in sup[j] for j in ev)]; assert set(last) <= set(later)        # outcomes that no later prediction may use
    E["y"][later] = 1 - E["y"][later]; b = F.run(E, "W", 0.1, 1, rounds=5)
    for k in ("pred_fedavg", "pred_personalized", "pred_local"): assert np.array_equal(a[k], b[k], equal_nan=True)
    for i in ev:                                                                         # a support label is known by the prediction date
        assert all(D["T"][j] + C.HORIZON <= D["T"][i] for j in sup[i])


def test_a_known_earlier_label_changes_only_that_person(D):
    el = C.eligible(D); sup = C.supports(D["pidx"], D["T"], el); a = F.run(D, "W", 0.1, 1, rounds=5); ev = a["rows"]; i0 = ev[a["has_support"]][0]
    E = dict(D); E["y"] = D["y"].copy(); E["y"][sup[i0]] = 1 - E["y"][sup[i0]]; b = F.run(E, "W", 0.1, 1, rounds=5)
    same = D["pidx"][ev] == D["pidx"][i0]; ch = ~np.isclose(a["pred_personalized"][-1, -1], b["pred_personalized"][-1, -1], equal_nan=True)
    assert ch.any() and not ch[~same].any() and np.array_equal(a["pred_fedavg"], b["pred_fedavg"])


# ---- matched evaluation visits
@pytest.fixture(scope="module")
def R_and_runs(D):
    runs = {("W", lr, s): F.run(D, "W", lr, s, rounds=10) for lr in (0.1, 0.3) for s in (1, 2)}
    return V.evaluate(D, runs, None, n_boot=20), runs


def test_main_comparison_scores_all_regimes_on_the_same_visits(D, R_and_runs):
    R, runs = R_and_runs; z = runs["W", 0.1, 1]; val = D["part"][z["rows"]] == C.VAL; m = val & z["has_support"]; S = R["sets"]["matched"]
    assert S["visits"] == int(m.sum()) and S["participants"] == len(set(D["pidx"][z["rows"]][m])) and S["positive"] == int(D["y"][z["rows"]][m].sum())
    for k in ("fedavg | W", "personalized | W", "local | W", V.PHQ):
        v = S["models"][k]; assert abs(v["tp"] + v["fp"] + v["tn"] + v["fn"] - S["visits"]) < 1e-9 and abs(v["tp"] + v["fn"] - S["positive"]) < 1e-9
    assert "personalized | W minus fedavg | W" in S["paired_differences"] and "local | W minus fedavg | W" in S["paired_differences"]
    assert R["primary"]["coverage"] == {"visits": S["visits"], "of_all_eligible_evaluation_visits": int(val.sum()), "participants": S["participants"]}


def test_no_local_only_score_where_no_local_model_exists_and_fallback_is_labelled(D, R_and_runs):
    R, runs = R_and_runs
    for name in ("all", "cold", "history"): assert not any(k.startswith("local") for k in R["sets"][name]["models"])
    assert f"{V.FALLBACK} | W" in R["sets"]["all"]["models"] and "personalized | W" not in R["sets"]["all"]["models"]
    sel = V.select(runs, D)["W"]; has = sel["has_support"]; lr = sel["personalized"]["lr"]
    for s, (p, r) in enumerate(zip(sel["personalized"]["pred"], sel["personalized"]["round_by_seed"]), start=1):
        assert np.array_equal(p[~has], runs["W", lr, s]["pred_fedavg"][r][~has])          # no earlier label -> exactly the shared model
    assert np.isnan(sel["local"]["pred"][0][~has]).all()


def test_cuts_and_settings_do_not_depend_on_evaluation_outcomes(D, R_and_runs):
    R, runs = R_and_runs; E = dict(D); E["y"] = D["y"].copy(); v = D["part"] == C.VAL; E["y"][v] = 1 - E["y"][v]; R2 = V.evaluate(E, runs, None, n_boot=5)
    assert json.dumps(R["selection"], default=str) == json.dumps(R2["selection"], default=str)
    for name in R["sets"]:
        for k, m in R["sets"][name]["models"].items(): assert m["threshold_by_seed"] == R2["sets"][name]["models"][k]["threshold_by_seed"]


# ---- accuracy calculations
def test_confusion_counts_and_rates_by_hand():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0]); p = np.array([.9, .6, .2, .7, .5, .4, .3, .2, .1, .1]); c = V.confusion(y, p, 0.5)
    assert (c["tp"], c["fp"], c["tn"], c["fn"]) == (2, 2, 5, 1)
    assert c["accuracy"] == 7 / 10 and abs(c["sensitivity"] - 2 / 3) < 1e-12 and abs(c["specificity"] - 5 / 7) < 1e-12 and c["precision"] == 0.5
    assert abs(c["balanced_accuracy"] - (2 / 3 + 5 / 7) / 2) < 1e-12


def test_always_negative_is_recomputed_for_each_cohort():
    a = V.always_negative(np.array([1] + [0] * 9)); b = V.always_negative(np.array([1, 1, 1] + [0] * 7))
    assert a["accuracy"] == 0.9 and b["accuracy"] == 0.7 and a["sensitivity"] == 0 and a["specificity"] == 1 and a["balanced_accuracy"] == 0.5 and a["precision"] is None
    assert (b["tp"], b["fp"], b["tn"], b["fn"]) == (0, 0, 7, 3)


def test_threshold_rule_by_hand():
    y = np.array([0, 0, 0, 0, 1, 0, 1, 1]); p = np.array([.1, .2, .3, .4, .5, .6, .7, .8])
    assert V.threshold(y, p) == 0.5                                                      # sensitivity 1, specificity 0.8: the largest sum
    assert V.threshold(y, np.full(8, 0.3)) == float("inf")                               # no information -> nobody is called positive
    assert V.threshold(np.zeros(8, int), p) == float("inf")
    assert V.threshold(np.array([0, 1, 0, 1]), np.array([.2, .4, .2, .4])) == 0.4
    hi = V.threshold(np.array([0] * 95 + [1] * 5), np.r_[np.linspace(0, .5, 95), np.linspace(.3, .9, 5)])
    assert np.isfinite(hi)                                                               # with 5% positives the rule does not fall back to "all negative", as raw accuracy would


def test_quota_is_a_number_of_slots_not_a_probability_cut():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1]); p = np.array([.04, .03, .02, .02, .01, .01, .01, .01, .01, .001]); q = V.quota(p, y, 2)
    assert q == {"slots": 2, "cases_found": 1.0, "cases_missed": 2.0, "false_flags": 1.0}                       # every score is below 0.10, 2 visits are flagged all the same
    q3 = V.quota(p, y, 3); assert abs(q3["cases_found"] - 1.5) < 1e-12 and abs(q3["false_flags"] - 1.5) < 1e-12 and abs(q3["cases_found"] + q3["cases_missed"] - 3) < 1e-12


def test_seeds_are_averaged_and_never_counted_as_more_people():
    rng = np.random.default_rng(0); n = 120; pid = np.repeat(np.arange(60), 2); y = (rng.random(n) < 0.3).astype(int); p1 = y * 0.3 + rng.random(n); p2 = y * 0.3 + rng.random(n)
    m = V.metrics(y, [p1, p2], y, [p1, p2]); c1 = V.confusion(y, p1, V.threshold(y, p1)); c2 = V.confusion(y, p2, V.threshold(y, p2))
    assert m["seeds"] == 2 and abs(m["accuracy"] - (c1["accuracy"] + c2["accuracy"]) / 2) < 1e-12 and abs(m["tp"] + m["fp"] + m["tn"] + m["fn"] - n) < 1e-9
    one, _ = V.boot(y, pid, {"a": [p1]}, {"a": [0.5]}, [], 200); five, _ = V.boot(y, pid, {"a": [p1] * 5}, {"a": [0.5] * 5}, [], 200)
    assert np.allclose(one["a"]["auroc"], five["a"]["auroc"]) and np.allclose(one["a"]["accuracy"], five["a"]["accuracy"])      # 5 copies of a prediction do not narrow the interval
    _, d = V.boot(y, pid, {"a": [p1], "b": [p1]}, {"a": [0.5], "b": [0.5]}, [("a", "b")], 50)
    assert d["a minus b"]["auroc"] == {"estimate": 0.0, "ci95": [0.0, 0.0]}             # same draws on both sides


def test_blank_layout_has_no_metric_values():
    t = V.tables(None, {"matched": (368, 243), "all": (729, 361), "cold": (361, ""), "history": (597, "")})
    for line in t.splitlines():
        if line.startswith("| ") and not line.startswith("| Method") and not line.startswith("| Comparison"):
            cells = [c.strip() for c in line.strip("|").split("|")]; assert all(c == "" for c in cells[4:] if len(cells) > 6) or len(cells) <= 6
            if len(cells) <= 6: assert all(c == "" for c in cells[2:])
