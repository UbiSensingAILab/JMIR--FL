"""Post hoc analyses added after the locked evaluation (22 December 2026), at the request of an internal review of the
manuscript. Nothing here is part of the locked plan, and every result keeps the label "post hoc".

Models are trained and scored on the DEVELOPMENT data only (fitting clients, internal holdout for selection, validation
participants for evaluation). The development data file holds no test participant (asserted by ppn_common.load), and
no prediction of the final internal evaluation is read. `--counts` alone also reads the participants of the previously
evaluated partition, to count assessments, labels and missing inputs: descriptive tabulation, no model output.

  python ppn_review.py --counts          label structure of the clients and missing inputs, all partitions (no model)
  python ppn_review.py --train ARM       ARM = L | LH | M (shared FedAvg, reduced or extended inputs) or CEN (pooled
                                         training of the same network, 4 input sets); predictions only, nothing scored
  python ppn_review.py --evaluate        selection in the internal holdout, then validation metrics (written once)

Input arms (shared FedAvg; same clients, network, rounds, learning rates, seeds and selection rule as ppn_fl.py):
  W111  the 111 wearable inputs of the reported analysis (saved runs, not retrained)
  A     the 27 aggregate statistics, mean of study months T-2 .. T (saved runs of ppn_fewfeat.py, not retrained)
  L     the 27 aggregate statistics, mean of study months T-2 .. T-1: the prediction month T is left out
  LH    L plus personal-history features that also leave out month T: most recent month in T-2 .. T-1 minus the mean
        of the participant's strictly earlier months (at least 2), with 2 indicators of availability
  M     W111 plus 3 missingness indicators (see `indicators`)
  CEN   the same network trained on the pooled assessments of the fitting participants: same inputs, scaling, initial
        weights per seed, loss, dropout rate, learning-rate grid and selection rule; 200 full-batch steps with a
        checkpoint every 2 steps (100 checkpoints, as many as FedAvg has rounds)
Research data (PSYCHE-D; REB25-1587_MOD1 handling): participant-level files stay under research_datasets/.
Usage: from scripts/psyche_fl, with the environment that has torch, pyarrow and lightgbm.
"""
from __future__ import annotations
import json, sys, time, warnings
import numpy as np, torch
import ppn_common as C, ppn_fl as F

OUT = C.ROOT / "results" / "psyche_fl" / "per_person_review"; PRIV = C.ROOT / "research_datasets" / "psyche_fl" / "per_person_review"
LAG = 1                                                       # months left out before T in the lagged arms
warnings.filterwarnings("ignore")


# ------------------------------------------------------------------------------------------------ monthly values
def monthly(D, with_test=False):
    """Monthly values of the 27 aggregate statistics for every row of the development file [rows, 9, 27]; checked
    against the stored window mean. With `with_test`, also the rows of the previously evaluated partition."""
    import ppn_final as PF
    d, coh, split, names, stat, st = PF.source(); assert names == list(D["w_names"]) and len(stat) == 27
    pid = PF.old_pids(coh, split, D); mm = st.Store().wide(properties=stat, month_ge=1, month_le=C.MONTHS)
    u = np.unique(pid); ix = {p: i for i, p in enumerate(u)}; m0 = mm[mm.pid.isin(set(u))]
    M = np.full((len(u), C.MONTHS, len(stat)), np.nan); M[m0.pid.map(ix).to_numpy(), m0.month.to_numpy(int) - 1] = m0[stat].to_numpy(float); Mrow = M[D["pidx"]]
    col = [names.index(n) for n in stat]; assert np.isclose(C._wmean(Mrow, D["T"]), D["X_W"][:, col], rtol=1e-9, atol=1e-9, equal_nan=True).mean() > 0.999
    if not with_test: return Mrow, stat, None
    tp = set(split["test"]); assert not tp & set(pid); new, Mt = PF.rows_and_months(tp, d, coh, names, stat, st)
    return Mrow, stat, (new, Mt)


def lagged(Mrow, T, stat):
    """L block and LH block: as W and H for the 27 aggregate statistics, with month T left out."""
    n, _, k = Mrow.shape; L = np.full((n, k), np.nan); dev = np.full((n, k), np.nan); zm = np.array([s in C.ZERO_IS_MISSING for s in stat])
    for i in range(n):
        t = int(T[i]) - LAG; win = Mrow[i, t - (C.WINDOW - LAG):t]                    # months T-2 .. T-1
        if np.isfinite(win).any(): L[i] = np.nanmean(win, 0)
        v = Mrow[i, :t].astype(float).copy(); v[:, zm] = np.where(v[:, zm] <= 0, np.nan, v[:, zm]); lo = t - (C.WINDOW - LAG)
        for j in range(k):
            w = np.flatnonzero(~np.isnan(v[lo:, j]))
            if not len(w): continue
            r = lo + w[-1]; base = v[:r, j]; base = base[~np.isnan(base)]
            if len(base) >= C.MIN_EARLIER: dev[i, j] = v[r, j] - base.mean()
    steps = np.array([s.startswith("steps") for s in stat]); ok = ~np.isnan(dev)
    return L, np.c_[dev, ok[:, steps].any(1), ok[:, ~steps].any(1)].astype(float)


def month_counts(Mrow, T, stat):
    """Number of study months in T-2 .. T with a step record and with a sleep record (any aggregate statistic present)."""
    steps = np.array([s.startswith("steps") for s in stat]); out = np.zeros((len(T), 2), int)
    for i in range(len(T)):
        w = Mrow[i, int(T[i]) - C.WINDOW:int(T[i])]; out[i] = [np.isfinite(w[:, steps]).any(1).sum(), np.isfinite(w[:, ~steps]).any(1).sum()]
    return out


def indicators(D, Mrow, stat):
    """M block, fixed before any training: number of study months in the window with a wearable record (1 to 3; a
    month has either both a step and a sleep record or neither, so one count is enough), and whether any step input
    and any sleep input of the 111 is missing."""
    mc = month_counts(Mrow, D["T"], stat); assert (mc[:, 0] == mc[:, 1]).all(); w = D["w_names"]; st = np.array([n.startswith("steps") for n in w]); miss = np.isnan(D["X_W"])
    return np.c_[mc[:, 0], miss[:, st].any(1), miss[:, ~st].any(1)].astype(float)


# ------------------------------------------------------------------------------------------------ counts (no model)
def describe(y, T, pidx, XW, XH, XQ, hist, Mrow, w_names, stat, labels=True):
    """Counts for the eligible assessments of one partition. `labels=False` leaves every outcome unread."""
    el = XQ[:, 0] < C.CUTOFF; y, T, pidx, XW, XH, XQ, hist, Mrow = (a[el] for a in (y, T, pidx, XW, XH, XQ, hist, Mrow)); n = len(T)
    agg = np.array([C.is_stat(x) for x in w_names]); mc = month_counts(Mrow, T, stat); dev = XH[:, :-2]
    pct = lambda a: float(np.mean(a)) if len(a) else None
    out = {"participants": int(len(np.unique(pidx))), "assessments": int(n), "assessments_by_T": {int(t): int((T == t).sum()) for t in (3, 6, 9)},
           "missing": {"aggregate_27_cells_missing": pct(np.isnan(XW[:, agg])), "regression_84_cells_missing": pct(np.isnan(XW[:, ~agg])), "assessments_with_any_missing_wearable_input": int(np.isnan(XW).any(1).sum()),
                       "assessments_with_all_wearable_inputs_missing": int(np.isnan(XW).all(1).sum()), "assessments_with_all_27_aggregates_present": int((~np.isnan(XW[:, agg])).all(1).sum()),
                       "assessments_with_all_84_regression_inputs_missing": int(np.isnan(XW[:, ~agg]).all(1).sum()),
                       "history_27_cells_missing": pct(np.isnan(dev)), "assessments_without_any_history_feature": int(np.isnan(dev).all(1).sum()), "assessments_with_all_history_features": int((~np.isnan(dev)).all(1).sum()),
                       "history_cells_missing_by_T": {int(t): pct(np.isnan(dev[T == t])) for t in (3, 6, 9)},
                       "earlier_phq9_score_missing": int(np.isnan(XQ[:, 2]).sum()), "phq9_at_T_missing": int(np.isnan(XQ[:, 0]).sum()),
                       "months_with_a_step_record": {int(k): int((mc[:, 0] == k).sum()) for k in range(4)}, "months_with_a_sleep_record": {int(k): int((mc[:, 1] == k).sum()) for k in range(4)},
                       "months_with_any_wearable_record": {int(k): int((np.maximum(mc[:, 0], mc[:, 1]) == k).sum()) for k in range(4)}}}
    per = {}
    for i, p in enumerate(pidx): per.setdefault(int(p), []).append(i)
    out["participants_by_number_of_assessments"] = {int(k): int(sum(len(v) == k for v in per.values())) for k in (1, 2, 3)}
    if not labels: return out
    sup = C.supports(pidx, T, np.ones(n, bool)); ns = np.array([len(s) for s in sup]); npos = np.array([int(y[s].sum()) for s in sup]); has = ns > 0
    cls = [set(y[v].tolist()) for v in per.values()]
    out.update({"events": int(y.sum()), "events_by_T": {int(t): int(y[T == t].sum()) for t in (3, 6, 9)},
                "participants_all_negative": int(sum(c == {0} for c in cls)), "participants_all_positive": int(sum(c == {1} for c in cls)), "participants_both_classes": int(sum(len(c) == 2 for c in cls)),
                "participants_single_class": int(sum(len(c) == 1 for c in cls)),
                "with_earlier_labels": {"assessments": int(has.sum()), "participants": int(len(np.unique(pidx[has]))), "events": int(y[has].sum()),
                                        "by_T": {int(t): int((has & (T == t)).sum()) for t in (3, 6, 9)}, "events_by_T": {int(t): int(y[has & (T == t)].sum()) for t in (3, 6, 9)},
                                        "one_earlier_label": int((ns == 1).sum()), "two_earlier_labels": int((ns == 2).sum()),
                                        "history_all_negative_one_label": int(((ns == 1) & (npos == 0)).sum()), "history_all_negative_two_labels": int(((ns == 2) & (npos == 0)).sum()),
                                        "history_one_positive_one_label": int(((ns == 1) & (npos == 1)).sum()), "history_mixed_two_labels": int(((ns == 2) & (npos == 1)).sum()), "history_two_positive": int((npos == 2).sum()),
                                        "histories_of_a_single_class": int(sum(len(set(y[s].tolist())) == 1 for s in sup if len(s))),
                                        "events_after_all_negative_history": int(y[has & (npos == 0)].sum()), "events_after_a_positive_history": int(y[has & (npos > 0)].sum()),
                                        "assessments_after_a_positive_history_by_T": {int(t): int((has & (npos > 0) & (T == t)).sum()) for t in (3, 6, 9)}}})
    return out


def counts():
    D = C.load(); Mrow, stat, (new, Mt) = monthly(D, with_test=True); names = {C.FIT: "fitting", C.INNER: "internal_holdout", C.REF: "reference", C.VAL: "validation"}; R = {}
    for code, name in names.items():
        m = D["part"] == code; R[name] = describe(D["y"][m], D["T"][m], D["pidx"][m], D["X_W"][m], D["X_H"][m], D["X_Q"][m], D["history"][m], Mrow[m], D["w_names"], stat, labels=code != C.REF)
    pt = np.unique(new["pid"], return_inverse=True)[1]
    R["test_previously_evaluated"] = describe(new["y"], new["T"], pt, new["X_W"], new["X_H"], new["X_Q"], new["history"], Mt, D["w_names"], stat)
    ref = C.eligible(D) & (D["part"] == C.REF); R["scaling_in_reference_participants"] = {}
    for inp in C.INPUTS:
        X = C.matrix(D, inp)[ref]; sd = np.nanstd(X, 0); allmiss = np.isnan(X).all(0)
        R["scaling_in_reference_participants"][inp] = {"inputs": int(X.shape[1]), "inputs_entirely_missing": int(allmiss.sum()), "inputs_with_zero_variance": int((~allmiss & (sd < 1e-12)).sum()),
                                                       "rule_in_code": "an input that is entirely missing gets mean 0, and an input with zero variance gets SD 1 (ppn_fl.scaler)"}
    L, LH = lagged(Mrow, D["T"], stat); el = C.eligible(D)
    R["lagged_arms"] = {"L_cells_missing_among_eligible": float(np.isnan(L[el]).mean()), "eligible_assessments_without_any_L_input": int(np.isnan(L[el]).all(1).sum()),
                        "LH_cells_defined_by_T": {int(t): float((~np.isnan(LH[el & (D["T"] == t)][:, :-2])).mean()) for t in (3, 6, 9)}}
    R["note"] = "descriptive counts; no model output read. The outcomes of the reference participants were not read."
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "counts.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))


# ------------------------------------------------------------------------------------------------ training
def arm_inputs(D, arm):
    if arm == "M": Mrow, stat, _ = monthly(D); return np.c_[D["X_W"], indicators(D, Mrow, stat)]
    Mrow, stat, _ = monthly(D); L, LH = lagged(Mrow, D["T"], stat); return L if arm == "L" else np.c_[L, LH]


def central(D, Z, lr, seed):
    """Pooled training of the same network: one full-batch SGD step uses every fitting assessment. 2 steps per
    checkpoint and 100 checkpoints, so the number of candidate models equals that of FedAvg."""
    y = D["y"]; el = C.eligible(D); fit = np.flatnonzero(el & (D["part"] == C.FIT)); X, Y, M = F.stack(Z, y, [fit])
    ev = np.flatnonzero(el & np.isin(D["part"], (C.INNER, C.VAL))); Zev = Z[ev]; P = F.init(Z.shape[1], seed); drop = torch.Generator().manual_seed(10_000 + seed)
    pred = np.full((F.ROUNDS + 1, len(ev)), np.nan); pred[0] = F.predict(P, Zev)
    for r in range(1, F.ROUNDS + 1):
        P = F.local_train(P, X, Y, M, lr, F.LOCAL_STEPS, drop); pred[r] = F.predict(P, Zev)
        if not np.isfinite(pred[r]).all(): pred[r:] = np.nan; break
    return ev, pred, len(fit), F.n_params(P)


def train(arm):
    import ppn_fewfeat as FF
    D = C.load(); PRIV.mkdir(parents=True, exist_ok=True)
    jobs = [(f"CEN_{i.replace('+', '')}", i) for i in C.INPUTS] if arm == "CEN" else [(arm, None)]
    for tag, inp in jobs:
        Z = F.scaled(D, inp) if inp else FF.scaled(D, arm_inputs(D, arm))
        for lr in F.LR_GRID:
            for s in C.SEEDS:
                f = PRIV / f"{tag}_lr{lr}_s{s}.npz"
                if f.exists(): continue
                t = time.time(); ev, pred, K, npar = (central if inp else FF.fedavg)(D, Z, lr, s)
                np.savez_compressed(f, rows=ev, pred=pred, units=K, weights=npar, n_inputs=Z.shape[1]); print(tag, lr, s, f"{time.time() - t:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ evaluation
def choose(get, m, y, auroc):
    """The shared-model rule of ppn_eval.select: per seed the earliest best round on the holdout assessments `m`,
    then the learning rate with the highest mean holdout AUROC."""
    a = lambda p: auroc(y[m], p[m]) if np.isfinite(p[m]).all() else -1.0
    best = {lr: [max(range(1, F.ROUNDS + 1), key=lambda r: (a(get(lr, s)[r]), -r)) for s in C.SEEDS] for lr in F.LR_GRID}
    score = {lr: float(np.mean([a(get(lr, s)[r]) for s, r in zip(C.SEEDS, best[lr])])) for lr in F.LR_GRID}; lr = max(F.LR_GRID, key=lambda v: score[v])
    return {"lr": lr, "round_by_seed": best[lr], "holdout_auroc": score[lr], "holdout_auroc_by_lr": score, "at_edge_of_grid": lr in (F.LR_GRID[0], F.LR_GRID[-1])}, [get(lr, s)[r] for s, r in zip(C.SEEDS, best[lr])]


def evaluate():
    import ppn_eval as E, ppn_fewfeat as FF
    assert not (OUT / "results.json").exists(), "results exist; this post hoc evaluation is written once"
    D = C.load(); y_all = D["y"]; runs = E.load_runs(C.PRIV / "runs", D); sel = E.select(runs, D); rows = sel["W"]["rows"]; has = sel["W"]["has_support"]
    y = y_all[rows]; pid = D["pidx"][rows]; hold = D["part"][rows] == C.INNER; val = D["part"][rows] == C.VAL; dev = json.loads((C.OUT / "results.json").read_text())
    def saved(folder, tag, key="pred"):
        z = {(lr, s): np.load(folder / f"{tag}_lr{lr}_s{s}.npz") for lr in F.LR_GRID for s in C.SEEDS}; assert all((v["rows"] == rows).all() for v in z.values()); return lambda lr, s: z[lr, s][key]
    def report(m, preds, pairs):
        yy = y[m]; return {"assessments": int(m.sum()), "participants": int(len(np.unique(pid[m]))), "events": int(yy.sum()), **FF.boot(yy, pid[m], {k: [p[m] for p in v] for k, v in preds.items()}, pairs),
                           "auroc_by_seed": {k: [E.auroc(yy, p[m]) for p in v] for k, v in preds.items()}}
    R = {"status": "post hoc analyses after the locked evaluation; development data only (validation participants, used before in this project); the previously evaluated partition was not scored"}
    # 1. timing sensitivity and missingness indicators: shared FedAvg, all eligible assessments
    get = {"W111": lambda lr, s: runs["W", lr, s]["pred_fedavg"], "A": saved(FF.PRIV, "A"), "L": saved(PRIV, "L"), "LH": saved(PRIV, "LH"), "M": saved(PRIV, "M")}
    S, P = {}, {}
    for k, g in get.items(): S[k], P[k] = choose(g, hold, y, E.auroc)
    assert S["W111"]["lr"] == sel["W"]["fedavg"]["lr"] and S["W111"]["round_by_seed"] == sel["W"]["fedavg"]["round_by_seed"]
    R["inputs_sensitivity"] = {"selection": S, "all_eligible_validation_assessments": report(val, P, [("A", "W111"), ("L", "W111"), ("L", "A"), ("LH", "L"), ("M", "W111")])}
    chk = R["inputs_sensitivity"]["all_eligible_validation_assessments"]["models"]["W111"]["auroc"]["estimate"]; assert abs(chk - dev["sets"]["all"]["models"]["fedavg | W"]["auroc"]) < 1e-12
    # 2. pooled training of the same network against shared FedAvg, same inputs
    R["centralized_network"] = {}
    for inp in C.INPUTS:
        g = saved(PRIV, f"CEN_{inp.replace('+', '')}"); out = {}
        for name, hm, em, key in (("all_eligible", hold, val, "fedavg"), ("with_earlier_labels", hold & has, val & has, "fedavg_matched")):
            s, p = choose(g, hm, y, E.auroc); out[name] = {"selection_centralized": s, "selection_fedavg": {k: sel[inp][key][k] for k in ("lr", "round_by_seed", "holdout_auroc")},
                                                         **report(em, {"fedavg": sel[inp][key]["pred"], "centralized": p}, [("fedavg", "centralized")])}
        R["centralized_network"][inp] = out
    R["centralized_network"]["budget"] = {"fedavg": "100 rounds x 2 full-batch steps per client; 4 learning rates x 5 seeds; 100 candidate checkpoints per run", "centralized": "200 full-batch steps on the pooled fitting assessments; 4 learning rates x 5 seeds; a checkpoint every 2 steps, 100 candidate checkpoints per run"}
    # 3. fine-tuning against the shared model of the checkpoint it started from
    R["matched_checkpoint"] = {}
    for inp in C.INPUTS:
        pz = sel[inp]["personalized"]; same = [runs[inp, pz["lr"], s]["pred_fedavg"][r] for s, r in zip(C.SEEDS, pz["round_by_seed"])]
        R["matched_checkpoint"][inp] = {"fine_tuning": {k: pz[k] for k in ("lr", "fine_tuning_steps", "round_by_seed")}, "shared_model_evaluated": {k: sel[inp]["fedavg_matched"][k] for k in ("lr", "round_by_seed")},
                                        **report(val & has, {"fine_tuned": pz["pred"], "shared_selected": sel[inp]["fedavg_matched"]["pred"], "shared_same_checkpoint": same},
                                                 [("fine_tuned", "shared_same_checkpoint"), ("fine_tuned", "shared_selected"), ("shared_same_checkpoint", "shared_selected")])}
    R["notes"] = {"bootstrap": f"{E.N_BOOT} resamples of whole participants, same draws on both sides", "values": "mean of 5 seeds", "equivalence": "no margin was set; an interval that includes zero does not establish equivalence"}
    (OUT / "results.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--counts" in a: counts()
    elif "--train" in a: train(a[a.index("--train") + 1])
    elif "--evaluate" in a: evaluate()
    else: print(__doc__)
