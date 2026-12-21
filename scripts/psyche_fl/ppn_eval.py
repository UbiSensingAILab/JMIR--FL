"""Selection, benchmarks and evaluation for the per-person study (protocol sections 5 to 7).

Selection uses the internal holdout only (never the evaluation visits):
  main comparison   shared FedAvg, personalized and local only are each chosen by the holdout AUROC of the holdout
                    visits that have earlier labels (same visits, same rule): learning rate, round and, where they
                    exist, fine-tuning or local steps; per seed the earliest best round >= 1
  feature contrast  shared FedAvg chosen by the holdout AUROC of all holdout visits
Evaluation visits (development evaluation: the validation participants of the earlier split, already used before):
  matched   visits with earlier labels        MAIN: personalized minus shared, identical inputs; local only on the same visits
  all       every eligible visit              shared model; personalized with the shared model where no earlier label exists (fallback, reported separately)
  cold      visits without earlier labels     shared model only
  history   visits with personal history      feature contrast repeated on the same visits
Benchmarks on the same visits: PHQ-9 score at T as a ranking (no training), pooled logistic regression, LightGBM.
Uncertainty: bootstrap of whole participants, the same draws on both sides of a comparison.

Usage (from scripts/psyche_fl):
  python ppn_eval.py --synthetic      made-up data written by `python ppn_fl.py --synthetic`
  python ppn_eval.py                  real data; needs APPROVAL.json with scope "full"
"""
from __future__ import annotations
import json, sys, warnings
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import ppn_common as C, ppn_fl as F

N_BOOT, BOOT_SEED, FLAG_SHARE = 2000, 20261215, 0.10
LR_C = (0.001, 0.01, 0.1, 1.0)                                  # logistic regression: inverse penalty
GBM = [{"n_estimators": n, "num_leaves": l} for n in (50, 200) for l in (4, 15)]
REGIMES = ("fedavg", "personalized", "local")
SELECTED = ("fedavg", "fedavg_matched", "personalized", "local")
FALLBACK = "personalized, shared model where no earlier label"
PHQ = "PHQ-9 score at T (no training)"
warnings.filterwarnings("ignore")


def auroc(y, p):
    y = np.asarray(y); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibration(y, p):
    """Intercept and slope of a logistic regression of the outcome on the logit of the prediction; Brier score."""
    p = np.clip(p, 1e-6, 1 - 1e-6); z = np.log(p / (1 - p))
    if len(set(y)) < 2 or np.ptp(z) < 1e-9: return {"intercept": None, "slope": None, "brier": float(np.mean((p - y) ** 2))}
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y)
    return {"intercept": float(m.intercept_[0]), "slope": float(m.coef_[0, 0]), "brier": float(np.mean((p - y) ** 2))}


def found(score, y, k):
    """Expected positives among k flags when the highest scores are flagged and tied scores share the remaining
    flags at random. The rule reads the scores only: it is blind to the outcome."""
    order = np.argsort(-score, kind="stable"); s = score[order]; yy = y[order]
    if k >= len(s): return float(yy.sum())
    cut = s[k - 1]; above = s > cut; tie = s == cut
    return float(yy[above].sum() + (k - above.sum()) * yy[tie].mean())


def threshold(yh, ph):
    """Threshold rule, fixed before evaluation and applied to internal-holdout visits only: the cut that maximizes
    sensitivity + specificity - 1 (a visit is called positive when its score is >= the cut). Ties go to the lowest
    cut. If no cut separates the classes better than chance (or the holdout visits hold one class), the cut is
    +infinity and every visit is called negative."""
    yh = np.asarray(yh); ph = np.asarray(ph, float); n1 = yh.sum(); n0 = len(yh) - n1
    if n1 == 0 or n0 == 0: return float("inf")
    best, cut = 0.0, float("inf")
    for t in np.unique(ph)[::-1]:                                   # from the highest score down; ">=" keeps the lowest of tied cuts
        pos = ph >= t; j = (pos & (yh == 1)).sum() / n1 - (pos & (yh == 0)).sum() / n0
        if j >= best and j > 0: best, cut = j, float(t)
    return cut


def confusion(y, p, t):
    """Counts and rates at cut t. Accuracy = (true positives + true negatives) / scored visits."""
    y = np.asarray(y); pos = np.asarray(p, float) >= t
    tp = int((pos & (y == 1)).sum()); fp = int((pos & (y == 0)).sum()); fn = int((~pos & (y == 1)).sum()); tn = int((~pos & (y == 0)).sum()); n = len(y)
    sens = tp / (tp + fn) if tp + fn else None; spec = tn / (tn + fp) if tn + fp else None
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": (tp + tn) / n if n else None, "sensitivity": sens, "specificity": spec,
            "balanced_accuracy": None if sens is None or spec is None else (sens + spec) / 2, "precision": tp / (tp + fp) if tp + fp else None}


def always_negative(y):
    """Calling every visit negative, computed on the cohort it is shown with (never copied from another cohort)."""
    return confusion(y, np.zeros(len(y)), float("inf"))


def quota(score, y, k):
    """Check-in quota: exactly k visits are flagged (the k highest scores; tied scores share the remaining places at
    random, without reading the outcome). k is a number of slots, not a probability cut."""
    f = found(score, y, k); return {"slots": int(k), "cases_found": f, "cases_missed": float(y.sum() - f), "false_flags": float(k - f)}


def _mean(dicts, key):
    v = [d[key] for d in dicts]; return None if any(x is None for x in v) else float(np.mean(v))


def metrics(y, preds, yh, preds_h):
    """preds / preds_h: one prediction vector per seed for the evaluation visits / for the holdout visits of the same
    cohort. Each seed is one trained model scored on the same visits: its cut comes from its own holdout scores, its
    counts and rates are computed on the evaluation visits, and the table shows the mean over the seeds (so counts
    need not be whole numbers). The seeds are never stacked as if they were more people."""
    k = max(1, int(round(FLAG_SHARE * len(y)))); cuts = [threshold(yh, ph) for ph in preds_h]; cf = [confusion(y, p, t) for p, t in zip(preds, cuts)]; cal = [calibration(y, p) for p in preds]
    qs = [quota(p, y, k) for p in preds]
    return {"seeds": len(preds), "threshold_by_seed": cuts, **{key: _mean(cf, key) for key in ("tp", "fp", "tn", "fn", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision")},
            "auroc": float(np.mean([auroc(y, p) for p in preds])), "auprc": float(np.mean([average_precision_score(y, p) for p in preds])) if y.sum() else None,
            "calibration_intercept": _mean(cal, "intercept"), "calibration_slope": _mean(cal, "slope"), "brier": _mean(cal, "brier"),
            "check_in": {"slots": k, **{key: float(np.mean([q_[key] for q_ in qs])) for key in ("cases_found", "cases_missed", "false_flags")}, "expected_found_at_random": float(k * y.mean())}}


BOOTED = ("auroc", "accuracy", "balanced_accuracy")


def boot(y, pid, models: dict, cuts: dict, pairs: list, n_boot):
    """Bootstrap of whole participants. In every draw each seed's metric is recomputed on the drawn visits with its
    fixed cut and the seeds are averaged; both sides of a comparison use the same draws."""
    rng = np.random.default_rng(BOOT_SEED); u, inv = np.unique(pid, return_inverse=True); rows = [np.flatnonzero(inv == i) for i in range(len(u))]
    def stat(yb, preds, cs, idx):
        cf = [confusion(yb, p[idx], t) for p, t in zip(preds, cs)]
        return [np.mean([auroc(yb, p[idx]) for p in preds]), np.mean([c["accuracy"] for c in cf]), np.mean([np.nan if c["balanced_accuracy"] is None else c["balanced_accuracy"] for c in cf])]
    full = np.arange(len(y)); point = {k: stat(y, v, cuts[k], full) for k, v in models.items()}; draws = {k: [] for k in models}
    for _ in range(n_boot):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(u), len(u))]); yb = y[idx]
        for k, preds in models.items(): draws[k].append(stat(yb, preds, cuts[k], idx))
    draws = {k: np.array(v) for k, v in draws.items()}; q = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
    ci = {k: {m: q(draws[k][:, j]) for j, m in enumerate(BOOTED)} for k in models}
    diff = {f"{a} minus {b}": {m: {"estimate": float(point[a][j] - point[b][j]), "ci95": q(draws[a][:, j] - draws[b][:, j])} for j, m in enumerate(BOOTED)} for a, b in pairs if a in models and b in models}
    return ci, diff


def load_runs(folder, D):
    runs = {}
    for f in sorted(folder.glob("*.npz")):
        z = dict(np.load(f)); inp = next(k for k in C.INPUTS if k.replace("+", "") == f.stem.split("_lr")[0]); lr = float(f.stem.split("_lr")[1].split("_s")[0]); seed = int(f.stem.split("_s")[1])
        runs[inp, lr, seed] = z
    return runs


def select(runs, D):
    """Choices made on the internal holdout only. Returns per inputs and regime the setting and the prediction of
    every seed for all evaluation rows of the file (holdout and validation), NaN where a regime has no model."""
    sel = {}
    for inp in sorted({k[0] for k in runs}):
        lrs = sorted({k[1] for k in runs if k[0] == inp}); seeds = sorted({k[2] for k in runs if k[0] == inp}); z0 = runs[inp, lrs[0], seeds[0]]
        rows = z0["rows"]; h = D["part"][rows] == C.INNER; y = D["y"][rows]; has = z0["has_support"]; ck = z0["checkpoint_rounds"]; out = {}
        a = lambda p, m: auroc(y[m], p[m]) if np.isfinite(p[m]).all() else -1.0
        # fedavg
        hs = h & has
        def shared(m, crit):
            best = {lr: [max(range(1, len(runs[inp, lr, s]["pred_fedavg"])), key=lambda r: (a(runs[inp, lr, s]["pred_fedavg"][r], m), -r)) for s in seeds] for lr in lrs}
            score = {lr: float(np.mean([a(runs[inp, lr, s]["pred_fedavg"][r], m) for s, r in zip(seeds, best[lr])])) for lr in lrs}; lr = max(lrs, key=lambda v: score[v])
            return {"selected_on": crit, "lr": lr, "round_by_seed": best[lr], "holdout_auroc": score[lr], "holdout_auroc_by_lr": score, "at_edge_of_grid": lr in (lrs[0], lrs[-1]),
                    "pred": [runs[inp, lr, s]["pred_fedavg"][r] for s, r in zip(seeds, best[lr])],
                    "convergence_holdout_auroc_by_round": [float(np.mean([a(runs[inp, lr, s]["pred_fedavg"][r], m) for s in seeds])) for r in range(len(z0["pred_fedavg"]))]}
        out["fedavg"] = shared(h, "all holdout visits"); out["fedavg_matched"] = shared(hs, "holdout visits with earlier labels")
        # personalized: shared model of the same round where there is no support
        def pers(z, c, j): p = z["pred_fedavg"][ck[c]].copy(); p[has] = z["pred_personalized"][c, j][has]; return p
        cand = {}
        for l in lrs:
            for j, ft in enumerate(F.FT_STEPS):
                bc = [max(range(len(ck)), key=lambda c: (a(pers(runs[inp, l, s], c, j), hs), -c)) for s in seeds]
                cand[l, j] = (float(np.mean([a(pers(runs[inp, l, s], c, j), hs) for s, c in zip(seeds, bc)])), bc)
        (l, j), (sc, bc) = max(cand.items(), key=lambda kv: kv[1][0])
        out["personalized"] = {"selected_on": "holdout visits with earlier labels", "lr": l, "fine_tuning_steps": F.FT_STEPS[j], "round_by_seed": [int(ck[c]) for c in bc], "holdout_auroc": sc, "pred": [pers(runs[inp, l, s], c, j) for s, c in zip(seeds, bc)]}
        # local only: supported visits only
        cand = {(l, j): float(np.mean([a(runs[inp, l, s]["pred_local"][j], hs) for s in seeds])) for l in lrs for j in range(len(F.LOCAL_ONLY_STEPS))}
        (l, j) = max(cand, key=cand.get); out["local"] = {"selected_on": "holdout visits with earlier labels", "lr": l, "steps": F.LOCAL_ONLY_STEPS[j], "holdout_auroc_supported_visits": cand[l, j], "pred": [runs[inp, l, s]["pred_local"][j] for s in seeds]}
        sel[inp] = {"rows": rows, "has_support": has, **out}
    return sel


def baselines(D, rows):
    """PHQ-9 score at T as a ranking; pooled logistic regression and LightGBM fitted on the fitting visits, with the
    setting chosen on the internal holdout. Returns predictions for `rows`."""
    import lightgbm as lgb
    el = C.eligible(D); fit = el & (D["part"] == C.FIT); hold = el & (D["part"] == C.INNER); y = D["y"]; out = {PHQ: {"pred": [D["X_Q"][rows, 0]], "setting": None}}
    for inp in C.INPUTS:
        Z = F.scaled(D, inp); X = C.matrix(D, inp)
        m = max((LogisticRegression(C=c, max_iter=2000).fit(Z[fit], y[fit]) for c in LR_C), key=lambda m: auroc(y[hold], m.predict_proba(Z[hold])[:, 1]))
        out[f"Logistic regression, pooled | {inp}"] = {"pred": [m.predict_proba(Z[rows])[:, 1]], "setting": {"C": float(m.C)}}
        g = max((lgb.LGBMClassifier(learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=1, verbose=-1, n_jobs=2, **p).fit(X[fit], y[fit]) for p in GBM),
                key=lambda m: auroc(y[hold], m.predict_proba(X[hold])[:, 1]))
        out[f"LightGBM, pooled | {inp}"] = {"pred": [g.predict_proba(X[rows])[:, 1]], "setting": {"n_estimators": g.n_estimators, "num_leaves": g.num_leaves}}
    return out


def evaluate(D, runs, logs, n_boot=N_BOOT) -> dict:
    sel = select(runs, D); any_inp = next(iter(sel)); rows = sel[any_inp]["rows"]; has = sel[any_inp]["has_support"]; val = D["part"][rows] == C.VAL; hold = D["part"][rows] == C.INNER
    y, pid, hist = D["y"][rows], D["pidx"][rows], D["history"][rows]; base = baselines(D, rows)
    crit = {"all": np.ones(len(rows), bool), "matched": has, "cold": ~has, "history": hist}                      # the holdout visits of the same kind supply the cut
    R = {"status": "synthetic data, no participant data" if D.get("synthetic") else "development evaluation in the validation participants of the earlier split (used before); not a final evaluation",
         "threshold_rule": threshold.__doc__, "seed_rule": metrics.__doc__,
         "selection": {i: {r: {k: v for k, v in sel[i][r].items() if k != "pred"} for r in SELECTED} for i in sel}, "sets": {}, "bytes": {k: v["bytes"] for k, v in logs.items()} if logs else None}
    for name, c in crit.items():
        m = val & c; hm = hold & c; ys = y[m]; models = {}; full = {}
        for i in sel:
            for r in REGIMES:
                if r == "local" and name != "matched": continue                                          # no local-only model where there is no earlier label: no score is made up
                if r == "personalized" and name == "cold": continue                                      # it is the shared model there
                key = "fedavg_matched" if (r == "fedavg" and name == "matched") else r                   # on matched visits every regime is chosen on the same holdout visits
                label = FALLBACK if (r == "personalized" and name != "matched") else r
                full[f"{label} | {i}"] = sel[i][key]["pred"]
        for k, v in base.items(): full[k] = v["pred"]
        models = {k: [p[m] for p in v] for k, v in full.items()}; mh = {k: [p[hm] for p in v] for k, v in full.items()}
        res = {k: metrics(ys, models[k], y[hm], mh[k]) for k in models}; cuts = {k: res[k]["threshold_by_seed"] for k in models}
        pairs = [(f"{r} | {i}", f"fedavg | {i}") for i in sel for r in ("personalized", "local", FALLBACK)] + [(f"{r} | W+H", f"{r} | W") for r in REGIMES] + [(f"{r} | W+H+Q", f"{r} | W+Q") for r in REGIMES] \
            + [(f"fedavg | {i}", PHQ) for i in sel] + [(f"fedavg | {i}", f"Logistic regression, pooled | {i}") for i in sel]
        ci, diff = boot(ys, pid[m], models, cuts, pairs, n_boot)
        R["sets"][name] = {"participants": int(len(np.unique(pid[m]))), "visits": int(m.sum()), "positive": int(ys.sum()), "share_of_all_evaluation_visits": float(m.sum() / val.sum()),
                           "holdout_visits_used_for_the_cut": int(hm.sum()), "always_negative": always_negative(ys),
                           "models": {k: {**res[k], "ci95": ci[k]} for k in models}, "paired_differences": diff}
    cov = R["sets"]["matched"]
    R["primary"] = {"comparison": "personalized | W minus fedavg | W, AUROC, eligible evaluation visits with earlier labels (identical inputs, same visits)",
                    "coverage": {"visits": cov["visits"], "of_all_eligible_evaluation_visits": int(val.sum()), "participants": cov["participants"]}, **cov["paired_differences"].get("personalized | W minus fedavg | W", {})}
    R["local_only_on_the_same_visits"] = cov["paired_differences"].get("local | W minus fedavg | W")
    R["personal_history_features_same_model"] = {"comparison": "fedavg | W+H minus fedavg | W, all eligible evaluation visits", **R["sets"]["all"]["paired_differences"].get("fedavg | W+H minus fedavg | W", {}),
                                                 "on_history_available_visits": R["sets"]["history"]["paired_differences"].get("fedavg | W+H minus fedavg | W")}
    return R


# ------------------------------------------------------------------------------------------------ tables
COLS = ["Method", "Inputs", "Visits", "Participants", "Positives", "Cut (by seed)", "TP", "FP", "TN", "FN", "Accuracy", "Balanced accuracy", "Sensitivity", "Specificity", "Precision", "AUROC (95% CI)", "AUPRC"]
TITLES = {"matched": "Table A. MAIN COMPARISON: eligible evaluation visits with earlier labels (same visits, identical inputs)",
          "all": "Table C. All eligible evaluation visits (separate analysis; personalized FL uses the shared model where no earlier label exists; local only has no model there and is not shown)",
          "cold": "Table D. Visits without earlier labels (shared model only)", "history": "Table E. Visits with personal history available (feature question)"}


def table_rows(name):
    reg = ["fedavg", "personalized", "local"] if name == "matched" else (["fedavg"] if name == "cold" else ["fedavg", FALLBACK])
    rows = [("Always negative", "none"), (PHQ, "PHQ-9 at T")] + [(r, i) for i in C.INPUTS for r in reg] + [(b, i) for i in C.INPUTS for b in ("Logistic regression, pooled", "LightGBM, pooled")]
    return rows


def tables(R=None, coverage=None) -> str:
    """Markdown tables. With R = None every metric cell is blank (layout only); `coverage` then supplies the visit
    and participant counts, which are known from the data audit and are not results."""
    f = lambda v, d=3: "" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v)); out = []
    for name in ("matched", "all", "cold", "history"):
        S = R["sets"][name] if R else None; n = (S["visits"], S["participants"], S["positive"]) if R else (*(coverage or {}).get(name, ("", "")), "")
        out += [f"### {TITLES[name]}", "", "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
        for meth, inp in table_rows(name):
            key = meth if meth == PHQ else f"{meth} | {inp}"; cells = [""] * 12
            if R and meth == "Always negative":
                a = S["always_negative"]; cells = ["none", a["tp"], a["fp"], a["tn"], a["fn"], f(a["accuracy"]), f(a["balanced_accuracy"]), f(a["sensitivity"]), f(a["specificity"]), "", "", ""]
            elif R and key in S["models"]:
                v = S["models"][key]; cells = [", ".join("none" if np.isinf(t) else f"{t:.3g}" for t in v["threshold_by_seed"]), f(v["tp"], 1), f(v["fp"], 1), f(v["tn"], 1), f(v["fn"], 1), f(v["accuracy"]), f(v["balanced_accuracy"]), f(v["sensitivity"]),
                                               f(v["specificity"]), f(v["precision"]), f"{v['auroc']:.3f} ({v['ci95']['auroc'][0]:.3f}-{v['ci95']['auroc'][1]:.3f})", f(v["auprc"])]
            elif R: continue
            out.append("| " + " | ".join(map(str, [meth, inp, *n, *cells])) + " |")
        out.append("")
        if name == "matched":
            out += ["### Table B. Paired differences on the visits of Table A (95% CI from draws of whole participants)", "", "| Comparison | Inputs | AUROC difference (primary) | Accuracy difference | Balanced accuracy difference |", "|---|---|---|---|---|"]
            for i in C.INPUTS:
                for r, lab in (("personalized", "Personalized FL minus shared FedAvg"), ("local", "Local only minus shared FedAvg")):
                    d = S["paired_differences"].get(f"{r} | {i} minus fedavg | {i}") if R else None
                    out.append(f"| {lab}{' (MAIN)' if (r, i) == ('personalized', 'W') else ''} | {i} | " + " | ".join(f"{d[m]['estimate']:+.3f} ({d[m]['ci95'][0]:+.3f} to {d[m]['ci95'][1]:+.3f})" if d else "" for m in BOOTED) + " |")
            out.append("")
        out += [f"Check-in quota on the same visits (the same number of slots for every method): slots, cases found, cases missed, false flags", "", "| Method | Inputs | Slots | Cases found | Cases missed | False flags |", "|---|---|---|---|---|---|"]
        for meth, inp in [("Random selection (expected)", "none")] + table_rows(name)[1:]:
            key = meth if meth == PHQ else f"{meth} | {inp}"
            if R and meth.startswith("Random"): c = next(iter(S["models"].values()))["check_in"]; e = c["expected_found_at_random"]; cells = [c["slots"], f(e, 1), f(S["positive"] - e, 1), f(c["slots"] - e, 1)]
            elif R and key in S["models"]: c = S["models"][key]["check_in"]; cells = [c["slots"], f(c["cases_found"], 1), f(c["cases_missed"], 1), f(c["false_flags"], 1)]
            elif R: continue
            else: cells = [""] * 4
            out.append("| " + " | ".join(map(str, [meth, inp, *cells])) + " |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    if "--layout" in sys.argv:                                      # blank layout: counts of visits and participants from the audit, every metric cell empty
        a = json.loads((C.OUT / "data_audit.json").read_text())["counts"]["validation"]
        cov = {"all": (a["visits"], a["participants"]), "matched": (a["visits_with_support"], a["participants_with_a_supported_visit"]), "cold": (a["visits"] - a["visits_with_support"], ""), "history": (a["visits_with_history"], "")}
        head = ("# Results tables: layout (no experiment has been run; every metric cell is blank)\n\nCohort: validation participants of the earlier split (development evaluation). Counts of visits and participants come from "
                "`data_audit.json`; positives and all metrics are filled only by the authorized run (`python ppn_eval.py`).\nTP, FP, TN, FN and the rates are means over the 5 seeds at each seed's own cut, chosen on internal-holdout visits of the same kind.\n\n")
        (C.OUT / "RESULTS_TABLE_LAYOUT.md").write_text(head + tables(None, cov)); print("layout written"); sys.exit()
    synth = "--synthetic" in sys.argv
    if not synth: C.approved("full")
    D = C.load(synth); folder = C.PRIV / ("synthetic/runs" if synth else "runs"); out = C.OUT / ("synthetic" if synth else ".")
    logs = json.loads((out / "run_logs.json").read_text()) if (out / "run_logs.json").exists() else None
    R = evaluate(D, load_runs(folder, D), logs, n_boot=200 if synth else N_BOOT); (out / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out / "RESULTS_TABLES.md").write_text(f"# Results tables ({R['status']})\n\n" + tables(R))
    print(R["status"]); print("primary (AUROC):", R["primary"].get("auroc")); print("tables:", out / "RESULTS_TABLES.md")
