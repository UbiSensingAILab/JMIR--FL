"""Simple baselines and the reanalysis of the wearable additions (protocol A1, A2, E2). Study Python.

  A2  raw PHQ-9 score at T used directly as the ranking: no model, nothing fitted
  A1  pooled L2 logistic regression and pooled LightGBM, 7 input configurations, both outcomes (new fits)
      pooled AutoGluon network and pooled MLP for the elevated outcome: REUSED from the saved v30 predictions,
      with the selection recomputed here from the internal holdout and compared with the stored selection
  E2  paired change in AUROC when W is added (W+C vs C, W+Q vs Q, W+C+Q vs C+Q) for every model class, with the
      protocol's readings (95% CI, 90% CI within +-0.02, one-sided improvement); FedAvg and DCFed from saved v30 runs

Rules: fitted on the fitting participants only; every setting chosen on the internal holdout (AUROC); the reference
participants are not used; the validation participants are scored once at the chosen settings; test participants
are not in the data file. Validation results are development results, not final test results.

Usage (from scripts/psyche_fl):
  python ea_baselines.py --synthetic     smoke test on random numbers, output in a temporary folder
  python ea_baselines.py                 the real run -> results/psyche_fl/early_awareness/baselines/
"""
from __future__ import annotations
import json, sys, tempfile, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import ea_common as E

SYNTH = "--synthetic" in sys.argv
OUT = Path(tempfile.mkdtemp(prefix="ea_baselines_synth_")) if SYNTH else E.OUT / "baselines"
PRIV = OUT / "private" if SYNTH else E.PRIV / "baselines"
N_BOOT = 100 if SYNTH else E.N_BOOT
LR_C = [10.0 ** k for k in np.arange(-4, 2.01, 0.5)]                 # inverse regularisation strength, half-decade steps
LGB_GRID = [(nl, mc) for nl in (4, 8, 16) for mc in (20, 50)]        # (num_leaves, min_child_samples)
LGB_TREES, LGB_STEP = (100, 25) if SYNTH else (1000, 25)
LGB_FIXED = {"learning_rate": 0.03, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0, "n_jobs": 1, "verbose": -1}
V30 = E.ROOT / "research_datasets" / "psyche_fl" / "autogluon_primary"
V30_LR = (0.0001, 0.0003, 0.001, 0.003, 0.01)
CMD = "cd scripts/psyche_fl && python ea_baselines.py"


def scaled(X, fit):
    """Mean and SD from the fitting rows; missing value -> mean (0 after scaling). The rule of the networks."""
    mean = np.nanmean(X[fit], 0); mean = np.nan_to_num(mean); sd = np.nan_to_num(np.nanstd(X[fit], 0)) + 1e-9
    return np.nan_to_num((X - mean) / sd)


def fit_lr(args):
    outcome, cfg, D = args
    from sklearn.linear_model import LogisticRegression
    e = E.eligible(D, outcome); part, y = D["part"], D["y"]
    fit, inn, val = e & (part == E.FIT), e & (part == E.INNER), e & (part == E.VAL)
    X = scaled(E.matrix(D, cfg), fit); grid = list(LR_C); auc = {}; pred = {}; ext = 0
    def one(c):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=5000).fit(X[fit], y[fit])
        auc[c] = float(E.aurocs(y[inn], m.predict_proba(X[inn])[:, 1])[0]); pred[c] = m.predict_proba(X[val])[:, 1], int(m.n_iter_[0])
    for c in grid: one(c)
    while True:                                                        # protocol: a choice at the edge extends the grid by one step
        best = max(sorted(auc), key=lambda c: auc[c])                  # ties: the stronger regularisation
        srt = sorted(auc)
        if best not in (srt[0], srt[-1]) or ext >= 6: break
        one(best * 10 ** 0.5 if best == srt[-1] else best / 10 ** 0.5); ext += 1
    srt = sorted(auc)
    return outcome, cfg, {"C": best, "holdout_auroc_by_C": {f"{c:.6g}": auc[c] for c in srt}, "grid_extensions": ext, "at_edge_after_extension": bool(best in (srt[0], srt[-1])),
                          "iterations": pred[best][1], "n_inputs": int(X.shape[1]), "missing_inputs": "mean of the fitting rows"}, pred[best][0]


def fit_lgb(args):
    outcome, cfg, D = args
    import lightgbm as lgb
    e = E.eligible(D, outcome); part, y = D["part"], D["y"]
    fit, inn, val = e & (part == E.FIT), e & (part == E.INNER), e & (part == E.VAL)
    X = E.matrix(D, cfg); steps = list(range(LGB_STEP, LGB_TREES + 1, LGB_STEP)); hold = {}; keep = {}
    for g in LGB_GRID:
        for s in E.SEEDS:
            m = lgb.LGBMClassifier(n_estimators=LGB_TREES, num_leaves=g[0], min_child_samples=g[1], random_state=s, **LGB_FIXED).fit(X[fit], y[fit])
            a = np.array([E.aurocs(y[inn], m.predict_proba(X[inn], num_iteration=k)[:, 1])[0] for k in steps]); k = steps[int(a.argmax())]
            hold[g, s] = float(a.max()); keep[g, s] = (k, m.predict_proba(X[val], num_iteration=k)[:, 1])
    mean = {g: float(np.mean([hold[g, s] for s in E.SEEDS])) for g in LGB_GRID}; best = max(LGB_GRID, key=lambda g: mean[g])
    return outcome, cfg, {"num_leaves": best[0], "min_child_samples": best[1], "trees_by_seed": {s: keep[best, s][0] for s in E.SEEDS},
                          "holdout_auroc_by_setting": {f"{g[0]} leaves, {g[1]} min rows": mean[g] for g in LGB_GRID}, "missing_inputs": "LightGBM's own handling of missing values",
                          "trees_at_limit": bool(any(keep[best, s][0] == LGB_TREES for s in E.SEEDS))}, np.array([keep[best, s][1] for s in E.SEEDS])


def reuse_v30(D, folder: str, method: str, cfg: str):
    """Saved v30 predictions (elevated outcome): selection recomputed on the internal holdout exactly as agp_eval.py."""
    y, part = D["y"], D["part"]; y_in = y[part == E.INNER]; n_in = len(y_in); first = 1 if method in ("fedavg", "dcfed") else 0
    tag = lambda lr, s: V30 / folder / f"{cfg.replace('+', '')}_lr{lr}_s{s}.npz"
    inner = {}
    for lr in V30_LR:
        for s in E.SEEDS:
            P = np.load(tag(lr, s))[method][..., :n_in].astype(np.float64); shp = P.shape[:-1]; P2 = P.reshape(-1, n_in)
            v = np.isfinite(P2).all(-1) & (P2.max(-1) > P2.min(-1)); a = np.where(v, E.aurocs(y_in, np.nan_to_num(P2)), 0.5).reshape(shp)
            inner[lr, s] = a.mean(1) if a.ndim == 2 else a
    best = {lr: float(np.mean([inner[lr, s][first:].max() for s in E.SEEDS])) for lr in V30_LR}; lr = max(V30_LR, key=lambda v: best[v])
    step = {s: int(inner[lr, s][first:].argmax()) + first for s in E.SEEDS}
    Ps = [np.nan_to_num(np.load(tag(lr, s))[method][step[s]][..., n_in:].astype(np.float64).reshape(-1, int((part == E.VAL).sum())), nan=0.5) for s in E.SEEDS]
    return {"lr": lr, "step_by_seed": step, "files": f"research_datasets/psyche_fl/autogluon_primary/{folder}/{cfg.replace('+', '')}_lr{lr}_s<seed>.npz[{method}]"}, Ps


def main():
    if not SYNTH:                                                      # no run on participant data before the release is recorded
        rel = E.OUT / "B_RELEASE.json"                                # the author's instruction to run B; this is not the protocol sign-off
        assert rel.exists() and json.loads(rel.read_text())["released"] == ["B"], f"release of the baselines not recorded ({rel}); only --synthetic may run"
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); PRIV.mkdir(parents=True, exist_ok=True)
    D = E.load(SYNTH); y, part, pid = D["y"], D["part"], D["pidx"]
    cfg_file = {"written_before_fitting": True, "synthetic": SYNTH, "data": "random numbers" if SYNTH else str(E.DATA.relative_to(E.ROOT)), "data_sha256": None if SYNTH else E.DATA_SHA,
                "outcomes": {"elevated": "PHQ-9 >= 10 at T+3, all assessments", "newly": "PHQ-9 >= 10 at T+3 among assessments with PHQ-9 < 10 at T"},
                "fitted_on": "fitting participants", "settings_chosen_on": "internal holdout, AUROC", "scored_on": "validation participants (development cohort, reused)",
                "reference_participants": "not used", "test_participants": "not in the data file",
                "logistic_regression": {"penalty": "L2", "solver": "lbfgs", "max_iter": 5000, "C_grid": LR_C, "edge_rule": "extend by half a decade while the choice is at an edge (at most 6 times)",
                                        "preprocessing": "mean and SD of the fitting rows of the outcome's cohort; missing value -> mean"},
                "lightgbm": {"grid_num_leaves_min_child_samples": LGB_GRID, "trees_max": LGB_TREES, "trees_checked_every": LGB_STEP, "fixed": LGB_FIXED, "seeds": list(E.SEEDS),
                             "selection": "for each setting the best number of trees per seed on the holdout, mean over seeds, highest mean"},
                "raw_score": "PHQ-9 total score at T (column 0 of the Q block), no fitting; missing scores at T: none",
                "bootstrap": {"draws": N_BOOT, "unit": "whole validation participants", "seed": E.BOOT_SEED, "same_draws_for_all_rows_of_an_outcome": True},
                "equivalence_margin_auroc": E.MARGIN, "counts": {o: E.counts(D, o) for o in E.OUTCOMES}, "command": CMD + (" --synthetic" if SYNTH else "")}
    assert not np.isnan(D["X_Q"][:, 0]).any()
    (OUT / "run_config.json").write_text(json.dumps(cfg_file, indent=1))
    jobs = [(o, c, D) for o in E.OUTCOMES for c in E.CONFIGS]
    with ProcessPoolExecutor(max_workers=7) as ex:
        lr_res = list(ex.map(fit_lr, jobs)); lgb_res = list(ex.map(fit_lgb, jobs))
    R = {"status": "synthetic smoke test, no participant data" if SYNTH else "PRELIMINARY: validation cohort (development, reused), run before the protocol sign-off; not a final test result",
         "counts": cfg_file["counts"], "selection": {}, "performance": {}, "wearable_added": {}, "sources": {}, "reuse_checks": {}, "not_available": [], "provenance": {}}
    save = {}
    for o in E.OUTCOMES:
        e = E.eligible(D, o); val = e & (part == E.VAL); yv = y[val]; S = E.Scorer(yv, pid[val], N_BOOT); models = []
        S.add(("raw PHQ-9 at T", "Q"), [D["X_Q"][val, 0]]); R["selection"].setdefault(o, {})
        for name, res in (("logistic regression", lr_res), ("LightGBM", lgb_res)):
            models.append(name)
            for oo, c, info, p in res:
                if oo != o: continue
                S.add((name, c), [p] if p.ndim == 1 else list(p)); R["selection"][o].setdefault(name, {})[c] = info; save[f"{o}|{name}|{c}"] = p
        if o == "elevated" and not SYNTH:
            stored = {"runs": json.loads((E.ROOT / "results/psyche_fl/autogluon_primary/results.json").read_text()),
                      "runs_mlp": json.loads((E.ROOT / "results/psyche_fl/autogluon_primary/results_mlp.json").read_text())}
            for name, folder, method in (("AutoGluon network, pooled", "runs", "pooled"), ("MLP 32-16, pooled", "runs_mlp", "pooled"),
                                         ("AutoGluon network, FedAvg", "runs", "fedavg"), ("AutoGluon network, DCFed (hard 0.5)", "runs", "dcfed")):
                models.append(name)
                for c in E.CONFIGS:
                    info, Ps = reuse_v30(D, folder, method, c); S.add((name, c), Ps); R["selection"][o].setdefault(name, {})[c] = info
                    st = stored[folder]; old = st["performance"][c][method]["selected"]["auroc"]; new = S.value((name, c))["auroc"]
                    R["reuse_checks"][f"{name}|{c}"] = {"same_learning_rate": st["selection"][c][method]["lr"] == info["lr"],
                                                         "same_steps": [int(v) for v in st["selection"][c][method]["step_by_seed"].values()] == list(info["step_by_seed"].values()),
                                                         "auroc_gap": abs(old["estimate"] - new["estimate"]), "ci_gap": float(np.abs(np.array(old["ci"]) - np.array(new["ci95"])).max())}
        else:
            R["not_available"].append({"outcome": o, "models": ["AutoGluon network (pooled, FedAvg, DCFed)", "MLP 32-16, pooled"],
                                       "reason": "synthetic run" if SYNTH else "no saved run was trained on this cohort; new training required (experiment E3)"})
        R["performance"][o] = {"raw PHQ-9 at T": {"Q": S.value(("raw PHQ-9 at T", "Q"))}, **{m: {c: S.value((m, c)) for c in E.CONFIGS} for m in models}}
        R["wearable_added"][o] = {m: {f"{a} minus {b}": S.diff((m, a), (m, b)) for a, b in E.WEARABLE_ADDED} for m in models}
        R["sources"][o] = {m: {"above_chance_lower_95": {c: bool(S.value((m, c))["auroc"]["ci95"][0] > 0.5) for c in ("W", "C", "Q")},
                               "Q minus C": S.diff((m, "Q"), (m, "C")), "C minus W": S.diff((m, "C"), (m, "W"))} for m in models}
        R["sources"][o]["raw PHQ-9 at T"] = {"above_chance_lower_95": {"Q": bool(S.value(("raw PHQ-9 at T", "Q"))["auroc"]["ci95"][0] > 0.5)}}
        for m in models:
            if ("logistic regression", "Q") in S.point: R["sources"][o][m]["Q model minus raw PHQ-9 at T"] = S.diff((m, "Q"), ("raw PHQ-9 at T", "Q"))
    if not SYNTH:
        bad = {k: v for k, v in R["reuse_checks"].items() if not (v["same_learning_rate"] and v["same_steps"] and v["auroc_gap"] < 1e-9 and v["ci_gap"] < 1e-6)}     # v30 kept its bootstrap values in single precision
        R["reuse_checks_all_passed"] = not bad; R["reuse_checks_failed"] = bad
    R["provenance"] = {"file": str((OUT / "results.json").relative_to(E.ROOT)) if not SYNTH else str(OUT / "results.json"), "command": cfg_file["command"],
                       "run_id": "performance[<outcome>][<model>][<input>] and wearable_added[<outcome>][<model>][<comparison>] in the file",
                       "predictions": str(PRIV / "validation_predictions.npz"), "seconds": time.time() - t0}
    np.savez_compressed(PRIV / "validation_predictions.npz", **save)
    (OUT / "results.json").write_text(json.dumps(R, indent=1)); report(R, cfg_file)
    print("written", OUT, f"{time.time() - t0:.0f}s"); print(json.dumps({"reuse_checks_all_passed": R.get("reuse_checks_all_passed"), "not_available": R["not_available"]}, indent=1))


def report(R, cfg):
    md = ["# Baselines and reanalysis of the wearable additions (protocol A1, A2, E2)", "", f"Status: {R['status']}.",
          "Fitted on the fitting participants, settings chosen on the internal holdout, scored once on the validation participants. Test participants are not in the data file.",
          f"95% CIs: {cfg['bootstrap']['draws']} draws of whole validation participants, the same draws for every row of an outcome. Reproduce: `{cfg['command']}`; every value is in `results.json` under the keys named in its `provenance`."]
    for o in E.OUTCOMES:
        n = R["counts"][o]["validation"]; P = R["performance"][o]
        md += ["", f"## Outcome: {cfg['outcomes'][o]}", "", f"Validation: {n['participants']} participants, {n['assessments']} assessments, {n['positive']} positive "
               f"(prevalence {n['positive'] / n['assessments']:.3f}).", "", "### AUROC (95% CI) and AUPRC", "", "| Model | " + " | ".join(E.CONFIGS) + " |", "|---|" + "---|" * 7]
        md.append("| raw PHQ-9 at T (no model) | | | " + E.e3(P["raw PHQ-9 at T"]["Q"]["auroc"]) + "; AUPRC " + E.f3(P["raw PHQ-9 at T"]["Q"]["auprc"]["estimate"]) + " | | | | |")
        for m in P:
            if m == "raw PHQ-9 at T": continue
            md.append(f"| {m} | " + " | ".join(E.e3(P[m][c]["auroc"]) + "; AUPRC " + E.f3(P[m][c]["auprc"]["estimate"]) for c in E.CONFIGS) + " |")
        md += ["", "### Change in AUROC when wearable inputs are added", "", "Equivalent = 90% CI inside -0.02 to +0.02. Improves = lower limit of the 90% CI above 0. Lower = 95% CI entirely below 0. Secondary, not adjusted for multiplicity.", "",
               "| Model | Comparison | Change (95% CI) | 90% CI | Equivalent within 0.02 | Improves | Lower |", "|---|---|---|---|---|---|---|"]
        for m, comp in R["wearable_added"][o].items():
            for k, d in comp.items():
                a = d["auroc"]; md.append(f"| {m} | {k} | {E.s3(a)} | {a['ci90'][0]:+.3f} to {a['ci90'][1]:+.3f} | {'yes' if a['equivalent_within_margin'] else 'no'} | {'yes' if a['one_sided_improvement'] else 'no'} | {'yes' if a['ci95'][1] < 0 else 'no'} |")
        md += ["", "### Selected settings (internal holdout)", ""]
        for m, sel in R["selection"][o].items():
            md.append(f"- {m}: " + "; ".join(f"{c}: " + ", ".join(f"{k} {v}" for k, v in s.items() if k in ("C", "num_leaves", "min_child_samples", "lr", "grid_extensions", "at_edge_after_extension", "trees_at_limit")) for c, s in sel.items()))
    if R["not_available"]: md += ["", "## Not available", ""] + [f"- {x['outcome']}: {', '.join(x['models'])}: {x['reason']}" for x in R["not_available"]]
    if "reuse_checks_all_passed" in R: md += ["", f"Reused v30 runs: selection and AUROC recomputed here equal the stored values in all {len(R['reuse_checks'])} cases: {R['reuse_checks_all_passed']}."]
    (OUT / "REPORT.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
