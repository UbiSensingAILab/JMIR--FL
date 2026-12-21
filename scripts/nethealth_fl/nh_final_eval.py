"""NetHealth final evaluation (PROTOCOL.md, Amendment 1): reproduction check on the holdout rows, then the final participants are scored once.
  ../../.venv311/bin/python nh_final_eval.py     writes results/nethealth_rq12/final_results.json; refuses to run twice
"""
import json, sys, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
import nh_eval as E

OUT = E.OUT; FRUNS = E.PRIV / "final" / "runs"

if __name__ == "__main__":
    assert not (OUT / "final_results.json").exists(), "final results exist; the final participants are not scored again"
    R0 = json.loads((OUT / "results.json").read_text()); sel = R0["selection"]; D = np.load(E.PRIV / "final" / "data.npz"); y, part, pidx = D["y"], D["part"], D["pidx"]
    y_in, y_fi, pid_fi = y[part == 1], y[part == 3], pidx[part == 3]; n_in = len(y_in); gap = 0.0; V = {}
    for c in E.CONFIGS:                                                # reproduction check: holdout columns only
        for s in E.SEEDS:
            t = E.tag(c, sel[c]["fedavg"]["lr"], s); gap = max(gap, float(np.abs(np.load(FRUNS / f"{t}.npz")["fedavg"][:, :n_in] - np.load(E.RUNS / f"{t}.npz")["fedavg"][:, :n_in]).max()))
    print("largest absolute difference of holdout predictions, repeated against stored jobs:", gap); assert gap < 1e-4, "the repeated jobs do not reproduce the stored ones"
    # ---- the final columns are read from here on
    for c in E.CONFIGS:
        V[c, "fedavg"] = [np.load(FRUNS / f"{E.tag(c, sel[c]['fedavg']['lr'], s)}.npz")["fedavg"][sel[c]["fedavg"]["step_by_seed"][str(s)]][n_in:].astype(np.float64)[None] for s in E.SEEDS]
    fit, fin = part == 0, part == 3
    for c, blocks in E.CONFIGS.items():
        X = np.hstack([D[f"X_{b}"] for b in blocks]); mean = np.nan_to_num(np.nanmean(X[fit], 0)); sd = np.nan_to_num(np.nanstd(X[fit], 0)) + 1e-9; Z = np.nan_to_num((X - mean) / sd)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); m = LogisticRegression(C=sel[c]["logistic"]["C"], penalty="l2", solver="lbfgs", max_iter=5000).fit(Z[fit], y[fit])
        V[c, "logistic"] = [m.predict_proba(Z[fin])[:, 1][None]]
    V["CES-D total at T", "raw"] = [D["X_Q"][fin, 0][None]]
    rng = np.random.default_rng(E.BOOT_SEED + 1); people = np.unique(pid_fi); rows_of = {p: np.flatnonzero(pid_fi == p) for p in people}
    draws = [np.concatenate([rows_of[p] for p in rng.choice(people, len(people))]) for _ in range(E.N_BOOT)]
    def met(Ps, idx=None):
        yy = y_fi if idx is None else y_fi[idx]; o = np.zeros((len(Ps), 2))
        for i, P in enumerate(Ps):
            Q = P if idx is None else P[:, idx]; o[i] = E.aurocs(yy, Q).mean(), np.mean([E.auprc(yy, q) for q in Q])
        return o.mean(0)
    point = {k: met(v) for k, v in V.items()}; boot = {k: np.zeros((E.N_BOOT, 2)) for k in V}
    for b, idx in enumerate(draws):
        for k, v in V.items(): boot[k][b] = met(v, idx)
    S = lambda k: {mt: {"estimate": float(point[k][j]), "ci95": E.ci(boot[k][:, j])} for j, mt in enumerate(("auroc", "auprc"))}
    Dd = lambda a, b: {mt: {"estimate": float(point[a][j] - point[b][j]), "ci95": E.ci(boot[a][:, j] - boot[b][:, j])} for j, mt in enumerate(("auroc", "auprc"))}
    R = {"analysis": "NetHealth final evaluation (PROTOCOL.md, Amendment 1); scored once; models and settings selected before in the internal holdout",
         "final": {"participants": int(len(people)), "assessments": int(len(y_fi)), "events": int(y_fi.sum()), "event_rate": float(y_fi.mean())}, "n_boot": E.N_BOOT, "bootstrap_unit": "whole participants",
         "reproduction_check_max_abs_difference_holdout_predictions": gap,
         "performance": {c: {m: S((c, m)) for m in ("fedavg", "logistic")} for c in E.CONFIGS}, "benchmark_cesd_total_at_T": S(("CES-D total at T", "raw")),
         "wearable_added": {f"{a} minus {b}": {m: Dd((a, m), (b, m)) for m in ("fedavg", "logistic")} for a, b in E.ADD}}
    (OUT / "final_results.json").write_text(json.dumps(R, indent=1)); f = lambda d: f"{d['estimate']:.3f} ({d['ci95'][0]:.3f} to {d['ci95'][1]:.3f})"
    print(R["final"]); va = R0["performance"]
    for c in E.CONFIGS: print(f"{c:6s} FedAvg final {f(R['performance'][c]['fedavg']['auroc'])} | validation {f(va[c]['fedavg']['auroc'])} | logistic final {f(R['performance'][c]['logistic']['auroc'])}")
    print("raw", f(R["benchmark_cesd_total_at_T"]["auroc"]))
    for k, d in R["wearable_added"].items(): print(k, "final", f(d["fedavg"]["auroc"]), "| validation", f(R0["wearable_added"][k]["fedavg"]["auroc"]), "| AUPRC final", f(d["fedavg"]["auprc"]))
