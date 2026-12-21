"""HRV and PHQ-9 data set with the original job inside 5-fold cross-validation (results/hrv_phq9_rq12/PROTOCOL.md, Amendment 1).
  ../../.venv311/bin/python hrv_job_eval.py     refuses to run twice
"""
import glob, json
import numpy as np
import md_common as M

PRIV = M.ROOT / "research_datasets" / "hrv_phq9_job"; OUT = M.ROOT / "results" / "hrv_phq9_rq12" / "original_job"; CFG = list(M.BLOCKS); ADD = [("W+C", "C"), ("W+Q", "Q"), ("W+C+Q", "C+Q")]

if __name__ == "__main__":
    assert not (OUT / "results.json").exists(), "results exist; this analysis is scored once"
    logs = [json.load(open(f)) for k in range(1, 6) for f in glob.glob(str(OUT / f"logs_fold{k}" / "*.json"))]; trained = all(l["fedavg"]["checks"]["returned_differs"] for l in logs); assert len(logs) == 875, len(logs)
    P = None; sels = {}; failed = []
    for k in range(1, 6):
        D, sel, V, fl = M.select_and_predict(PRIV / f"fold{k}", OUT / f"logs_fold{k}", CFG); y = D["y"]; te = np.flatnonzero(D["part"] == 3); failed += [dict(f, fold=k) for f in fl]
        if P is None: P = {f"{c}|fedavg": np.full((5, len(y)), np.nan) for c in CFG} | {f"{c}|logistic": np.full((1, len(y)), np.nan) for c in CFG}; raw = D["X_Q"][:, 0][None]
        for c in CFG: P[f"{c}|fedavg"][:, te] = np.array(V[c, "fedavg"]); P[f"{c}|logistic"][0, te] = V[c, "logistic"][0]
        sels[str(k)] = {c: {"lr": sel[c]["fedavg"]["lr"], "at_edge_of_grid": sel[c]["fedavg"]["at_edge_of_grid"], "holdout_auroc": sel[c]["fedavg"]["holdout_auroc_by_lr"][sel[c]["fedavg"]["lr"]], "logistic_C": sel[c]["logistic"]["C"]} for c in CFG}
    assert all(np.isfinite(v).all() for v in P.values()); P["Q|raw"] = raw
    perf, diff = M.summarise(y, P, np.arange(len(y)), 2000, 20261217, [((a, m), (b, m)) for a, b in ADD for m in ("fedavg", "logistic")])
    R = {"analysis": "HRV and PHQ-9 data set, original job of the PSYCHE-D analysis inside one 5-fold cross-validation, client batch size = min(32, rows); 49 participants, all used in earlier analyses",
         "participants": int(len(y)), "events": int(y.sum()), "every_job_changed_the_weights": trained, "failed_jobs": failed, "selection_by_fold": sels,
         "performance": {c: {m: perf[f"{c}|{m}"] for m in ("fedavg", "logistic")} for c in CFG}, "benchmark_phq9_middle": perf["Q|raw"],
         "wearable_added": {f"{a} minus {b}": {m: diff[f"{a} minus {b}|{m}"] for m in ("fedavg", "logistic")} for a, b in ADD}}
    (OUT / "results.json").write_text(json.dumps(R, indent=1)); f = lambda d: f"{d['estimate']:.3f} ({d['ci95'][0]:.3f} to {d['ci95'][1]:.3f})"; print("every job changed the weights:", trained, "| failed", len(failed))
    for c in CFG: print(f"{c:6s} FedAvg {f(R['performance'][c]['fedavg']['auroc'])} | logistic {f(R['performance'][c]['logistic']['auroc'])}")
    print("raw", f(R["benchmark_phq9_middle"]["auroc"]))
    for k, d in R["wearable_added"].items(): print(k, "FedAvg", f(d["fedavg"]["auroc"]), "| logistic", f(d["logistic"]["auroc"]))
