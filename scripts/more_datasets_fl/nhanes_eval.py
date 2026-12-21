"""NHANES with the original job: selection in the holdout, then the validation participants are scored once (results/nhanes_rq12/PROTOCOL.md).
  ../../.venv311/bin/python nhanes_eval.py     refuses to run twice
"""
import glob, json
import numpy as np
import md_common as M

PRIV = M.ROOT / "research_datasets" / "nhanes_rq12"; OUT = M.ROOT / "results" / "nhanes_rq12"; CFG = ["W", "C", "W+C"]

if __name__ == "__main__":
    assert not (OUT / "results.json").exists(), "results exist; the validation participants are not scored again"
    logs = [json.load(open(f)) for f in glob.glob(str(OUT / "logs" / "*.json"))]; trained = all(l["fedavg"]["checks"]["returned_differs"] for l in logs); assert trained and len(logs) == 75
    D, sel, V, failed = M.select_and_predict(PRIV, OUT / "logs", CFG); y, part = D["y"], D["part"]; val = part == 3
    P = {f"{c}|{m}": np.array(V[c, m]) for c in CFG for m in ("fedavg", "logistic")}
    perf, diff = M.summarise(y[val], P, D["pidx"][val], 2000, 20261217, [(("W+C", m), ("C", m)) for m in ("fedavg", "logistic")])
    perf = {k: v for k, v in perf.items()}; pairs = {m: diff[f"W+C minus C|{m}"] for m in ("fedavg", "logistic")}
    # summarise keys pairs by tuple: rebuild with string keys
    R = {"analysis": "NHANES 2011 to 2014, detection of PHQ-9 of 10 or higher at the same visit, original job of the PSYCHE-D analysis; development evaluation in reused participants",
         "validation": {"participants": int(val.sum()), "events": int(y[val].sum()), "event_rate": float(y[val].mean())}, "fitting": {"participants": int((part == 0).sum()), "events": int(y[part == 0].sum())},
         "every_job_changed_the_weights": trained, "failed_jobs": failed, "selection": sel, "performance": {c: {m: perf[f"{c}|{m}"] for m in ("fedavg", "logistic")} for c in CFG}, "wearable_added": {"W+C minus C": pairs}}
    (OUT / "results.json").write_text(json.dumps(R, indent=1)); f = lambda d: f"{d['estimate']:.3f} ({d['ci95'][0]:.3f} to {d['ci95'][1]:.3f})"; print(R["validation"])
    for c in CFG: print(c, "FedAvg", f(R["performance"][c]["fedavg"]["auroc"]), "| logistic", f(R["performance"][c]["logistic"]["auroc"]), "| lr", sel[c]["fedavg"]["lr"], sel[c]["fedavg"]["at_edge_of_grid"], "holdout", round(sel[c]["fedavg"]["holdout_auroc_by_lr"][sel[c]["fedavg"]["lr"]], 3))
    print("W+C minus C FedAvg", f(pairs["fedavg"]["auroc"]), "| logistic", f(pairs["logistic"]["auroc"]), "| failed", len(failed))
