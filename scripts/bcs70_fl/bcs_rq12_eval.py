"""BCS70 repeat of RQ1 and RQ2: selection in the internal holdout, then the validation participants are scored once.
Selection rule and seed combination as in scripts/psyche_fl/agp_eval.py; pooled logistic regression as in ea_baselines.py.
  python3 bcs_rq12_eval.py          writes results/bcs70_rq12/results.json and COMPARISON.md; refuses to run twice
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts" / "psyche_fl"))
from metrics import auprc
from sklearn.linear_model import LogisticRegression

PRIV = ROOT / "research_datasets" / "bcs70_rq12"; OUT = ROOT / "results" / "bcs70_rq12"; RUNS, LOGS = PRIV / "runs", OUT / "logs"
CONFIGS = {"W": "W", "C": "C", "Q": "Q", "W+C": "WC", "W+Q": "WQ", "C+Q": "CQ", "W+C+Q": "WCQ"}; LR_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01); SEEDS = (1, 2, 3, 4, 5); N_BOOT = 2000; BOOT_SEED = 20261216
METHODS = ("fedavg", "pooled", "dcfed", "local"); ADD = [("W+C", "C"), ("W+Q", "Q"), ("W+C+Q", "C+Q")]; LR_C = [10.0 ** k for k in np.arange(-4, 2.01, 0.5)]
tag = lambda c, lr, s: f"{c.replace('+', '')}_lr{lr}_s{s}"


def aurocs(y, P):
    n1 = y.sum(); n0 = len(y) - n1; return (rankdata(P, axis=1)[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
def valid(P): return np.isfinite(P).all(-1) & (P.max(-1) > P.min(-1))
def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def logistic(X, y, fit, inn, val):
    mean = np.nan_to_num(np.nanmean(X[fit], 0)); sd = np.nan_to_num(np.nanstd(X[fit], 0)) + 1e-9; Z = np.nan_to_num((X - mean) / sd); auc = {}; pred = {}; ext = 0
    def one(c):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); m = LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=5000).fit(Z[fit], y[fit])
        auc[c] = float(aurocs(y[inn], m.predict_proba(Z[inn])[:, 1][None])[0]); pred[c] = m.predict_proba(Z[val])[:, 1]
    for c in LR_C: one(c)
    while True:
        best = max(sorted(auc), key=lambda c: auc[c]); srt = sorted(auc)
        if best not in (srt[0], srt[-1]) or ext >= 6: break
        one(best * 10 ** 0.5 if best == srt[-1] else best / 10 ** 0.5); ext += 1
    srt = sorted(auc); return {"C": best, "grid_extensions": ext, "at_edge_after_extension": bool(best in (srt[0], srt[-1])), "holdout_auroc": auc[best]}, pred[best]


def table(R):
    n = R["validation"]["participants"]; ev = R["validation"]["events"]; rate = R["validation"]["event_rate"]
    # ---- side-by-side table with the PSYCHE-D values and their sources (pattern of findings, not the same task)
    AG = json.load(open(ROOT / "results/psyche_fl/autogluon_primary/results.json")); BL = json.load(open(ROOT / "results/psyche_fl/early_awareness/baselines/results.json"))
    f = lambda e, lo, hi: f"{e:.3f} ({lo:.3f} to {hi:.3f})"; pa = lambda c, k="auroc": AG["performance"][c]["fedavg"]["selected"][k]; pl = lambda c, k="auroc": BL["performance"]["elevated"]["logistic regression"][c][k]
    padd = {x["comparison"].replace(" against ", " minus "): x["fedavg"] for x in AG["added_input"] if x["input_added"] == "Wearable"}; raw = BL["performance"]["elevated"]["raw PHQ-9 at T"]
    raw = raw.get("Q", raw) if "auroc" not in raw else raw
    L = ["# RQ1 and RQ2: PSYCHE-D v37 and the BCS70 repeat, side by side", "", "The two columns are different prediction tasks. The table compares the pattern of findings, not the size of the scores, and it is not an external validation: no model was transferred.", "",
         "| | PSYCHE-D (v37) | BCS70 (this analysis) | Direction agrees |", "|---|---|---|---|",
         f"| Source | `results/psyche_fl/autogluon_primary/results.json` (FedAvg); `early_awareness/baselines/results.json` (logistic regression, PHQ-9 at T) | `results/bcs70_rq12/results.json` | |",
         "| Questionnaire | PHQ-9, elevated = 10 or higher | Malaise Inventory (9 items), elevated = 4 or higher | |", "| Prediction horizon | 3 months (next assessment) | about 5 years (median 5.0, range 1.67 to 7.83) | |",
         f"| Validation sample | {AG['n_validation']['assessments']} assessments from {AG['n_validation']['participants']} participants | {n} participants, one assessment each | |",
         f"| Events (rate) | {AG['n_validation']['positive']} ({AG['n_validation']['prevalence']:.1%}) | {ev} ({rate:.1%}) | |",
         "| Clients | 5 random simulated groups | 5 random simulated groups | |", "| Wearable inputs | 111 Fitbit step and sleep summaries, 3 months | 15 activPAL summaries, up to 7 days, no sleep | |",
         "| Context inputs | 39 items | 28 items (analogues, not the same items) | |", "| Questionnaire inputs | 4 (score and category at T, previous score) | 1 (Malaise total at 46) | |"]
    above = lambda lo: lo > 0.5; order = lambda g: " > ".join(sorted("WCQ", key=lambda c: -g(c)))
    for met_, lab in (("auroc", "AUROC"), ("auprc", "AUPRC")):
        L.append(f"| **RQ1, FedAvg {lab}** | | | |")
        for c, name in (("W", "W alone"), ("C", "C alone"), ("Q", "Q alone")):
            a = pa(c, met_); b = R["performance"][c]["fedavg"][met_]; agree = ("yes" if above(a["ci"][0]) == above(b["ci95"][0]) else "no") + f" (above chance: {'yes' if above(a['ci'][0]) else 'no'} / {'yes' if above(b['ci95'][0]) else 'no'})" if met_ == "auroc" else "not rated (AUPRC depends on the event rate)"
            L.append(f"| {name} | {f(a['estimate'], *a['ci'])} | {f(b['estimate'], *b['ci95'])} | {agree} |")
        if met_ == "auroc":
            o1, o2 = order(lambda c: pa(c)["estimate"]), order(lambda c: R["performance"][c]["fedavg"]["auroc"]["estimate"]); L.append(f"| Order of the sources | {o1} | {o2} | {'yes' if o1 == o2 else 'no'} |")
    L.append("| **RQ1, pooled logistic regression AUROC** | | | |")
    for c in "WCQ": a = pl(c); b = R["performance"][c]["logistic"]["auroc"]; L.append(f"| {c} alone | {f(a['estimate'], *a['ci95'])} | {f(b['estimate'], *b['ci95'])} | |")
    b = R["benchmark_malaise_total_at_46"]["auroc"]; L.append(f"| Unprocessed questionnaire score, no model | {f(raw['auroc']['estimate'], *raw['auroc']['ci95'])} | {f(b['estimate'], *b['ci95'])} | |")
    for met_, lab in (("auroc", "AUROC"), ("auprc", "AUPRC")):
        L.append(f"| **RQ2, FedAvg, paired change in {lab} after adding W** | | | |")
        for a_, b_ in ADD:
            k = f"{a_} minus {b_}"; a = padd[k][met_]; b = R["wearable_added"][k]["fedavg"][met_]; d = lambda lo, hi: "below zero" if hi < 0 else ("above zero" if lo > 0 else "includes zero")
            agree = ("yes" if (a["ci"][0] > 0) == (b["ci95"][0] > 0) else "no") + f" (interval: {d(*a['ci'])} / {d(*b['ci95'])})"
            L.append(f"| {k} | {f(a['estimate'], *a['ci'])} | {f(b['estimate'], *b['ci95'])} | {agree} |")
    L += ["", "Agreement rule (PROTOCOL.md): RQ1, both or neither interval above 0.5; RQ2, both or neither interval above zero (no gain from adding W).",
          "FedAvg values are means of 5 seeds at the learning rate and round selected in the internal holdout; intervals are from 2,000 bootstrap resamples of participants."]
    (OUT / "COMPARISON.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    if (OUT / "results.json").exists(): print("results exist; the validation participants are not scored again, only the table is rebuilt"); table(json.loads((OUT / "results.json").read_text())); sys.exit()
    D = np.load(PRIV / "data.npz"); y, part = D["y"], D["part"]; y_in, y_va = y[part == 1], y[part == 3]; n_in = len(y_in)
    miss = [tag(c, lr, s) for c in CONFIGS for lr in LR_GRID for s in SEEDS if not (LOGS / f"{tag(c, lr, s)}.json").exists()]; assert not miss, f"{len(miss)} jobs missing"
    inner, failed = {}, []
    for c in CONFIGS:
        for lr in LR_GRID:
            for s in SEEDS:
                z = np.load(RUNS / f"{tag(c, lr, s)}.npz")
                for m in METHODS:
                    P = z[m][..., :n_in].astype(np.float64); shp = P.shape[:-1]; P2 = P.reshape(-1, n_in); v = valid(P2); a = np.where(v, aurocs(y_in, np.nan_to_num(P2)), 0.5).reshape(shp); bad = (~v).reshape(shp)
                    if a.ndim == 2: a = a.mean(1); bad = bad.any(1)
                    first = 1 if m in ("fedavg", "dcfed") else 0
                    if bad[first:].any(): failed.append({"config": c, "method": m, "lr": lr, "seed": s, "steps_failed": int(bad[first:].sum())})
                    inner[c, m, lr, s] = a
    sel = {}
    for c in CONFIGS:
        for m in METHODS:
            first = 1 if m in ("fedavg", "dcfed") else 0; best = {lr: float(np.mean([inner[c, m, lr, s][first:].max() for s in SEEDS])) for lr in LR_GRID}; lr = max(LR_GRID, key=lambda v: best[v])
            sel[c, m] = {"lr": lr, "at_edge_of_grid": lr in (LR_GRID[0], LR_GRID[-1]), "holdout_auroc_by_lr": best, "step_by_seed": {s: int(inner[c, m, lr, s][first:].argmax()) + first for s in SEEDS}}
    # ---- everything above used the holdout only; the validation columns are read from here on
    V = {}
    for c in CONFIGS:
        for m in METHODS:
            V[c, m] = [np.nan_to_num(np.load(RUNS / f"{tag(c, sel[c, m]['lr'], s)}.npz")[m][sel[c, m]["step_by_seed"][s]][..., n_in:].astype(np.float64).reshape(-1, len(y_va)), nan=0.5) for s in SEEDS]
    fit, inn, val = part == 0, part == 1, part == 3; lrsel = {}
    for c, blocks in CONFIGS.items():
        lrsel[c], p = logistic(np.hstack([D[f"X_{b}"] for b in blocks]), y, fit, inn, val); V[c, "logistic"] = [p[None]]
    V["Malaise total at 46", "raw"] = [D["X_Q"][val, 0][None]]
    rng = np.random.default_rng(BOOT_SEED); n = len(y_va); draws = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    def met(Ps, idx=None):
        yy = y_va if idx is None else y_va[idx]; o = np.zeros((len(Ps), 2))
        for i, P in enumerate(Ps):
            Q = P if idx is None else P[:, idx]; o[i] = aurocs(yy, Q).mean(), np.mean([auprc(yy, q) for q in Q])
        return o.mean(0)                                               # mean over seeds (and over client models inside a seed)
    point = {k: met(v) for k, v in V.items()}; boot = {k: np.zeros((N_BOOT, 2)) for k in V}
    for b, idx in enumerate(draws):
        for k, v in V.items(): boot[k][b] = met(v, idx)
    S = lambda k: {mt: {"estimate": float(point[k][j]), "ci95": ci(boot[k][:, j])} for j, mt in enumerate(("auroc", "auprc"))}
    Dd = lambda a, b: {mt: {"estimate": float(point[a][j] - point[b][j]), "ci95": ci(boot[a][:, j] - boot[b][:, j])} for j, mt in enumerate(("auroc", "auprc"))}
    log1 = json.loads((LOGS / f"{tag('W', LR_GRID[0], 1)}.json").read_text())
    R = {"analysis": "BCS70 repeat of RQ1 and RQ2 of PSYCHE-D v37; development evaluation in reused validation participants; not an external validation",
         "outcome": "Malaise total of 4 or higher at the age-51 follow-up, regardless of the total at 46", "clients": "5 random simulated groups of the fitting and holdout participants, per seed",
         "validation": {"participants": int(n), "events": int(y_va.sum()), "event_rate": float(y_va.mean())}, "holdout": {"participants": int(n_in), "events": int(y_in.sum())}, "fitting": {"participants": int(fit.sum()), "events": int(y[fit].sum())},
         "model": log1["model"]["class"], "autogluon": log1["autogluon"], "n_boot": N_BOOT, "seeds": list(SEEDS), "lr_grid": list(LR_GRID), "failed_jobs": failed,
         "selection": {c: {**{m: sel[c, m] for m in METHODS}, "logistic": lrsel[c]} for c in CONFIGS},
         "performance": {c: {m: S((c, m)) for m in METHODS + ("logistic",)} for c in CONFIGS}, "benchmark_malaise_total_at_46": S(("Malaise total at 46", "raw")),
         "wearable_added": {f"{a} minus {b}": {m: Dd((a, m), (b, m)) for m in ("fedavg", "logistic", "pooled")} for a, b in ADD},
         "fedavg_minus_pooled_network": {c: Dd((c, "fedavg"), (c, "pooled")) for c in CONFIGS}, "fedavg_minus_logistic": {c: Dd((c, "fedavg"), (c, "logistic")) for c in CONFIGS},
         "by_product_not_part_of_rq1_rq2": {"fedavg_minus_dcfed": {c: Dd((c, "fedavg"), (c, "dcfed")) for c in CONFIGS}, "note": "DCFed and local training come from the same unchanged job; reference set = 5% of the cohort"}}
    (OUT / "results.json").write_text(json.dumps(R, indent=1)); table(R)
    print("\nselection:", {c: (sel[c, "fedavg"]["lr"], sel[c, "fedavg"]["at_edge_of_grid"], list(sel[c, "fedavg"]["step_by_seed"].values())) for c in CONFIGS}, "failed:", len(failed))
