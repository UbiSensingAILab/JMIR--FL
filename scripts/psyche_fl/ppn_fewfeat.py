"""Development-only experiment: does a smaller wearable input set change shared FedAvg? (input sets: INPUT_SETS.md)

Same network, budget, seeds, splits and holdout selection rule as ppn_fl.py / ppn_eval.py (shared model, all holdout
visits); only the inputs differ. The data file holds no test participant (asserted by ppn_common.load).
  python ppn_fewfeat.py --check          the loop reproduces a saved 111-input job of the earlier grid
  python ppn_fewfeat.py --train A|B|C    predictions for holdout and validation visits (nothing is scored)
  python ppn_fewfeat.py --evaluate       selection in the holdout, then validation metrics (run after all training)
"""
import json, sys, time
import numpy as np, torch
from sklearn.metrics import average_precision_score
import ppn_common as C, ppn_fl as F
from ppn_eval import auroc, N_BOOT, BOOT_SEED

OUT = C.ROOT / "results" / "psyche_fl" / "per_person_feature_reduction"; PRIV = C.ROOT / "research_datasets" / "psyche_fl" / "per_person_feature_reduction"
B = ["steps_awake_mean", "steps_awake_sum_iqr", "sleep_asleep_weekday_mean", "sleep_main_start_hour_adj_range", "sleep_ratio_asleep_in_bed_weekday_mean"]
DEV = ["dev_steps_awake_mean", "dev_sleep_asleep_weekday_mean"]


def inputs(D, arm):
    w, h = D["w_names"], D["h_names"]; W = D["X_W"]
    if arm == "W111": return W, list(w)
    if arm == "A": n = [x for x in w if C.is_stat(x)]; assert len(n) == 27; return W[:, [w.index(x) for x in n]], n
    Xb = W[:, [w.index(x) for x in B]]
    if arm == "B": return Xb, list(B)
    dev = D["X_H"][:, [h.index(x) for x in DEV]]
    return np.c_[Xb, dev, (~np.isnan(dev)).astype(float)], B + DEV + [f"defined_{x}" for x in DEV]


def scaled(D, X):
    r = C.eligible(D) & (D["part"] == C.REF); mu = np.nanmean(X[r], 0); sd = np.nanstd(X[r], 0)
    mu = np.where(np.isnan(mu), 0.0, mu); sd = np.where(np.isnan(sd) | (sd < 1e-12), 1.0, sd); Z = (X - mu) / sd
    return np.where(np.isnan(Z), 0.0, Z)


def fedavg(D, Z, lr, seed):
    """The shared-model part of ppn_fl.run, line for line (same initial weights, dropout stream and aggregation)."""
    y = D["y"]; el = C.eligible(D); groups = F.clients_of(D); Xc, Yc, Mc = F.stack(Z, y, groups); n = np.array([len(g) for g in groups])
    ev = np.flatnonzero(el & np.isin(D["part"], (C.INNER, C.VAL))); Zev = Z[ev]
    P = F.init(Z.shape[1], seed); drop = torch.Generator().manual_seed(10_000 + seed)
    pred = np.full((F.ROUNDS + 1, len(ev)), np.nan); pred[0] = F.predict(P, Zev)
    for r in range(1, F.ROUNDS + 1):
        P = F.aggregate(F.local_train(P, Xc, Yc, Mc, lr, F.LOCAL_STEPS, drop), n); pred[r] = F.predict(P, Zev)
        if not np.isfinite(pred[r]).all(): pred[r:] = np.nan; break
    return ev, pred, len(groups), F.n_params(P)


def boot(y, pid, preds, pairs):
    rng = np.random.default_rng(BOOT_SEED); u, inv = np.unique(pid, return_inverse=True); rows = [np.flatnonzero(inv == i) for i in range(len(u))]
    def stat(idx):
        yb = y[idx]; return {k: (np.mean([auroc(yb, p[idx]) for p in v]), np.mean([average_precision_score(yb, p[idx]) for p in v]) if yb.sum() else np.nan) for k, v in preds.items()}
    pt = stat(np.arange(len(y))); dr = [stat(np.concatenate([rows[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(N_BOOT)]
    q = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]; out = {"models": {}, "differences": {}}
    for k in preds: out["models"][k] = {m: {"estimate": float(pt[k][j]), "ci95": q([d[k][j] for d in dr])} for j, m in enumerate(("auroc", "auprc"))}
    for a, b in pairs: out["differences"][f"{a} minus {b}"] = {m: {"estimate": float(pt[a][j] - pt[b][j]), "ci95": q([d[a][j] - d[b][j] for d in dr])} for j, m in enumerate(("auroc", "auprc"))}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]; D = C.load(); assert not D["synthetic"] and set(np.unique(D["part"])) <= {0, 1, 2, 3}
    if "--check":
        pass
    if "--check" in a:
        X, _ = inputs(D, "W111"); ev, pred, K, _ = fedavg(D, scaled(D, X), 0.3, 1); z = np.load(C.PRIV / "runs" / "W_lr0.3_s1.npz")
        d = float(np.nanmax(np.abs(pred - z["pred_fedavg"]))); print("clients", K, "max abs difference from the saved job:", d); assert (ev == z["rows"]).all() and d < 1e-9
    elif "--train" in a:
        arm = a[a.index("--train") + 1]; X, names = inputs(D, arm); Z = scaled(D, X); PRIV.mkdir(parents=True, exist_ok=True)
        for lr in F.LR_GRID:
            for s in C.SEEDS:
                f = PRIV / f"{arm}_lr{lr}_s{s}.npz"
                if f.exists(): continue
                t = time.time(); ev, pred, K, npar = fedavg(D, Z, lr, s); np.savez_compressed(f, rows=ev, pred=pred, clients=K, weights=npar, n_inputs=len(names)); print(arm, lr, s, f"{time.time() - t:.0f}s", flush=True)
    elif "--evaluate" in a:
        assert not (OUT / "results.json").exists(), "results exist; the validation visits are scored once"
        y = D["y"]; R = {"arms": {}}; sel = {}; rows = None
        for arm in "ABC":
            runs = {(lr, s): np.load(PRIV / f"{arm}_lr{lr}_s{s}.npz") for lr in F.LR_GRID for s in C.SEEDS}; rows = runs[F.LR_GRID[0], 1]["rows"]; h = D["part"][rows] == C.INNER
            au = lambda p: auroc(y[rows][h], p[h]) if np.isfinite(p[h]).all() else -1.0
            best = {lr: [max(range(1, F.ROUNDS + 1), key=lambda r: (au(runs[lr, s]["pred"][r]), -r)) for s in C.SEEDS] for lr in F.LR_GRID}
            score = {lr: float(np.mean([au(runs[lr, s]["pred"][r]) for s, r in zip(C.SEEDS, best[lr])])) for lr in F.LR_GRID}; lr = max(F.LR_GRID, key=lambda v: score[v])
            sel[arm] = [runs[lr, s]["pred"][r] for s, r in zip(C.SEEDS, best[lr])]; z0 = runs[lr, 1]
            R["arms"][arm] = {"n_inputs": int(z0["n_inputs"]), "inputs": inputs(D, arm)[1], "weights": int(z0["weights"]), "clients": int(z0["clients"]), "lr": lr, "at_edge_of_grid": lr in (F.LR_GRID[0], F.LR_GRID[-1]),
                              "round_by_seed": best[lr], "holdout_auroc": score[lr], "holdout_auroc_by_lr": score}
        v = D["part"][rows] == C.VAL; dev = D["X_H"][rows][:, [D["h_names"].index(x) for x in DEV]]; hist = v & (~np.isnan(dev)).all(1)
        pairs = [("B", "A"), ("C", "A"), ("C", "B")]
        for name, m in (("all_eligible_validation_visits", v), ("history_available_subset", hist), ("history_not_available_subset", v & ~hist)):
            yy = y[rows][m]; pid = D["pidx"][rows][m]
            R[name] = {"visits": int(m.sum()), "participants": int(len(np.unique(pid))), "events": int(yy.sum()), "event_rate": float(yy.mean()),
                       **boot(yy, pid, {k: [p[m] for p in sel[k]] for k in "ABC"}, pairs),
                       "auroc_by_seed": {k: [auroc(yy, p[m]) for p in sel[k]] for k in "ABC"}}
        R["notes"] = {"evaluation": "development only (validation participants, used before in this project); test participants are absent from the data file", "bootstrap": f"{N_BOOT} resamples of whole participants, same draws for all arms",
                      "values": "mean of 5 seeds", "equivalence": "no margin was set; an interval that includes zero does not establish equivalence"}
        (OUT / "results.json").write_text(json.dumps(R, indent=1)); print(json.dumps({k: v for k, v in R.items() if k != "notes"}, indent=1))
