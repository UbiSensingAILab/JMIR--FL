"""Shared pieces for the NHANES and HRV and PHQ-9 runs with the original job (selection rule as in agp_eval.py / nh_eval.py)."""
import json, sys, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts" / "psyche_fl"))
from metrics import auprc

BLOCKS = {"W": "W", "C": "C", "Q": "Q", "W+C": "WC", "W+Q": "WQ", "C+Q": "CQ", "W+C+Q": "WCQ"}; LR_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01); SEEDS = (1, 2, 3, 4, 5); LR_C = [10.0 ** k for k in np.arange(-4, 2.01, 0.5)]
tag = lambda c, lr, s: f"{c.replace('+', '')}_lr{lr}_s{s}"
ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def aurocs(y, P):
    n1 = y.sum(); n0 = len(y) - n1; return (rankdata(P, axis=1)[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
def valid(P): return np.isfinite(P).all(-1) & (P.max(-1) > P.min(-1))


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


def select_and_predict(priv, logs, configs):
    """Selection in the holdout rows only (learning rate: highest mean over seeds of the best-round AUROC; round per seed), then the predictions for the scoring rows."""
    D = np.load(priv / "data.npz"); y, part = D["y"], D["part"]; y_in = y[part == 1]; n_in = len(y_in); runs = priv / "runs"
    miss = [tag(c, lr, s) for c in configs for lr in LR_GRID for s in SEEDS if not (logs / f"{tag(c, lr, s)}.json").exists()]; assert not miss, f"{len(miss)} jobs missing in {logs}"
    sel, V, failed = {}, {}, []
    for c in configs:
        inner = {}
        for lr in LR_GRID:
            for s in SEEDS:
                P = np.load(runs / f"{tag(c, lr, s)}.npz")["fedavg"][:, :n_in].astype(np.float64); v = valid(P); inner[lr, s] = np.where(v, aurocs(y_in, np.nan_to_num(P)), 0.5)
                if (~v)[1:].any(): failed.append({"config": c, "lr": lr, "seed": s, "rounds_failed": int((~v)[1:].sum())})
        best = {lr: float(np.mean([inner[lr, s][1:].max() for s in SEEDS])) for lr in LR_GRID}; lr = max(LR_GRID, key=lambda v: best[v])
        sel[c] = {"fedavg": {"lr": lr, "at_edge_of_grid": lr in (LR_GRID[0], LR_GRID[-1]), "holdout_auroc_by_lr": best, "step_by_seed": {s: int(inner[lr, s][1:].argmax()) + 1 for s in SEEDS}}}
        V[c, "fedavg"] = [np.nan_to_num(np.load(runs / f"{tag(c, lr, s)}.npz")["fedavg"][sel[c]["fedavg"]["step_by_seed"][s]][n_in:].astype(np.float64), nan=0.5) for s in SEEDS]
        sel[c]["logistic"], p = logistic(np.hstack([D[f"X_{b}"] for b in BLOCKS[c]]), y, part == 0, part == 1, part == 3); V[c, "logistic"] = [p]
    return D, sel, V, failed


def summarise(yv, V, groups, n_boot, seed, pairs):
    """V[key] = array (models, rows). AUROC and AUPRC = mean over models; CIs from resamples of whole groups (participants)."""
    people = np.unique(groups); rows_of = {p: np.flatnonzero(groups == p) for p in people}; rng = np.random.default_rng(seed); draws = []
    while len(draws) < n_boot:
        idx = np.concatenate([rows_of[p] for p in rng.choice(people, len(people))])
        if 0 < yv[idx].sum() < len(idx): draws.append(idx)
    def met(P, idx=None):
        yy = yv if idx is None else yv[idx]; Q = P if idx is None else P[:, idx]; return np.array([aurocs(yy, Q).mean(), np.mean([auprc(yy, q) for q in Q])])
    point = {k: met(P) for k, P in V.items()}; boot = {k: np.array([met(P, d) for d in draws]) for k, P in V.items()}
    S = lambda k: {mt: {"estimate": float(point[k][j]), "ci95": ci(boot[k][:, j])} for j, mt in enumerate(("auroc", "auprc"))}
    Dd = lambda a, b: {mt: {"estimate": float(point[a][j] - point[b][j]), "ci95": ci(boot[a][:, j] - boot[b][:, j])} for j, mt in enumerate(("auroc", "auprc"))}
    return {k: S(k) for k in V}, {f"{a[0]} minus {b[0]}|{a[1]}": Dd(f"{a[0]}|{a[1]}", f"{b[0]}|{b[1]}") for a, b in pairs}
