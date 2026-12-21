"""Evaluation metrics (plain NumPy, fast enough for the bootstrap)."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_curve


def auroc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, p):
    """Average precision."""
    if y.sum() == 0: return np.nan
    o = np.argsort(-p, kind="stable"); ys = y[o]; ps = p[o]
    tp = np.cumsum(ys); prec = tp / np.arange(1, len(y) + 1)
    last = np.r_[ps[1:] != ps[:-1], True]                         # ties: evaluate at the end of each tied block
    tp_l, prec_l = tp[last], prec[last]
    return float(np.sum(np.diff(np.r_[0, tp_l]) * prec_l) / ys.sum())


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1); out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): out += m.mean() * abs(y[m].mean() - p[m].mean())
    return out


def calibration(y, p):
    """Slope and intercept of the logistic regression of the outcome on the logit of the prediction
    (Newton steps with step halving, so the fit cannot diverge)."""
    q = np.clip(p, 1e-6, 1 - 1e-6); x = np.log(q / (1 - q))
    A = np.c_[np.ones_like(x), x]; b = np.array([0.0, 1.0])

    def nll(b):
        z = A @ b
        return float(np.sum(np.logaddexp(0, z) - y * z))
    cur = nll(b)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30))); w = mu * (1 - mu) + 1e-9
        try:
            step = np.linalg.solve(A.T @ (A * w[:, None]) + 1e-8 * np.eye(2), A.T @ (y - mu))
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        t = 1.0
        while t > 1e-4 and nll(b + t * step) > cur: t /= 2
        if t <= 1e-4: break
        b = b + t * step; new = nll(b)
        if cur - new < 1e-9: break
        cur = new
    return float(b[1]), float(b[0])


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def all_metrics(y, p, thr):
    pred = p >= thr
    tp = float((pred & (y == 1)).sum()); fp = float((pred & (y == 0)).sum())
    fn = float((~pred & (y == 1)).sum()); tn = float((~pred & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan; spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    sl, ic = calibration(y, p)
    return {"auroc": auroc(y, p), "auprc": auprc(y, p), "brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p),
            "calibration_slope": sl, "calibration_intercept": ic,
            "accuracy": (tp + tn) / len(y), "balanced_accuracy": (sens + spec) / 2, "precision": prec,
            "sensitivity": sens, "specificity": spec,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def ci(a):
    a = np.asarray(a, float); a = a[~np.isnan(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]
