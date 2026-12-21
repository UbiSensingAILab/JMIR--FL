"""Shared pieces of the early-awareness analyses (protocol of 2026-12-13; audit and decision log in
results/psyche_fl/early_awareness/).

Data: the v30 file research_datasets/psyche_fl/autogluon_primary/data.npz. It was written by agp_prepare.py with the
test participants removed, so nothing here can load, score or inspect a test record. `--synthetic` replaces it by
random numbers of a similar layout (no participant data) for smoke tests.

Outcomes
  elevated   PHQ-9 >= 10 at T+3, all assessments
  newly      the same outcome among assessments with PHQ-9 < 10 at T (eligibility; PHQ-9 at T+3 is never an input)
Partitions (code in `part`): 0 fitting, 1 internal holdout, 2 reference (labels hidden), 3 validation.
Research data (PSYCHE-D; REB25-1587_MOD1 handling): participant-level files stay under research_datasets/.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research_datasets" / "psyche_fl" / "autogluon_primary" / "data.npz"
DATA_SHA = "4982885ae68bb8fe10c6e99854328859625c0bd71243acbcc017029bbb0f4e1d"     # data_audit.json of v30
PRIV = ROOT / "research_datasets" / "psyche_fl" / "early_awareness"
OUT = ROOT / "results" / "psyche_fl" / "early_awareness"
CONFIGS = {"W": ("W",), "C": ("C",), "Q": ("Q",), "W+C": ("W", "C"), "W+Q": ("W", "Q"), "C+Q": ("C", "Q"), "W+C+Q": ("W", "C", "Q")}
OUTCOMES = ("elevated", "newly")
SEEDS = (1, 2, 3, 4, 5)
FIT, INNER, REF, VAL = 0, 1, 2, 3
BOOT_SEED, N_BOOT = 20261202, 2000            # the draws of agp_eval.py (same generator, same order)
MARGIN = 0.02                                 # equivalence margin of the protocol
WEARABLE_ADDED = [("W+C", "C"), ("W+Q", "Q"), ("W+C+Q", "C+Q")]


def synthetic(seed: int = 0) -> dict:
    """Random data with the layout of data.npz: 600 made-up participants, 1 to 3 rows each. No participant data."""
    rng = np.random.default_rng(seed); n_p = 600
    reps = rng.integers(1, 4, n_p); pidx = np.repeat(np.arange(n_p), reps).astype(np.int32); n = len(pidx)
    part_p = rng.choice(4, n_p, p=[0.55, 0.15, 0.10, 0.20]).astype(np.int8); part = part_p[pidx]
    trait = rng.normal(size=n_p)[pidx]; score_T = np.clip(np.round(7 + 4 * trait + rng.normal(0, 2.5, n)), 0, 27)
    y = (np.clip(np.round(7 + 4 * trait + rng.normal(0, 3.0, n)), 0, 27) >= 10).astype(np.int64)
    W = rng.normal(size=(n, 111)) + 0.15 * trait[:, None] * (rng.random(111) < 0.2); W[rng.random(W.shape) < 0.05] = np.nan
    C = rng.normal(size=(n, 39)) + 0.3 * trait[:, None] * (rng.random(39) < 0.3); C[:, :6] = (C[:, :6] > 0).astype(float)
    prev = np.clip(np.round(7 + 4 * trait + rng.normal(0, 3.0, n)), 0, 27); miss = rng.random(n) < 0.1; prev[miss] = np.nan
    cat = np.digitize(score_T, [5, 10, 15, 20]).astype(float)
    D = {"y": y, "part": part, "pidx": pidx, "X_W": W, "X_C": C, "X_Q": np.c_[score_T, cat, prev, (~miss).astype(float)]}
    for s in SEEDS:
        cl_p = np.random.default_rng(s).integers(0, 5, n_p).astype(np.int8); cl = cl_p[pidx]; cl[part > 1] = -1; D[f"client_s{s}"] = cl
    return D


def load(synth: bool = False) -> dict:
    if synth: return synthetic()
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == DATA_SHA, "data file differs from the audited v30 file"
    D = dict(np.load(DATA))
    audit = json.loads((ROOT / "results/psyche_fl/autogluon_primary/data_audit.json").read_text())
    assert audit["test_participants_in_data_file"] == 0 and set(np.unique(D["part"])) == {0, 1, 2, 3}
    return D


def eligible(D: dict, outcome: str) -> np.ndarray:
    """Rows of the outcome's cohort. Column 0 of the Q block is the PHQ-9 score at T (never missing; asserted)."""
    assert outcome in OUTCOMES
    s = D["X_Q"][:, 0]; assert not np.isnan(s).any()
    return np.ones(len(s), bool) if outcome == "elevated" else s < 10


def matrix(D: dict, cfg: str): return np.hstack([D[f"X_{b}"] for b in CONFIGS[cfg]])
def names(D: dict, cfg: str): return [f"{b.lower()}{j:03d}" for b in CONFIGS[cfg] for j in range(D[f"X_{b}"].shape[1])]


def counts(D: dict, outcome: str) -> dict:
    e = eligible(D, outcome); out = {}
    for k, nm in enumerate(("fitting", "internal_holdout", "reference", "validation")):
        m = e & (D["part"] == k)
        out[nm] = {"participants": int(len(np.unique(D["pidx"][m]))), "assessments": int(m.sum()), "positive": int(D["y"][m].sum())}
    return out


def aurocs(y, P):
    """AUROC of every row of P (models x assessments)."""
    P = np.atleast_2d(P); n1 = y.sum(); n0 = len(y) - n1
    return (rankdata(P, axis=1)[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, p):
    """Average precision (metrics.auprc of the study, copied so that this module needs no study import)."""
    o = np.argsort(-p, kind="stable"); ys = y[o]; ps = p[o]
    tp = np.cumsum(ys); prec = tp / np.arange(1, len(y) + 1); last = np.r_[ps[1:] != ps[:-1], True]
    return float(np.sum(np.diff(np.r_[0, tp[last]]) * prec[last]) / ys.sum())


def draws(pid: np.ndarray, n_boot: int = N_BOOT) -> list:
    """Row indices of bootstrap draws of whole participants. For the full validation rows this is the generator
    and order of agp_eval.py; for a subset of rows the same call gives that subset's own participant draws."""
    rng = np.random.default_rng(BOOT_SEED); ids = np.unique(pid); rows = [np.flatnonzero(pid == i) for i in ids]
    return [np.concatenate([rows[j] for j in rng.integers(0, len(ids), len(ids))]) for _ in range(n_boot)]


def seed_metrics(y, Ps, idx=None):
    """Ps: list over seeds of (models x rows). Returns seeds x 2 (AUROC, AUPRC), each the mean over the seed's models."""
    yy = y if idx is None else y[idx]; out = np.zeros((len(Ps), 2))
    for i, P in enumerate(Ps):
        Q = np.atleast_2d(P) if idx is None else np.atleast_2d(P)[:, idx]
        out[i, 0] = aurocs(yy, Q).mean(); out[i, 1] = np.mean([auprc(yy, q) for q in Q])
    return out


class Scorer:
    """Point values and bootstrap values of named prediction sets on one set of rows; the same draws for all."""

    def __init__(self, y, pid, n_boot: int = N_BOOT):
        self.y, self.draws, self.point, self.boot = y, draws(pid, n_boot), {}, {}

    def add(self, key, Ps):
        self.point[key] = seed_metrics(self.y, Ps).mean(0)
        self.boot[key] = np.array([seed_metrics(self.y, Ps, i).mean(0) for i in self.draws])

    def value(self, key):
        p, b = self.point[key], self.boot[key]
        return {m: {"estimate": float(p[j]), "ci95": pct(b[:, j], 2.5, 97.5)} for j, m in enumerate(("auroc", "auprc"))}

    def diff(self, a, b, margin: float = MARGIN):
        """a minus b with the protocol's readings: superiority (95% CI excludes 0), equivalence (90% CI within
        +-margin: two one-sided tests at 5%), one-sided improvement (lower limit of the 90% CI above 0)."""
        d, bd = self.point[a] - self.point[b], self.boot[a] - self.boot[b]; out = {}
        for j, m in enumerate(("auroc", "auprc")):
            c95, c90 = pct(bd[:, j], 2.5, 97.5), pct(bd[:, j], 5, 95)
            out[m] = {"estimate": float(d[j]), "ci95": c95, "ci90": c90, "differs_95": bool(c95[0] > 0 or c95[1] < 0)}
            if m == "auroc":
                out[m].update(equivalent_within_margin=bool(c90[0] > -margin and c90[1] < margin), margin=margin, one_sided_improvement=bool(c90[0] > 0))
        return out


def pct(a, lo, hi): return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]
def f3(x): return f"{x:.3f}"
def e3(d, k="ci95"): return f"{d['estimate']:.3f} ({d[k][0]:.3f} to {d[k][1]:.3f})"
def s3(d, k="ci95"): return f"{d['estimate']:+.3f} ({d[k][0]:+.3f} to {d[k][1]:+.3f})"
