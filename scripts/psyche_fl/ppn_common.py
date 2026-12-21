"""Per-person federated learning for a newly elevated PHQ-9 score: data, personal-history features, guards.

New study (plan of 2026-12-15, results/psyche_fl/per_person_newly/PROTOCOL.md). It is separate from the five-group
experiment (ea_*.py, agp_*.py) and from the 100-participant pilot (pp_pilot.py); nothing here reads their results.

Cohort     visits with PHQ-9 < 10 at the prediction time T (T = study month 3, 6 or 9)
Outcome    PHQ-9 >= 10 at the next scheduled assessment (month T + 3); never an input
Clients    one simulated client per fitting participant (all of that participant's eligible visits)
Inputs     W  the 111 monthly step and sleep summaries of the release, mean of study months T-2 .. T (as before)
           H  personal-history features: for each of the 27 documented aggregate statistics, the most recent monthly
              value in T-2 .. T minus the mean of the same participant's strictly earlier months (at least 2 of them);
              plus 2 flags (any step deviation defined, any sleep deviation defined). Computed per participant from
              that participant's own months <= T only. Undefined stays missing (NaN), never 0, until scaling.
           Q  PHQ-9 at T and one quarter earlier (secondary input sets only)
Support    for a visit at T: the same participant's earlier eligible visits whose outcome was already observed
           (T_s + 3 <= T). Only these labels may adapt a personalized or local-only model for that visit.

The test participants of the earlier split are removed when the data file is written and are never scored here.
Real-data training or scoring needs results/psyche_fl/per_person_newly/APPROVAL.json (written by the authors).
Research data (PSYCHE-D; REB25-1587_MOD1 handling): participant-level files stay under research_datasets/.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRIV = ROOT / "research_datasets" / "psyche_fl" / "per_person_newly"        # participant-level, git-ignored
OUT = ROOT / "results" / "psyche_fl" / "per_person_newly"                    # aggregates only
APPROVAL = OUT / "APPROVAL.json"
FIT, INNER, REF, VAL = 0, 1, 2, 3
CUTOFF, HORIZON, WINDOW, MONTHS = 10, 3, 3, 9
MIN_EARLIER = 2                                                              # earlier months needed for a deviation
ZERO_IS_MISSING = ("sleep_asleep_weekday_mean", "sleep_asleep_weekend_mean")  # a mean of 0 minutes asleep is "not worn"
CORE = ("steps_awake_mean", "sleep_asleep_weekday_mean", "sleep_asleep_weekend_mean")   # "history available" = all 3 defined
SEEDS = (1, 2, 3, 4, 5)
INPUTS = {"W": ("W",), "W+H": ("W", "H"), "W+Q": ("W", "Q"), "W+H+Q": ("W", "H", "Q")}
PRIMARY_INPUTS = ("W", "W+H")
is_stat = lambda name: not any(k in name for k in ("__score", "__intercept", "__coeff"))


def deviations(M: np.ndarray, T: np.ndarray, zero_missing: np.ndarray) -> tuple:
    """M [rows, MONTHS, signals]: monthly values of the row's own participant (month 1 first). T [rows].
    Returns (deviation [rows, signals], number of earlier months used [rows, signals]).
    Reads months <= T only: most recent available month in T-2 .. T minus the mean of strictly earlier months."""
    n, _, k = M.shape; dev = np.full((n, k), np.nan); used = np.zeros((n, k), int)
    for i in range(n):
        t = int(T[i]); v = M[i, :t].astype(float).copy()                     # months 1 .. T only
        v[:, zero_missing] = np.where(v[:, zero_missing] <= 0, np.nan, v[:, zero_missing])
        lo = max(t - WINDOW, 0)
        for j in range(k):
            w = np.flatnonzero(~np.isnan(v[lo:, j]))
            if not len(w): continue
            r = lo + w[-1]; base = v[:r, j]; base = base[~np.isnan(base)]; used[i, j] = len(base)
            if len(base) >= MIN_EARLIER: dev[i, j] = v[r, j] - base.mean()
    return dev, used


def history_block(M, T, names) -> tuple:
    """The H block (deviations + 2 flags), its column names and the 'history available' mask (all CORE defined)."""
    zm = np.array([n in ZERO_IS_MISSING for n in names]); dev, used = deviations(M, T, zm)
    steps = np.array([n.startswith("steps") for n in names]); ok = ~np.isnan(dev)
    flags = np.c_[ok[:, steps].any(1), ok[:, ~steps].any(1)].astype(float)
    core = np.all([ok[:, names.index(c)] for c in CORE if c in names], axis=0) if any(c in names for c in CORE) else ok.any(1)
    return np.c_[dev, flags], [f"dev_{n}" for n in names] + ["has_step_history", "has_sleep_history"], core, used


def supports(pidx, T, elig) -> list:
    """For every row: indices of the same participant's eligible rows with T_s + HORIZON <= T (outcome already seen)."""
    by = {}
    for i in np.flatnonzero(elig): by.setdefault(int(pidx[i]), []).append(i)
    return [np.array([j for j in by.get(int(pidx[i]), []) if T[j] + HORIZON <= T[i]], int) for i in range(len(T))]


def synthetic(seed: int = 0, n_p: int = 700, effect: float = 1.2) -> dict:
    """Made-up participants with the layout of the real file (no participant data). A rise in the PHQ-9 score is
    preceded by a fall of signal 0 relative to the participant's own level, so the H block carries real signal,
    while the level of signal 0 itself differs between participants for unrelated reasons."""
    rng = np.random.default_rng(seed); k = 111; names = [f"steps_stat{j:02d}" for j in range(12)] + [f"sleep_stat{j:02d}" for j in range(15)] + [f"steps__x{j}__coeff" for j in range(84)]
    names[0], names[12], names[13] = CORE
    trait = rng.normal(size=n_p); level = rng.normal(0, 3, (n_p, 1, k))
    phq = np.zeros((n_p, 5)); shock = rng.normal(size=(n_p, 5)) * 2.5                      # quarters: months 0, 3, 6, 9, 12
    phq[:, 0] = 6 + 3.5 * trait + shock[:, 0]
    for q_ in range(1, 5): phq[:, q_] = 6 + 3.5 * trait + 0.5 * (phq[:, q_ - 1] - 6 - 3.5 * trait) + shock[:, q_]
    phq = np.clip(np.round(phq), 0, 27)
    monthly = level + rng.normal(size=(n_p, MONTHS, k))
    monthly[:, :, [12, 13]] += 400                                                         # minutes asleep are positive (0 means not worn)
    for qi in (2, 3, 4):                                                                   # outcome quarter qi <-> months 3*(qi-1)-2 .. 3*(qi-1)
        t = 3 * (qi - 1); monthly[:, t - 1, 0] -= effect * shock[:, qi]                     # the month of the prediction time T = t
    monthly[rng.random(monthly.shape) < 0.06] = np.nan
    gone = rng.random((n_p, MONTHS)) < 0.08; monthly[gone] = np.nan                         # whole months without wear
    part_p = rng.choice(4, n_p, p=[0.55, 0.15, 0.08, 0.22]).astype(np.int8)
    rows = [(p, t) for p in range(n_p) for t in (3, 6, 9) if rng.random() < 0.8]
    pidx = np.array([r[0] for r in rows], np.int32); T = np.array([r[1] for r in rows], np.int16)
    score_T = phq[pidx, T // 3]; y = (phq[pidx, T // 3 + 1] >= CUTOFF).astype(np.int64)
    prev = np.where(T >= 6, phq[pidx, T // 3 - 1], np.nan)
    Mrow = monthly[pidx]; W = _wmean(Mrow, T)
    stat = [j for j, n in enumerate(names) if is_stat(n)]
    H, hn, core, _ = history_block(Mrow[:, :, stat], T, [names[j] for j in stat])
    return {"y": y, "part": part_p[pidx], "pidx": pidx, "T": T, "X_W": W, "X_H": H, "X_Q": np.c_[score_T, np.digitize(score_T, [5, 10, 15, 20]).astype(float), prev, (~np.isnan(prev)).astype(float)],
            "history": core, "w_names": names, "h_names": hn, "monthly": monthly, "phq": phq, "synthetic": True}


def _wmean(Mrow, T):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); return np.stack([np.nanmean(Mrow[i, T[i] - WINDOW:T[i]], 0) for i in range(len(T))])


def load(synth: bool = False) -> dict:
    if synth: return synthetic()
    f = PRIV / "data.npz"; assert f.exists(), "run `python ppn_prepare.py` first"
    D = dict(np.load(f, allow_pickle=False)); meta = json.loads((OUT / "data_audit.json").read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest() == meta["data_sha256"] and meta["test_participants_in_data_file"] == 0 and set(np.unique(D["part"])) <= {0, 1, 2, 3}
    D["w_names"], D["h_names"], D["synthetic"] = meta["w_names"], meta["h_names"], False
    return D


def eligible(D) -> np.ndarray:
    s = D["X_Q"][:, 0]; assert not np.isnan(s).any(); return s < CUTOFF


def matrix(D, inputs: str) -> np.ndarray: return np.hstack([D[f"X_{b}"] for b in INPUTS[inputs]])


def approved(scope: str) -> dict:
    """Real-data runs: the approval file must exist and name the scope ('benchmark' or 'full')."""
    assert APPROVAL.exists(), f"no approval on file ({APPROVAL}); real-data runs are blocked until the protocol is confirmed"
    a = json.loads(APPROVAL.read_text()); assert scope in a.get("approved_scopes", []), f"scope '{scope}' is not approved"
    assert a.get("protocol_sha256") == hashlib.sha256((OUT / "PROTOCOL.md").read_bytes()).hexdigest(), "the protocol changed after the approval"
    return a


def counts(D) -> dict:
    """Cohort, client and support counts. Labels are counted for the fitting participants and the internal holdout
    only; for the reference and validation participants only visit and coverage counts are given."""
    el = eligible(D); sup = supports(D["pidx"], D["T"], el); out = {}
    for name, code in (("fitting", FIT), ("internal_holdout", INNER), ("reference", REF), ("validation", VAL)):
        m = el & (D["part"] == code); rows = np.flatnonzero(m); p = D["pidx"][m]; n_sup = np.array([len(sup[i]) for i in rows])
        d = {"participants": int(len(np.unique(p))), "visits": int(m.sum()), "visits_by_T": {int(t): int((D["T"][m] == t).sum()) for t in (3, 6, 9)},
             "visits_per_participant": {int(v): int(c) for v, c in zip(*np.unique(np.unique(p, return_counts=True)[1], return_counts=True))},
             "visits_with_history": int(D["history"][m].sum()), "visits_with_any_deviation": int((~np.isnan(D["X_H"][m][:, :-2])).any(1).sum()),
             "visits_with_support": int((n_sup > 0).sum()), "participants_with_a_supported_visit": int(len(np.unique(D["pidx"][rows[n_sup > 0]]))),
             "not_eligible_visits_of_the_partition": int((~el & (D["part"] == code)).sum())}
        if code in (FIT, INNER):
            y = D["y"][m]; per = {}
            for q, yy in zip(p, y): per.setdefault(int(q), []).append(int(yy))
            d.update({"positive_visits": int(y.sum()), "single_class_clients": int(sum(len(set(v)) == 1 for v in per.values())), "clients_with_a_positive_visit": int(sum(max(v) for v in per.values())),
                      "supported_visits_with_single_class_support": int(sum(len(set(D["y"][sup[i]])) == 1 for i in rows[n_sup > 0])),
                      "supported_visits_with_a_positive_support_label": int(sum(D["y"][sup[i]].max() for i in rows[n_sup > 0])), "positive_among_supported_visits": int(D["y"][rows[n_sup > 0]].sum())})
        out[name] = d
    return out
