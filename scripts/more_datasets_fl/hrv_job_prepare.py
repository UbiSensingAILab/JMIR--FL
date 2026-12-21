"""HRV and PHQ-9 data set: data files for the original job inside 5-fold cross-validation (results/hrv_phq9_rq12/PROTOCOL.md, Amendment 1). No model.
  ../../.venv-autogluon/bin/python hrv_job_prepare.py
"""
import hashlib, json, sys, numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts" / "hrv_phq9_fl"))
import hp_rq12 as H

PRIV = ROOT / "research_datasets" / "hrv_phq9_job"; OUT = ROOT / "results" / "hrv_phq9_rq12" / "original_job"; SEEDS = (1, 2, 3, 4, 5); NC = 5

def robust_w():
    """Number of windows; median and interquartile range over the windows of days 0 to 13 (PROTOCOL.md, deviation 3). Same window selection as hp_rq12.load."""
    import pandas as pd
    s = pd.read_csv(H.RAW / "survey.csv").sort_values("deviceId").reset_index(drop=True); h = pd.read_csv(H.RAW / "sensor_hrv_filtered.csv", usecols=["deviceId", "ts_start"] + H.SIG)
    h = h[(h.ts_start - h.groupby("deviceId").ts_start.transform("median")).abs() <= 60 * 86400e3]; h = h[h.ts_start - h.groupby("deviceId").ts_start.transform("min") < 14 * 86400e3]; g = h.groupby("deviceId")
    W = pd.concat([g.size().rename("windows"), g[H.SIG].median().add_suffix(", median"), (g[H.SIG].quantile(0.75) - g[H.SIG].quantile(0.25)).add_suffix(", IQR")], axis=1).reindex(s.deviceId)
    return W.to_numpy(float)


if __name__ == "__main__":
    assert not PRIV.exists(), "data files exist; they are written once"
    B, y, names = H.load(); B["W"] = robust_w(); assert np.nanmax(np.abs(B["W"])) < 1e12
    n = len(y); audit = {"participants": int(n), "events": int(y.sum()), "folds": {}}; OUT.mkdir(parents=True, exist_ok=True)
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(y, y), 1):
        rng = np.random.default_rng(1000 + k); part = np.full(n, -1, np.int8); part[te] = 3; tr = rng.permutation(tr)
        ev, ne = tr[y[tr] == 1], tr[y[tr] == 0]; hold = np.r_[ev[:NC], ne[:NC]]; rest = np.r_[ev[NC:], ne[NC:]]; rest = rng.permutation(rest)
        ref = np.r_[rest[y[rest] == 0][:2], rest[y[rest] == 1][:1]]; fit = np.setdiff1d(rest, ref); part[hold] = 1; part[ref] = 2; part[fit] = 0; assert (part >= 0).all()
        out = {"y": y, "part": part, "pidx": np.arange(n, dtype=np.int32), "X_W": B["W"], "X_C": B["C"], "X_Q": B["Q"]}
        for sd in SEEDS:
            g = np.random.default_rng(sd * 100 + k); cl = np.full(n, -1, np.int8)
            for q in (0, 1):
                for v in (1, 0):
                    idx = g.permutation(np.flatnonzero((part == q) & (y == v))); start = g.integers(NC) if q == 0 and v == 0 else 0
                    for j, i in enumerate(idx): cl[i] = (j + start) % NC
            assert ((cl >= 0) == (part <= 1)).all() and all(0 < y[(cl == i) & (part == q)].sum() < ((cl == i) & (part == q)).sum() for i in range(NC) for q in (0, 1)); out[f"client_s{sd}"] = cl
        d = PRIV / f"fold{k}"; d.mkdir(parents=True); np.savez_compressed(d / "data.npz", **out); sha = hashlib.sha256((d / "data.npz").read_bytes()).hexdigest(); (d / "data_sha.json").write_text(json.dumps({"sha256": sha}))
        audit["folds"][str(k)] = {"test": int((part == 3).sum()), "test_events": int(y[part == 3].sum()), "fitting": int((part == 0).sum()), "fitting_events": int(y[part == 0].sum()), "holdout": int((part == 1).sum()), "reference": int((part == 2).sum()),
                                  "fitting_participants_per_group_seed_1": [int(((out["client_s1"] == i) & (part == 0)).sum()) for i in range(NC)], "sha256": sha}
    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=1)); print(json.dumps(audit, indent=1))
