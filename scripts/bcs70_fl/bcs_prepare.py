"""BCS70 data file for the two experiments of results/bcs70_per_person/PROTOCOL.md (no model, no outcome scored).
Reads the UK Data Service files read-only; writes participant-level data (git-ignored) without the final participants."""
import json, hashlib, numpy as np, pandas as pd, pyreadstat
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; RAW = Path.home() / "dataset"; PRIV = ROOT / "research_datasets" / "bcs70_per_person"; OUT = ROOT / "results" / "bcs70_per_person"
IT46 = [f"B10Q28{x}" for x in "ABCDEFGHI"]; SEED = 20261216; SHARES = (("fit", 0, .45), ("holdout", 1, .15), ("reference", 2, .05), ("validation", 3, .175), ("final", 4, .175))
W15 = ["B10AAWWT", "B10AASITH", "B10AASTDH", "B10AATSTEPH", "B10AASITN", "B10AASTDN", "B10AATSTEPT", "B10AASTUPN", "B10AASITH1", "B10AASITH2", "B10AASITH3", "B10AASTDH1", "B10AASTDH2", "B10AASTDH3", "B10AAMVPAH"]


def R(f, c=None):
    _, m = pyreadstat.read_sav(str(f), metadataonly=True); idc = next(x for x in m.column_names if x.lower() == "bcsid")
    return pyreadstat.read_sav(str(f), usecols=None if c is None else [idc] + c)[0].rename(columns={idc: "BCSID"})


if __name__ == "__main__":
    assert not (PRIV / "data.npz").exists(), "data file exists; it is written once"
    A = R(RAW / "UKDA-8611-spss/spss/spss28/bcs_age46_activpal_avg.sav"); Dd = R(RAW / "UKDA-8611-spss/spss/spss28/bcs_age46_activpal_days.sav", ["B10ATSTEPT"])
    M = R(RAW / "UKDA-8547-spss/spss/spss28/bcs_age46_main.sav", ["BD10MAL"] + IT46); N = R(RAW / "UKDA-9347-spss/spss/spss28/bcs11_age51_main.sav", ["bd11mal"])
    sd = Dd.groupby("BCSID").B10ATSTEPT.agg(lambda v: v.std(ddof=1) if len(v) >= 2 else np.nan).rename("steps_sd")
    X = A.merge(M, on="BCSID").merge(N, on="BCSID").merge(sd, on="BCSID", how="left"); X = X[(X.BD10MAL >= 0) & (X.bd11mal >= 0)].sort_values("BCSID").reset_index(drop=True)
    for c in W15: X.loc[X[c] < 0, c] = np.nan
    y = (X.bd11mal >= 4).to_numpy(int); low = (X.BD10MAL < 4).to_numpy(); rng = np.random.default_rng(SEED); part = np.full(len(X), -1)
    for s in range(4):
        idx = rng.permutation(np.flatnonzero((low.astype(int) * 2 + y) == s)); cut = np.round(np.cumsum([sh for *_, sh in SHARES]) * len(idx)).astype(int); a = 0
        for (_, code, _), b in zip(SHARES, cut): part[idx[a:b]] = code; a = b
    assert (part >= 0).all(); items = X[IT46].to_numpy(float); items = np.where(np.isin(items, (1, 2)), (items == 1).astype(float), np.nan); assert ((np.nansum(items, 1) == X.BD10MAL)[~np.isnan(items).any(1)]).all()
    keep = part != 4; PRIV.mkdir(parents=True, exist_ok=True)
    np.save(PRIV / "final_participant_ids.npy", X.BCSID[~keep].to_numpy(str))
    W5 = np.c_[X.B10AATSTEPT, X.steps_sd, X.B10AASITH, X.B10AASTUPN, X.B10AAMVPAH].astype(float)
    np.savez_compressed(PRIV / "data.npz", y=y[keep], part=part[keep], mal46=X.BD10MAL.to_numpy(float)[keep], items=items[keep], X_W=X[W15].to_numpy(float)[keep], X_W5=W5[keep])
    cnt = lambda m: {"participants": int(m.sum()), "events": int(y[m].sum())}
    audit = {"written_before_any_training": True, "seed": SEED, "base_cohort": cnt(np.ones(len(X), bool)), "final_participants_removed_from_data_file": int((~keep).sum()), "rows_in_data_file": int(keep.sum()),
             "data_sha256": hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest(), "w15": W15, "w5": ["mean daily steps", "SD of daily steps", "mean sitting hours", "mean sit-to-stand transitions", "mean MVPA hours"],
             "experiment_1_newly_elevated": {n: cnt((part == c) & low) for n, c, _ in SHARES if c != 4} | {"reference": {"participants": int(((part == 2) & low).sum()), "events": "not read"}},
             "experiment_2_all_items_answered": {n: cnt((part == c) & ~np.isnan(items).any(1)) for n, c, _ in SHARES if c != 4} | {"reference": {"participants": int(((part == 2) & ~np.isnan(items).any(1)).sum()), "events": "not read"}},
             "excluded_from_experiment_2_for_an_unanswered_item (not final)": int((keep & np.isnan(items).any(1)).sum()),
             "missing_share_w5 (not final)": [round(float(np.isnan(W5[keep][:, j]).mean()), 4) for j in range(5)]}
    (OUT / "split_audit.json").write_text(json.dumps(audit, indent=1)); print(json.dumps(audit, indent=1))
