"""NHANES data file for the run with the original job (results/nhanes_rq12/PROTOCOL.md). No model, no outcome scored.
  ../../.venv311/bin/python nhanes_prepare.py
"""
import hashlib, json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; PRIV = ROOT / "research_datasets" / "nhanes_rq12"; OUT = ROOT / "results" / "nhanes_rq12"; RAWN = ROOT / "research_datasets" / "old" / "nhanes"
SEED = 20261217; SEEDS = (1, 2, 3, 4, 5); NC = 5; SHARES = (("fitting", 0, .45), ("internal_holdout", 1, .15), ("reference", 2, .05), ("validation", 3, .175), ("final", 4, .175))
WEAR = ["sleep_min", "sedentary_min", "light_min", "brisk_min", "sleep_min_sd", "sedentary_min_sd", "light_min_sd", "brisk_min_sd"]

if __name__ == "__main__":
    assert not (PRIV / "data.npz").exists(), "data file exists; it is written once"
    t = pd.read_csv(ROOT / "research_datasets" / "fl_wearable" / "features.csv", low_memory=False); t = t[t.dataset.str.startswith("NHANES") & t.depressed_now.notna()].sort_values("participant_id").reset_index(drop=True)
    d = pd.concat([pd.read_csv(RAWN / f"DEMO_{k}.csv") for k in "GH"]).set_index("SEQN").reindex(t.participant_id.astype(int)).reset_index(); assert d.RIAGENDR.notna().all()
    na = lambda c, bad: d[c].where(~d[c].isin(bad)); ind = lambda c, vals, bad=(): np.where(na(c, bad).isna(), np.nan, d[c].isin(vals).astype(float))
    C = {"age": t.age.to_numpy(float), "female": (t.sex.astype(str).str.lower().str[0] == "f").astype(float).to_numpy() if t.sex.dtype == object else (d.RIAGENDR == 2).astype(float).to_numpy()}
    C |= {f"race or ethnicity: {n}": (d.RIDRETH3 == v).astype(float).to_numpy() for v, n in ((1, "Mexican American"), (2, "other Hispanic"), (3, "non-Hispanic White"), (4, "non-Hispanic Black"), (6, "non-Hispanic Asian"), (7, "other or multiracial"))}
    C |= {"education level (1 to 5)": na("DMDEDUC2", (7, 9)).to_numpy(float), "married or living with partner": ind("DMDMARTL", (1, 6), (77, 99)), "income to poverty ratio": d.INDFMPIR.to_numpy(float),
          "household size": d.DMDHHSIZ.to_numpy(float), "born in the United States": ind("DMDBORN4", (1,), (77, 99)), "US citizen": ind("DMDCITZN", (1,), (7, 9)), "served in the armed forces": ind("DMQMILIZ", (1,), (7, 9))}
    Cx = pd.DataFrame(C); assert (Cx.female == (d.RIAGENDR == 2).astype(float)).all()
    y_all = t.depressed_now.to_numpy().astype(np.int64); rng = np.random.default_rng(SEED); part_all = np.full(len(t), -1, np.int8)
    for v in (0, 1):
        idx = rng.permutation(np.flatnonzero(y_all == v)); cut = np.round(np.cumsum([sh for *_, sh in SHARES]) * len(idx)).astype(int); a = 0
        for (_, c, _), b in zip(SHARES, cut): part_all[idx[a:b]] = c; a = b
    k = part_all != 4; PRIV.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True); np.save(PRIV / "final_participant_ids.npy", t.participant_id[~k].to_numpy())
    y, part = y_all[k], part_all[k]; out = {"y": y, "part": part, "pidx": np.arange(k.sum(), dtype=np.int32), "X_W": t.loc[k, WEAR].to_numpy(float), "X_C": Cx[k].to_numpy(float)}; train = np.flatnonzero(part <= 1); clients = {}
    for sd in SEEDS:
        g = np.array_split(np.random.default_rng(sd).permutation(np.sort(train)), NC); cl = np.full(len(y), -1, np.int8)
        for i, m in enumerate(g): cl[m] = i
        assert all(0 < y[(cl == i) & (part == q)].sum() < ((cl == i) & (part == q)).sum() for i in range(NC) for q in (0, 1)); out[f"client_s{sd}"] = cl
        clients[str(sd)] = [{"client": i + 1, "fitting": int(((cl == i) & (part == 0)).sum()), "fitting_events": int(y[(cl == i) & (part == 0)].sum()), "holdout": int(((cl == i) & (part == 1)).sum()), "holdout_events": int(y[(cl == i) & (part == 1)].sum())} for i in range(NC)]
    np.savez_compressed(PRIV / "data.npz", **out); sha = hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest(); (PRIV / "data_sha.json").write_text(json.dumps({"sha256": sha}))
    audit = {"written_before_training": True, "seed": SEED, "participants_with_wearable_and_PHQ9": int(len(t)), "events": int(y_all.sum()), "final_participants_removed": int((~k).sum()), "participants_in_data_file": int(k.sum()),
             "partitions": {n: {"participants": int((part == c).sum()), "positive": (int(y[part == c].sum()) if c != 2 else "not read")} for n, c, _ in SHARES[:4]}, "n_inputs": {"W": len(WEAR), "C": Cx.shape[1], "Q": 0},
             "inputs": {"W": WEAR, "C": list(Cx.columns)}, "missing_share": {"W": float(np.isnan(out["X_W"]).mean()), "C": {c: round(float(Cx[c][k].isna().mean()), 4) for c in Cx}}, "clients_seed_1": clients["1"], "sha256_data_file": sha}
    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=1)); print(json.dumps(audit, indent=1))
