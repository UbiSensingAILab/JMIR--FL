"""BCS70 data file for the repeat of RQ1 and RQ2 (results/bcs70_rq12/PROTOCOL.md). No model, no outcome scored.
Rebuilds the cohort and partition of bcs_prepare.py, checks them against the existing development file, adds the
context block, and writes arrays in the layout that scripts/psyche_fl/agp_run.py reads. Final participants are absent.
  ../../.venv311/bin/python bcs_rq12_prepare.py
"""
import hashlib, itertools, json, numpy as np, pandas as pd
from pathlib import Path
import bcs_prepare as B

PRIV = B.ROOT / "research_datasets" / "bcs70_rq12"; OUT = B.ROOT / "results" / "bcs70_rq12"; SEEDS = (1, 2, 3, 4, 5); NC = 5
KH = {"asthma": "B10KHPB01", "diabetes": "B10KHPB03", "cancer": "B10KHPB06", "high blood pressure": "B10KHPB10", "heart problems": "B10KHPB11", "migraine": "B10KHPB12", "arthritis": "B10KHPB19"}
RAWC = ["B10CMSEX", "BD10MS", "BD10PARTP", "BD10NUMCH", "BD10TOTOC", "BD10NOHHM", "BD10TENURE", "BD10ECACT", "BD10HNVQ", "B10FINNOW", "B10INCW", "BD10HGHTM", "BD10WGHTK", "BD10BMI", "B10HLTHGN", "B10LOLM",
        *KH.values(), "B10MEDCN", "B10SMOKIG", "B10EXERSE", "B10DRKFQ", "BD10AUDIT"]


def context(X):
    """28 columns; user-missing codes arrive as NaN from the reader. NaN is kept unless the item's routing makes it a 'no'."""
    f = lambda c: X[c].to_numpy(float); isin = lambda c, v: np.where(np.isnan(f(c)), np.nan, np.isin(f(c), v).astype(float))
    C = {"female": isin("B10CMSEX", [2]), "married or civil partner": isin("BD10MS", [2, 5]), "lives with a partner (not reported = no)": (~np.isnan(f("BD10PARTP"))).astype(float),
         "children in household": f("BD10NUMCH"), "own children": f("BD10TOTOC"), "other household members": f("BD10NOHHM"), "home owner": isin("BD10TENURE", [1, 2]), "in paid work": isin("BD10ECACT", [1, 2, 3, 4]),
         "highest qualification level": f("BD10HNVQ"), "managing financially": f("B10FINNOW"), "weekly take home income": f("B10INCW"), "height": f("BD10HGHTM"), "weight": f("BD10WGHTK"), "body mass index": f("BD10BMI"),
         "general state of health": f("B10HLTHGN"), "conditions limit daily activities (not asked = 0)": np.nan_to_num(3 - f("B10LOLM"), nan=0.0)}
    C |= {k: f(v) for k, v in KH.items()}
    C |= {"taking any medicines": isin("B10MEDCN", [1]), "smoking status": f("B10SMOKIG"), "exercise days per week": f("B10EXERSE"), "alcohol frequency": f("B10DRKFQ"), "AUDIT-PC total": f("BD10AUDIT")}
    return pd.DataFrame(C)


if __name__ == "__main__":
    assert not (PRIV / "data.npz").exists(), "data file exists; it is written once"
    RAW = B.RAW; A = B.R(RAW / "UKDA-8611-spss/spss/spss28/bcs_age46_activpal_avg.sav")
    M = B.R(RAW / "UKDA-8547-spss/spss/spss28/bcs_age46_main.sav", ["BD10MAL"] + RAWC); N = B.R(RAW / "UKDA-9347-spss/spss/spss28/bcs11_age51_main.sav", ["bd11mal"])
    X = A.merge(M, on="BCSID").merge(N, on="BCSID"); X = X[(X.BD10MAL >= 0) & (X.bd11mal >= 0)].sort_values("BCSID").reset_index(drop=True)
    for c in B.W15: X.loc[X[c] < 0, c] = np.nan
    final = set(np.load(B.PRIV / "final_participant_ids.npy")); keep = ~X.BCSID.astype(str).isin(final).to_numpy(); assert (~keep).sum() == len(final) == 773
    X = X[keep].reset_index(drop=True); old = np.load(B.PRIV / "data.npz"); y = (X.bd11mal >= 4).to_numpy().astype(np.int64); part = old["part"].astype(np.int8)
    assert len(X) == len(old["y"]) and np.array_equal(y, old["y"]) and np.array_equal(X.BD10MAL.to_numpy(float), old["mal46"]) and np.array_equal(X[B.W15].to_numpy(float), old["X_W"], equal_nan=True), "not the rows of the existing file"
    assert set(np.unique(part)) == {0, 1, 2, 3} and not set(X.BCSID.astype(str)) & final
    Cx = context(X); XW, XC, XQ = X[B.W15].to_numpy(float), Cx.to_numpy(float), X[["BD10MAL"]].to_numpy(float)
    out = {"y": y, "part": part, "pidx": np.arange(len(X), dtype=np.int32), "X_W": XW, "X_C": XC, "X_Q": XQ}; train = np.flatnonzero(part <= 1); clients = {}
    for s in SEEDS:                                                    # partition.assign_clients: seeded permutation of the sorted training participants, 5 equal parts
        g = [np.sort(a) for a in np.array_split(np.random.default_rng(s).permutation(np.sort(train)), NC)]; cl = np.full(len(X), -1, np.int8)
        for i, m in enumerate(g): cl[m] = i
        assert ((cl >= 0) == (part <= 1)).all(); out[f"client_s{s}"] = cl
        clients[str(s)] = [{"client": i + 1, "fitting": int(((cl == i) & (part == 0)).sum()), "fitting_events": int(y[(cl == i) & (part == 0)].sum()), "holdout": int(((cl == i) & (part == 1)).sum()), "holdout_events": int(y[(cl == i) & (part == 1)].sum())} for i in range(NC)]
    PRIV.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True); np.savez_compressed(PRIV / "data.npz", **out)
    names = {"W": B.W15, "C": list(Cx.columns), "Q": ["Malaise total at 46"]}; fit = part == 0
    schema = {b: [{"position": j, "name": n, "missing_share": round(float(np.isnan(out[f"X_{b}"][:, j]).mean()), 4), "distinct_values": int(len(np.unique(out[f"X_{b}"][:, j][~np.isnan(out[f"X_{b}"][:, j])]))),
                   "client_fitting_sets_all_missing": int(sum(np.isnan(out[f"X_{b}"][(out[f"client_s{s}"] == i) & fit, j]).all() for s in SEEDS for i in range(NC)))} for j, n in enumerate(names[b])] for b in "WCQ"}
    assert not any("mal" in n.lower() for n in RAWC) and all(c["client_fitting_sets_all_missing"] == 0 for b in "WCQ" for c in schema[b])
    P = ("fitting", "internal_holdout", "reference", "validation")
    audit = {"written_before_training": True, "test_participants_in_data_file": 0, "final_participants_removed": 773, "participants_in_data_file": int(len(X)), "rows_equal_existing_development_file": True,
             "partitions": {n: {"participants": int((part == k).sum()), "assessments": int((part == k).sum()), "positive": (int(y[part == k].sum()) if k != 2 else "not read"), "prevalence": (float(y[part == k].mean()) if k != 2 else "not read")} for k, n in enumerate(P)},
             "overlap_counts_participants": {f"{a} & {b}": 0 for a, b in itertools.combinations(P, 2)}, "note_overlap": "one row per participant and one partition code per row, so overlap is impossible by construction",
             "n_inputs": {b: len(names[b]) for b in "WCQ"}, "clients_by_seed": clients, "sha256_data_file": hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest()}
    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=1)); (OUT / "feature_schema.json").write_text(json.dumps(schema, indent=1))
    print(json.dumps({k: v for k, v in audit.items() if k != "clients_by_seed"}, indent=1)); print("client 1..5 fitting events, seed 1:", [c["fitting_events"] for c in clients["1"]])
    print({b: [(c["name"], c["missing_share"]) for c in schema[b]] for b in "CQ"})
