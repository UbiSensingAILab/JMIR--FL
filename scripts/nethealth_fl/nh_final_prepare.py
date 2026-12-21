"""NetHealth final evaluation, data file (PROTOCOL.md, Amendment 1). No model, no outcome scored.
Rebuilds every row with the functions of nh_prepare.py, checks that the non-final rows equal the existing data file
exactly, and writes a second file in which the final rows have the scoring code 3 and the validation rows the unused code 5.
  ../../.venv311/bin/python nh_final_prepare.py
"""
import hashlib, json, numpy as np, pandas as pd
import nh_prepare as N

PRIV = N.PRIV / "final"

if __name__ == "__main__":
    assert not (PRIV / "data.npz").exists(), "data file exists; it is written once"
    s = pd.read_csv(N.RAW / "BasicSurvey.csv", low_memory=False); s = s[s.StudyStatus == "In Study"].reset_index(drop=True)
    act = pd.read_csv(N.RAW / "FitbitActivity.csv", parse_dates=["datadate"]); act = act[act.complypercent >= N.WEAR]
    sl = pd.read_csv(N.RAW / "FitbitSleep.csv"); sl["dataDate"] = pd.to_datetime(sl.dataDate, errors="coerce"); sl = sl.dropna(subset=["dataDate"])
    hrs = lambda c: pd.to_timedelta(sl[c], errors="coerce").dt.total_seconds() / 3600
    sl["bed_h"] = (hrs("timetobed") - 18) % 24; sl["up_h"] = hrs("timeoutofbed")
    tot = sl.groupby(["egoid", "dataDate"]).agg(asleep=("minsasleep", "sum"), awake=("minsawake", "sum")).reset_index()
    main = sl.sort_values("minsasleep", ascending=False).drop_duplicates(["egoid", "dataDate"])[["egoid", "dataDate", "bedtimedur", "Efficiency", "bed_h", "up_h"]]
    slp = tot.merge(main, on=["egoid", "dataDate"]); R = []
    for t, n in N.PAIRS:
        a, b = pd.to_numeric(s[f"CESDOverall_{t}"], errors="coerce"), pd.to_numeric(s[f"CESDOverall_{n}"], errors="coerce"); p = pd.to_numeric(s[f"CESDOverall_{N.PREV[t]}"], errors="coerce")
        ok = a.notna() & b.notna(); dT = N.sdate(s[f"EndDate_{t}"])
        R.append(pd.DataFrame({"egoid": s.egoid[ok], "T_wave": t, "T_date": dT.fillna(dT.min())[ok], "cesd_T": a[ok], "cesd_next": b[ok], "cesd_prev": p[ok]}))
    rows = pd.concat(R).sort_values(["egoid", "T_wave"]).reset_index(drop=True); XW, _, good = N.wearable(rows, act, slp); keep = good >= N.MIN_DAYS
    rows = rows[keep].reset_index(drop=True); XW = XW[keep]; y = (rows.cesd_next >= N.CUT).to_numpy().astype(np.int64); XC = N.context(s, rows).to_numpy(float)
    XQ = np.c_[rows.cesd_T, (rows.cesd_T >= N.CUT).astype(float), rows.cesd_prev.fillna(0), rows.cesd_prev.notna().astype(float)].astype(float)
    final_ids = set(np.load(N.PRIV / "final_participant_ids.npy").tolist()); fin = rows.egoid.isin(final_ids).to_numpy(); old = np.load(N.PRIV / "data.npz"); k = ~fin
    assert k.sum() == len(old["y"]) == 518 and np.array_equal(y[k], old["y"]) and all(np.array_equal(X[k], old[f"X_{b}"], equal_nan=True) for b, X in (("W", XW), ("C", XC), ("Q", XQ))), "rebuilt rows differ from the data file"
    order = np.r_[np.flatnonzero(k), np.flatnonzero(fin)]; nf = int(fin.sum()); part = np.r_[np.where(old["part"] == 3, 5, old["part"]), np.full(nf, 3)].astype(np.int8)   # old rows first, in the old order
    out = {"y": y[order], "part": part, "pidx": np.unique(rows.egoid.to_numpy()[order], return_inverse=True)[1].astype(np.int32), "X_W": XW[order], "X_C": XC[order], "X_Q": XQ[order]}
    for sd in N.SEEDS: out[f"client_s{sd}"] = np.r_[old[f"client_s{sd}"], np.full(nf, -1)].astype(np.int8)
    assert not set(out["pidx"][part == 3]) & set(out["pidx"][part != 3])
    PRIV.mkdir(parents=True, exist_ok=True); np.savez_compressed(PRIV / "data.npz", **out)
    audit = {"written_before_final_scoring": True, "rebuilt_non_final_rows_equal_data_file": True, "final_participants": int(rows.egoid[fin].nunique()), "final_assessments": nf, "final_events": "not read here",
             "rows": int(len(part)), "training_rows_unchanged": True, "sha256_data_file": hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest()}
    (N.OUT / "final_data_audit.json").write_text(json.dumps(audit, indent=1)); print(json.dumps(audit, indent=1))
