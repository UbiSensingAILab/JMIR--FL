"""NetHealth data file for the repeat of RQ1 and RQ2 (results/nethealth_rq12/PROTOCOL.md). No model, no outcome scored.
Reads the public NetHealth files read-only (~/dataset/nethealth), builds one row per (participant, CES-D wave T) with
the CES-D at the next CES-D wave as the outcome, splits whole participants, removes the final participants, and writes
arrays in the layout that scripts/psyche_fl/agp_run.py reads. Participant-level output stays under research_datasets/.
  ../../.venv311/bin/python -I nh_prepare.py
"""
import hashlib, itertools, json, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; RAW = Path.home() / "dataset" / "nethealth"
PRIV = ROOT / "research_datasets" / "nethealth_rq12"; OUT = ROOT / "results" / "nethealth_rq12"
SEED = 20261217; SEEDS = (1, 2, 3, 4, 5); NC = 5; CUT = 16; PAIRS = ((2, 4), (4, 6), (6, 8)); PREV = {2: 1, 4: 2, 6: 4}
WINDOW, BLOCK, MIN_DAYS, WEAR = 90, 30, 14, 80
SHARES = (("fitting", 0, .45), ("internal_holdout", 1, .15), ("reference", 2, .05), ("validation", 3, .175), ("final", 4, .175))
FREQ = {"Not at all": 0, "0": 0, "Less than 1-2 times a month": 1, "1-2 times a month": 2, "1-2 times a week": 3, "Three times a week or more": 4}
TIME = {"Do not do": 0, "15 minutes or less": 1, "16-30 minutes": 2, "31 minutes an hour": 3, "31 minutes - an hour": 3, "1-2 hours": 4, "2-3 hours": 5, "3-4 hours": 6, "more than 4 hours": 7}
INCOME = {"less than $25,000": 1, "$25,000 - $49,999": 2, "$50,000 - $74,999": 3, "$75,000 - $99,999": 4, "$100,000 - $149,999": 5, "$150,000 - $199,999": 6, "$200,000 - $249,999": 7, "$250,000 or more": 8}
EDUC = {"Did not graduate from high school": 1, "High school graduate": 2, "Postsecondary school  or some college": 3, "College/Univeristy degree": 4, "Graduate or professional degree": 5}
HEALTH = {"Poor": 1, "Fair": 2, "Good": 3, "Excellent": 4}; YN = {"no": 0, "yes": 1, "No": 0, "Yes": 1}
ACT = ["steps", "sedentaryminutes", "lightlyactiveminutes", "fairlyactiveminutes", "veryactiveminutes", "meanrate"]
UNMAPPED = {}


def sdate(x):
    """Survey dates are Stata text such as 04aug2015 22:54:08."""
    return pd.to_datetime(x.astype(str).str.strip().str.slice(0, 9), format="%d%b%Y", errors="coerce")


def code(v, m, name):
    o = v.map(m); bad = sorted(set(v[v.notna() & o.isna()].astype(str)))
    if bad: UNMAPPED[name] = bad
    return o.to_numpy(float)


def context(s, rows):
    """29 columns: 13 fixed items from the entry survey, 16 items answered at wave T. No mental-health, well-being, personality or sleep item."""
    b = s.set_index("egoid").loc[rows.egoid].reset_index(); race = b.race_1
    C = {"female": (b.gender_1 == "Female").astype(float).where(b.gender_1.notna()).to_numpy(), "parental income (1 to 8)": code(b.parentincome_1, INCOME, "parentincome"),
         "mother's education (1 to 5)": code(b.momeduc_1, EDUC, "momeduc"), "father's education (1 to 5)": code(b.dadeduc_1, EDUC, "dadeduc"),
         "parents living together": (b.parentstatus_1 == "Living together").astype(float).where(b.parentstatus_1.notna()).to_numpy(), "number of siblings": b.numsib_1.to_numpy(float)}
    C |= {f"race: {k}": (race == k).astype(float).where(race.notna()).to_numpy() for k in ("White", "Latino/a", "Asian-American", "African-American", "Foreign Student")}
    C |= {"English is first language": code(b.english_1, YN, "english"), "US citizen": (b.citizenship_1 == "U.S. citizen").astype(float).where(b.citizenship_1.notna()).to_numpy()}
    at = lambda stem: pd.Series([b.at[i, f"{stem}_{t}"] for i, t in enumerate(rows.T_wave)])
    for stem, lab in (("usetobacco", "tobacco"), ("usebeer", "beer"), ("usewine", "wine or liquor"), ("usedrugs", "recreational drugs"), ("usecaffine", "caffeine"), ("clubsports", "club or intramural sports"),
                      ("exercisealone", "exercise alone"), ("exerciseothers", "exercise with others"), ("volunteer", "volunteering")):
        C[f"{lab}, frequency (0 to 4) at T"] = code(at(stem), FREQ, stem)
    C |= {"self-rated health (1 to 4) at T": code(at("Health"), HEALTH, "Health"), "weight at T": pd.to_numeric(at("Weight"), errors="coerce").to_numpy(float), "dieting at T": code(at("Dieting"), YN, "Dieting"),
          "major life event since last survey, at T": code(at("majorevent"), YN, "majorevent"), "student athlete at T": code(at("studentathlete"), YN, "studentathlete"),
          "homework time per day (0 to 7) at T": code(at("homework"), TIME, "homework"), "television time per day (0 to 7) at T": code(at("tv"), TIME, "tv")}
    return pd.DataFrame(C)


def wearable(rows, act, slp):
    """51 columns: 17 summaries for each of three 30-day blocks before the survey date of wave T (block 1 = the most recent)."""
    names = [f"{n}, days {k * BLOCK + 1} to {(k + 1) * BLOCK} before T" for k in range(3) for n in
             ["days with wear of 80% or more", "steps, mean", "steps, SD", "sedentary minutes, mean", "lightly active minutes, mean", "fairly active minutes, mean", "very active minutes, mean", "heart rate, mean",
              "nights with a sleep record", "minutes asleep per night, mean", "minutes asleep per night, SD", "time in bed of the main sleep, mean", "sleep efficiency of the main sleep, mean", "minutes awake per night, mean",
              "bedtime of the main sleep, mean (hours after 18:00)", "bedtime of the main sleep, SD", "time out of bed of the main sleep, mean (hours after 00:00)"]]
    A = {e: g for e, g in act.groupby("egoid")}; S_ = {e: g for e, g in slp.groupby("egoid")}; X = np.full((len(rows), len(names)), np.nan); good = np.zeros(len(rows), int)
    for i, (e, d) in enumerate(zip(rows.egoid, rows.T_date)):
        a = A.get(e); s = S_.get(e); f = []
        for k in range(3):
            lo, hi = k * BLOCK + 1, (k + 1) * BLOCK; v = [0.0] + [np.nan] * 7; w = [0.0] + [np.nan] * 8
            if a is not None:
                g = a[((d - a.datadate).dt.days).between(lo, hi)]
                if len(g): v = [float(len(g)), g.steps.mean(), g.steps.std(ddof=1) if len(g) > 1 else np.nan, *[g[c].mean() for c in ACT[1:]]]; good[i] += len(g)
            if s is not None:
                g = s[((d - s.dataDate).dt.days).between(lo, hi)]
                if len(g): w = [float(len(g)), g.asleep.mean(), g.asleep.std(ddof=1) if len(g) > 1 else np.nan, g.bedtimedur.mean(), g.Efficiency.mean(), g.awake.mean(), g.bed_h.mean(), g.bed_h.std(ddof=1) if len(g) > 1 else np.nan, g.up_h.mean()]
            f += v + w
        X[i] = f
    return X, names, good


if __name__ == "__main__":
    assert not (PRIV / "data.npz").exists(), "data file exists; it is written once"
    s = pd.read_csv(RAW / "BasicSurvey.csv", low_memory=False); s = s[s.StudyStatus == "In Study"].reset_index(drop=True); assert s.egoid.is_unique
    act = pd.read_csv(RAW / "FitbitActivity.csv", parse_dates=["datadate"]); n_days_all = len(act); act = act[act.complypercent >= WEAR]
    sl = pd.read_csv(RAW / "FitbitSleep.csv"); sl["dataDate"] = pd.to_datetime(sl.dataDate, errors="coerce"); sl = sl.dropna(subset=["dataDate"])
    hrs = lambda c: pd.to_timedelta(sl[c], errors="coerce").dt.total_seconds() / 3600
    sl["bed_h"] = (hrs("timetobed") - 18) % 24; sl["up_h"] = hrs("timeoutofbed")
    tot = sl.groupby(["egoid", "dataDate"]).agg(asleep=("minsasleep", "sum"), awake=("minsawake", "sum")).reset_index()
    main = sl.sort_values("minsasleep", ascending=False).drop_duplicates(["egoid", "dataDate"])[["egoid", "dataDate", "bedtimedur", "Efficiency", "bed_h", "up_h"]]
    slp = tot.merge(main, on=["egoid", "dataDate"])
    R = []; flow = {}
    for t, n in PAIRS:
        a, b = pd.to_numeric(s[f"CESDOverall_{t}"], errors="coerce"), pd.to_numeric(s[f"CESDOverall_{n}"], errors="coerce"); p = pd.to_numeric(s[f"CESDOverall_{PREV[t]}"], errors="coerce")
        ok = a.notna() & b.notna(); dT, dN = sdate(s[f"EndDate_{t}"]), sdate(s[f"EndDate_{n}"])
        flow[f"wave {t} to wave {n}"] = {"CES-D at T": int(a.notna().sum()), "CES-D at T and at the next CES-D wave": int(ok.sum()), "of these, survey date of T missing in the file (earliest date of the wave used)": int((ok & dT.isna()).sum()),
                                         "earliest and latest recorded survey date of T": [str(dT.min().date()), str(dT.max().date())]}
        assert (dT.max() - dT.min()).days <= 31 or not (ok & dT.isna()).any(), "a missing date is replaced only when the wave was collected within one month"
        R.append(pd.DataFrame({"egoid": s.egoid[ok], "T_wave": t, "T_date": dT.fillna(dT.min())[ok], "date_imputed": dT.isna()[ok], "next_date": dN.fillna(dN.median())[ok], "cesd_T": a[ok], "cesd_next": b[ok], "cesd_prev": p[ok]}))
    rows = pd.concat(R).sort_values(["egoid", "T_wave"]).reset_index(drop=True)
    XW, wnames, good = wearable(rows, act, slp); keep = good >= MIN_DAYS
    for (t, n) in PAIRS: flow[f"wave {t} to wave {n}"][f"and {MIN_DAYS} or more good wear days in the {WINDOW} days before T"] = int((keep & (rows.T_wave == t).to_numpy()).sum())
    rows = rows[keep].reset_index(drop=True); XW = XW[keep]
    y = (rows.cesd_next >= CUT).to_numpy().astype(np.int64); gap = (rows.next_date - rows.T_date).dt.days
    Cx = context(s, rows); XC = Cx.to_numpy(float)
    XQ = np.c_[rows.cesd_T, (rows.cesd_T >= CUT).astype(float), rows.cesd_prev.fillna(0), rows.cesd_prev.notna().astype(float)].astype(float)
    qnames = ["CES-D total at T", "CES-D of 16 or higher at T", "previous CES-D total (0 if none)", "previous CES-D total exists"]
    # ---- whole participants to partitions, stratified by 'any elevated outcome'
    ever = rows.assign(y=y).groupby("egoid").y.max(); rng = np.random.default_rng(SEED); pcode = {}
    for v in (0, 1):
        ids = rng.permutation(np.sort(ever.index[ever == v].to_numpy())); cut = np.round(np.cumsum([sh for *_, sh in SHARES]) * len(ids)).astype(int); a = 0
        for (_, c, _), b in zip(SHARES, cut): pcode |= {int(e): c for e in ids[a:b]}; a = b
    part_all = rows.egoid.map(pcode).to_numpy(np.int8); fin = part_all == 4; PRIV.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    np.save(PRIV / "final_participant_ids.npy", np.unique(rows.egoid[fin].to_numpy()))
    k = ~fin; rows_k = rows[k].reset_index(drop=True); y, part, XW, XC, XQ, gap = y[k], part_all[k], XW[k], XC[k], XQ[k], gap[k].to_numpy()
    pid = rows_k.egoid.to_numpy(); pidx = np.unique(pid, return_inverse=True)[1].astype(np.int32)
    out = {"y": y, "part": part, "pidx": pidx, "T_wave": rows_k.T_wave.to_numpy(np.int8), "X_W": XW, "X_C": XC, "X_Q": XQ}; train = np.unique(pid[part <= 1]); clients = {}; redraws = {}
    for sd in SEEDS:                                                   # partition.assign_clients: seeded permutation of the sorted training participants, 5 equal parts
        gen = np.random.default_rng(sd); draws = 0
        while True:                                                    # redrawn from the same generator until every group has both classes in its fitting and in its holdout rows (the job needs this)
            g = [np.sort(a) for a in np.array_split(gen.permutation(np.sort(train)), NC)]; cl = np.full(len(y), -1, np.int8); draws += 1
            for i, m in enumerate(g): cl[np.isin(pid, m)] = i
            if all(0 < y[(cl == i) & (part == q)].sum() < ((cl == i) & (part == q)).sum() for i in range(NC) for q in (0, 1)): break
        assert ((cl >= 0) == (part <= 1)).all(); out[f"client_s{sd}"] = cl; redraws[str(sd)] = draws - 1
        clients[str(sd)] = [{"client": i + 1, "fitting_participants": int(len(np.unique(pid[(cl == i) & (part == 0)]))), "fitting_assessments": int(((cl == i) & (part == 0)).sum()), "fitting_events": int(y[(cl == i) & (part == 0)].sum()),
                             "holdout_assessments": int(((cl == i) & (part == 1)).sum()), "holdout_events": int(y[(cl == i) & (part == 1)].sum())} for i in range(NC)]
    np.savez_compressed(PRIV / "data.npz", **out); rows_k.assign(part=part).to_csv(PRIV / "rows_private.csv", index=False)
    names = {"W": wnames, "C": list(Cx.columns), "Q": qnames}; fit = part == 0
    schema = {b: [{"position": j, "name": n, "missing_share": round(float(np.isnan(out[f"X_{b}"][:, j]).mean()), 4), "distinct_values": int(len(np.unique(out[f"X_{b}"][:, j][~np.isnan(out[f"X_{b}"][:, j])]))),
                   "client_fitting_sets_all_missing": int(sum(np.isnan(out[f"X_{b}"][(out[f"client_s{sd}"] == i) & fit, j]).all() for sd in SEEDS for i in range(NC)))} for j, n in enumerate(names[b])] for b in "WCQ"}
    P = [n for n, *_ in SHARES[:4]]; sets = {n: set(pid[part == c]) for n, c, _ in SHARES[:4]}
    audit = {"written_before_training": True, "seed": SEED, "source": "public NetHealth files, downloaded 2026-12-17 from sites.nd.edu/nethealth", "enrolled_participants": int(len(s)), "activity_days_all": int(n_days_all),
             "activity_days_with_wear_80_or_more": int(len(act)), "flow_by_wave_pair": flow, "rows_before_split": int(len(rows)), "participants_before_split": int(rows.egoid.nunique()),
             "test_participants_in_data_file": 0, "final_participants_removed": int(rows.egoid[fin].nunique()), "final_assessments_removed": int(fin.sum()), "rows_in_data_file": int(len(y)), "participants_in_data_file": int(len(np.unique(pid))),
             "partitions": {n: {"participants": int(len(sets[n])), "assessments": int((part == c).sum()), "positive": (int(y[part == c].sum()) if c != 2 else "not read"), "prevalence": (round(float(y[part == c].mean()), 4) if c != 2 else "not read")} for n, c, _ in SHARES[:4]},
             "overlap_counts_participants": {f"{a} & {b}": len(sets[a] & sets[b]) for a, b in itertools.combinations(P, 2)}, "assessments_per_participant": {str(a): int(b) for a, b in pd.Series(pid).value_counts().value_counts().sort_index().items()},
             "rows_by_T_wave (not final, not reference)": {str(t): {"assessments": int(((rows_k.T_wave == t) & (part != 2)).sum()), "positive": int(y[(rows_k.T_wave == t).to_numpy() & (part != 2)].sum())} for t, _ in PAIRS},
             "days_from_T_to_outcome": {"median": float(np.median(gap)), "min": int(gap.min()), "max": int(gap.max())}, "n_inputs": {b: len(names[b]) for b in "WCQ"}, "unmapped_answer_texts_set_to_missing": UNMAPPED,
             "client_assignment_redraws_by_seed": redraws, "clients_by_seed": clients, "sha256_data_file": hashlib.sha256((PRIV / "data.npz").read_bytes()).hexdigest()}
    assert all(v == 0 for v in audit["overlap_counts_participants"].values()) and not set(pid) & set(np.load(PRIV / "final_participant_ids.npy"))
    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=1)); (OUT / "feature_schema.json").write_text(json.dumps(schema, indent=1))
    print(json.dumps({k: v for k, v in audit.items() if k != "clients_by_seed"}, indent=1)); print("seed 1 clients:", clients["1"])
    print("all-missing in a client fitting set:", [(b, c["name"], c["client_fitting_sets_all_missing"]) for b in "WCQ" for c in schema[b] if c["client_fitting_sets_all_missing"]])
    print("missing share > 0.2:", [(c["name"], c["missing_share"]) for b in "WCQ" for c in schema[b] if c["missing_share"] > 0.2])
