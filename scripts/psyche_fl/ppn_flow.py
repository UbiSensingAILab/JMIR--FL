"""Participant flow and characteristics of the eligible participants for the per-person study (descriptive only).

No model is trained, no prediction is read and nothing is scored. Reads the released participant-month table, the cached
cohort with its fixed split, and the development data file (for the fitting / internal holdout / reference / validation
codes). For the test participants only enrollment items, the PHQ-9 score at T and counts are tabulated.
Writes aggregates only: results/psyche_fl/manuscript_v43/flow_and_characteristics.json
Research data (PSYCHE-D; REB25-1587_MOD1 handling): participant-level values stay in memory and are not written.
Usage (from scripts/psyche_fl):  python ppn_flow.py
"""
from __future__ import annotations
import json, numpy as np, pandas as pd
import ppn_common as C
from config import S
from data_loading import load_table, column_groups
from run_experiments import dataset
import features as F

OUT = C.ROOT / "results" / "psyche_fl" / "manuscript_v43" / "flow_and_characteristics.json"


def nn(c): return {"assessments": int(len(c)), "participants": int(c.pid.nunique())}


def main():
    df = load_table(); flow = {"released": {"participant_months": int(len(df)), "participants": int(df.pid.nunique())}}
    tm = df[df.month.isin(S.target_months)]
    flow["rows_at_study_months_6_9_12"] = {"participant_months": int(len(tm)), "participants": int(tm.pid.nunique())}
    lab = F.cohort(df); flow["with_phq9_score_at_the_target_month"] = nn(lab)
    flow["of_these_phq9_at_T_missing"] = int(lab.phq9_score_start.isna().sum())
    d = dataset(); coh, split = d["cohort"], d["split"]; flow["with_a_wearable_record_in_months_T-2_to_T"] = nn(coh); assert d["flow"]["labelled assessments at months 6, 9, 12"] == len(lab)
    el = coh.phq9_score_start < C.CUTOFF; assert coh.phq9_score_start.notna().all()
    flow["phq9_10_or_higher_at_T_excluded"] = {"assessments": int((~el).sum()), "participants_left_without_an_eligible_assessment": int(coh.pid.nunique() - coh[el].pid.nunique())}
    e = coh[el].copy(); flow["eligible"] = nn(e)                                  # outcomes are not counted here: those of the reference participants stay unread
    # partition of every participant
    D = C.load(); nt = coh[~coh.pid.isin(set(split["test"]))]; assert np.array_equal(np.unique(nt.pid.to_numpy(), return_inverse=True)[1], D["pidx"])
    code = dict(zip(nt.pid.to_numpy(), D["part"])); name = {C.FIT: "fitting", C.INNER: "internal_holdout", C.REF: "reference", C.VAL: "validation"}
    part = lambda p: "test" if p in set_test else name[code[p]]
    set_test = set(split["test"]); coh["part"] = coh.pid.map(part); e["part"] = e.pid.map(part)
    order = ["fitting", "internal_holdout", "reference", "validation", "test"]
    flow["by_partition"] = {k: {"all": nn(coh[coh.part == k]), "eligible": nn(e[e.part == k])} for k in order}
    # characteristics of the eligible participants (one row per participant; first eligible assessment for PHQ-9)
    stat = column_groups()["context_static"]; st = df.sort_values("month").groupby("pid")[stat].first()
    first = e.sort_values("T").groupby("pid").first(); st = st.loc[first.index]; st["part"] = first.part; st["phq_first"] = first.phq9_score_start
    st["n_assess"] = e.groupby("pid").size(); st["ever_new"] = e.groupby("pid").y.max()
    codes = {c: sorted(pd.unique(df[c].dropna()).tolist())[:8] for c in ("sex", "race_white", "educ", "insurance")}
    def q(x): x = x.dropna(); return [float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))] if len(x) else None
    def tab(g):
        n = len(g); r = {"participants": n, "eligible_assessments": int(g.n_assess.sum()), "participants_with_a_newly_elevated_score": int(g.ever_new.sum()),
                         "sex_counts": {str(k): int(v) for k, v in g.sex.value_counts(dropna=False).items()},
                         "birthyear_median_iqr": q(g.birthyear), "bmi_median_iqr": q(g.bmi), "phq9_at_first_eligible_T_mean_sd": [float(g.phq_first.mean()), float(g.phq_first.std())],
                         "phq9_at_first_eligible_T_median_iqr": q(g.phq_first)}
        for c in stat:
            if c.startswith(("race_", "comorbid_")) or c in ("insurance", "pregnant", "meds_migraine"): r[c + "_positive"] = int((g[c] > 0).sum())
        r["missing"] = {c: int(g[c].isna().sum()) for c in stat if g[c].isna().any()}
        return r
    char = {k: tab(st[st.part == k]) for k in order}; char["all_eligible"] = tab(st)
    for k in ("reference", "all_eligible"): char[k].pop("participants_with_a_newly_elevated_score")
    al = df.sort_values("month").groupby("pid")[stat].first(); al["part"] = "x"; al["phq_first"] = np.nan; al["n_assess"] = 0; al["ever_new"] = 0
    char["all_released"] = {k: v for k, v in tab(al).items() if not k.startswith(("phq", "eligible", "participants_with"))}
    OUT.write_text(json.dumps({"note": "descriptive counts only; no model output read", "value_codes": codes, "flow": flow, "characteristics_of_eligible_participants": char}, indent=1))
    print(json.dumps({"codes": codes, "flow": flow, "char": char}, indent=1))


if __name__ == "__main__":
    main()
