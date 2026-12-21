"""Cohort, outcome and the three independent input pipelines (wearable W, context C, questionnaire Q).

Timing (fixed before training, see config.Settings):
  target assessment   PHQ-9 at study month m, m in {6, 9, 12}
  prediction time T   study month m - 3 (the previous quarterly PHQ-9 assessment)
  outcome             PHQ-9 total score >= 10 at month m  (forecast, horizon 3 months)
  W                   mean of each wearable summary over study months T-2 .. T, read through the SensorThings layer
  C                   29 baseline items + the 10 monthly lifestyle and medication items averaged over months T-2 .. T
  Q                   PHQ-9 score and category at T, the PHQ-9 score one quarter before T and whether it exists
No input uses anything recorded after T. The target row contributes only its outcome and its two `start` columns,
which the release defines as the PHQ-9 taken at T (checked below against the previous quarter's `end` columns).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from config import S, OUTCOME
from data_loading import load_table, column_groups
import sensorthings


def cohort(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (participant, target month): outcome and prediction time."""
    lab = df[df.month.isin(S.target_months) & df.phq9_score_end.notna()][
        ["pid", "month", "phq9_score_end", "phq9_score_start", "phq9_cat_start", "phq9_cat_end"]].copy()
    lab = lab.rename(columns={"month": "target_month"})
    lab["T"] = lab.target_month - S.horizon_months
    lab["y_phq10"] = (lab.phq9_score_end >= S.phq9_cutoff).astype(int)
    lab["y_worsening"] = (lab.phq9_cat_end > lab.phq9_cat_start).astype(int)      # severity category went up since T
    lab["y"] = lab["y_phq10"] if OUTCOME == "phq10" else lab["y_worsening"]
    # the PHQ-9 at T must equal the previous quarter's end value wherever both rows exist (leak and timing check)
    prev = df[["pid", "month", "phq9_score_end"]].rename(columns={"month": "T", "phq9_score_end": "prev_end"})
    chk = lab.merge(prev, on=["pid", "T"], how="left")
    both = chk.prev_end.notna()
    assert (chk.phq9_score_start[both] == chk.prev_end[both]).all()
    return lab.reset_index(drop=True)


def _window_mean(monthly: pd.DataFrame, coh: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Mean of monthly values over study months T-2 .. T for each cohort row (months without a record are skipped)."""
    parts = []
    for k in range(S.input_window_months):
        m = coh[["pid", "T"]].copy(); m["month"] = m["T"] - k
        parts.append(m.merge(monthly[["pid", "month"] + cols], on=["pid", "month"], how="left").assign(_row=np.arange(len(coh))))
    allp = pd.concat(parts)
    out = allp.groupby("_row")[cols].mean()
    n = allp.assign(_has=allp[cols].notna().any(axis=1)).groupby("_row")["_has"].sum()
    out["_n_months"] = n
    return out.reindex(np.arange(len(coh)))


def wearable_features(coh: pd.DataFrame, store: sensorthings.Store) -> pd.DataFrame:
    cols = column_groups()["wearable"]
    monthly = store.wide(properties=cols, month_ge=1, month_le=max(S.target_months) - S.horizon_months)
    monthly = monthly.reindex(columns=["pid", "month"] + cols)
    return _window_mean(monthly, coh, cols)


def context_features(coh: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    g = column_groups(); stat, dyn = g["context_static"], g["context_monthly"]
    assert not any("phq" in c.lower() for c in stat + dyn)
    static = df.groupby("pid")[stat].first().astype(float)
    assert (df.groupby("pid")[stat].nunique(dropna=True) <= 1).all().all()        # baseline items never change
    monthly = df[["pid", "month"] + dyn].copy(); monthly[dyn] = monthly[dyn].astype(float)
    out = _window_mean(monthly, coh, dyn).drop(columns="_n_months")
    out = pd.concat([static.reindex(coh.pid).reset_index(drop=True), out.reset_index(drop=True)], axis=1)
    return out


def questionnaire_features(coh: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Historical PHQ-9 only. The assessment that defines the outcome is never an input."""
    prev = df[["pid", "month", "phq9_score_start"]].rename(columns={"month": "T", "phq9_score_start": "phq9_score_prev"})
    q = coh[["pid", "T", "phq9_score_start", "phq9_cat_start"]].merge(prev, on=["pid", "T"], how="left")
    out = pd.DataFrame({"phq9_score_T": q.phq9_score_start.to_numpy(float), "phq9_cat_T": q.phq9_cat_start.to_numpy(float),
                        "phq9_score_prev": q.phq9_score_prev.to_numpy(float),
                        "phq9_prev_available": q.phq9_score_prev.notna().to_numpy(float)})
    return out


def build_dataset() -> dict:
    """Cohort with the three feature blocks. Rows without any wearable record in the input window are excluded, so
    every input configuration is trained and tested on exactly the same people and assessments."""
    df = load_table(); store = sensorthings.Store()
    coh = cohort(df)
    W = wearable_features(coh, store)
    keep = (W["_n_months"] > 0).to_numpy()
    flow = {"labelled assessments at months 6, 9, 12": int(len(coh)),
            "with a wearable record in the 3 months before T": int(keep.sum())}
    coh = coh[keep].reset_index(drop=True); W = W[keep].reset_index(drop=True)
    wear_months = W.pop("_n_months")
    C = context_features(coh, df); Q = questionnaire_features(coh, df)
    for name, block in (("W", W), ("C", C), ("Q", Q)):
        assert len(block) == len(coh), name
        assert not any(c in ("phq9_score_end", "phq9_cat_end") for c in block.columns)
    flow.update({"participants": int(coh.pid.nunique()), "outcome": OUTCOME, "positive": int(coh.y.sum()),
                 "prevalence": float(coh.y.mean()),
                 "mean wearable months in window": float(wear_months.mean())})
    return {"cohort": coh, "W": W, "C": C, "Q": Q, "flow": flow}


def assemble(data: dict, blocks: tuple) -> tuple:
    """Feature matrix and names for one input configuration."""
    X = pd.concat([data[b].add_prefix(f"{b}:") for b in blocks], axis=1)
    return X.to_numpy(float), X.columns.tolist()
