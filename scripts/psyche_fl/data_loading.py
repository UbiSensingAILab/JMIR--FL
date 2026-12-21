"""PSYCHE-D data loading: the released participant-month table and its data dictionary."""
from __future__ import annotations
import pandas as pd
from config import RAW

PHQ_COLS = ["phq9_cat_end", "phq9_cat_start", "phq9_score_end", "phq9_score_start"]


def load_dictionary() -> pd.DataFrame:
    d = pd.read_csv(RAW / "feature_explanations.tsv", sep="\t")
    d.columns = ["name", "category", "subcategory", "description", "notes"]
    return d


def load_table() -> pd.DataFrame:
    """One row per participant-month. Adds `pid` (pseudonymous participant ID) and `month` (study month 1-12)."""
    df = pd.read_parquet(RAW / "anon_processed_df.parquet")
    parts = df.index.to_series().astype(str).str.rsplit("_", n=1, expand=True)
    df = df.copy()
    df["pid"] = parts[0].to_numpy()
    df["month"] = parts[1].astype(int).to_numpy()
    assert not df.duplicated(["pid", "month"]).any()
    return df.reset_index(drop=True)


def column_groups() -> dict:
    """Column names by information category, taken from the data dictionary (never from the outcome)."""
    d = load_dictionary()
    wear = d[d.category.isin(["Steps", "Sleep"])].name.tolist()
    static = d[(d.category == "Demographic") & (d.subcategory == "Static")].name.tolist()
    dynamic = d[(d.category == "Demographic") & (d.subcategory == "Dynamic")].name.tolist()
    assert len(wear) == 111 and len(static) == 29 and len(dynamic) == 10
    return {"wearable": wear, "context_static": static, "context_monthly": dynamic, "phq": PHQ_COLS}
