# src/step7_config.py
"""
STEP 7 -- response strategy typology: row selection.

Runs ONLY on rows step 6 confirmed as having an administration/entity
response (`admin_response == "YES"`). This is a strictly narrower subset
than every previous step's own gate (step 6 itself already requires
keyword_answer == "YES" -- see src/step6_config.py), so step 7 is the
smallest-population step in the pipeline so far.
"""
from __future__ import annotations
import pandas as pd


def build_mask(df: pd.DataFrame, *, text_col: str) -> pd.Series:
    """Return rows step 6 confirmed as having a response, with non-empty text."""
    has_text = df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")
    has_response = df["admin_response"].astype(str).str.strip().str.upper() == "YES"
    return has_text & has_response
