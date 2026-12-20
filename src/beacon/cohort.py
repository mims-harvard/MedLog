"""The Bern row of Extended Data Table 1: duration, patients, sex, age and MedLog records.

Computed on the age-filtered BEACON records (``src.beacon.data.load_assembled``). The duration is the
number of calendar days from the first to the last MedLog record, inclusive. Sex and age are each
patient's first recorded value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.beacon.data import load_assembled

PATIENT_COL = "patient_id"


def _first_nonnull(s: pd.Series):
    s = s.dropna()
    return s.iloc[0] if len(s) else np.nan


def normalize_sex(val):
    """Map the recorded sex to "male", "female" or "other" (NaN stays NaN)."""
    if pd.isna(val):
        return np.nan
    t = str(val).strip().upper()
    if t in {"M", "MALE", "1", "MÄNNLICH", "MAENNLICH"}:
        return "male"
    if t in {"F", "FEMALE", "2", "W", "WEIBLICH"}:
        return "female"
    return "other"


def cohort_statistics() -> pd.DataFrame:
    """Print the Bern row of Extended Data Table 1 and return it as (quantity, value) pairs."""
    assembled = load_assembled([PATIENT_COL, "datetime", "sex", "age"])
    assembled["datetime"] = pd.to_datetime(assembled["datetime"], utc=True)
    per_patient = assembled.groupby(PATIENT_COL).agg(sex=("sex", _first_nonnull), age=("age", _first_nonnull))
    sex = per_patient["sex"].map(normalize_sex)
    age = pd.to_numeric(per_patient["age"], errors="coerce")
    first, last = assembled["datetime"].min(), assembled["datetime"].max()

    rows = [
        ("duration_days", (last.normalize() - first.normalize()).days + 1),
        ("first_record", str(first)),
        ("last_record", str(last)),
        ("patients", len(per_patient)),
        ("male", int((sex == "male").sum())),
        ("female", int((sex == "female").sum())),
        ("age_median", age.median()),
        ("age_q1", age.quantile(0.25)),
        ("age_q3", age.quantile(0.75)),
        ("medlog_records", len(assembled)),
    ]
    row = pd.DataFrame(rows, columns=["quantity", "value"])
    print("Bern, Switzerland (Extended Data Table 1)")
    print(row.to_string(index=False))
    return row
