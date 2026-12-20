"""Loading the BEACON MedLog records (``assembled.parquet``) for the analysis steps.

One row of ``assembled.parquet`` is one five-minute BEACON prediction, i.e. one MedLog record. The file
is not included in this repository; its path is ``conf.beacon.parquet_path``.

Patients were included if their recorded age was between 18 and 110 years: every patient younger than
18 years (trial exclusion criterion, NCT07119411) or with a recorded age above 110 years (a data error)
is removed with all of their records when the file is loaded.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.figures.spec import SourceDataUnavailableError

logger = logging.getLogger(__name__)

AGE_MIN, AGE_MAX = 18, 110


def require_assembled() -> Path:
    """The path of ``assembled.parquet``, or an error explaining that the BEACON records are missing."""
    from src.config import conf

    path = Path(conf.beacon.parquet_path)
    if not path.exists():
        raise SourceDataUnavailableError(  # noqa: TRY003
            f"The BEACON records ({path}) are not available here. They contain protected health information "
            "and are not distributed with this repository; set beacon.parquet_path in conf/default.config.yaml "
            "to run the analysis where they are."
        )
    return path


def parquet_columns() -> list[str]:
    """Column names of ``assembled.parquet``."""
    import pyarrow.parquet as pq

    return pq.read_schema(require_assembled()).names


def patients_outside_age_range(ages: pd.DataFrame, patient_col: str) -> pd.Index:
    """Patients with any recorded age below AGE_MIN or above AGE_MAX."""
    per_patient = ages.groupby(patient_col)["age"].agg(["min", "max"])
    if per_patient["min"].isna().any():
        raise ValueError("patients without a recorded age")  # noqa: TRY003
    return per_patient.index[(per_patient["min"] < AGE_MIN) | (per_patient["max"] > AGE_MAX)]


def load_assembled(columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read ``assembled.parquet`` (optionally only ``columns``) restricted to the age-filtered cohort.

    The file names the patient ``patient_id`` or ``patientid``. The patient column of the filter is read
    along with ``columns`` when they lack it, and dropped again.
    """
    path = require_assembled()
    patient_col = "patient_id" if "patient_id" in parquet_columns() else "patientid"
    drop = patients_outside_age_range(pd.read_parquet(path, columns=[patient_col, "age"]), patient_col)

    requested = list(columns) if columns is not None else None
    extra = requested is not None and patient_col not in requested
    if requested is not None and extra:
        requested = [*requested, patient_col]
    df = pd.read_parquet(path, columns=requested)
    if len(drop):
        df = df[~df[patient_col].isin(drop)].reset_index(drop=True)
    n_patients = df[patient_col].nunique()
    if extra:
        df = df.drop(columns=patient_col)
    logger.info(
        "BEACON records: %s, %d patients (%d outside ages %d-%d removed)",
        f"{len(df):,}",
        n_patients,
        len(drop),
        AGE_MIN,
        AGE_MAX,
    )
    return df
