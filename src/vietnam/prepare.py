"""Clean the raw Vietnam exports into the cleaned CSVs and one MedLog JSON record per alert.

Reads the alert export (``alert_records_translated.csv``, semicolon separated) and the two sheets of the
clinical notes workbook (``note_output_cleaned_LT.xlsx``), and writes below ``data/vietnam``:

* ``cleaned/alert_records.csv``: one row per alert with a model probability (alerts without one are
  dropped), negative response times clipped to 0, and the MedLog event ID of the alert;
* ``medlog_alerts/medlog_<patient>_<event id prefix>.json``: the alert as a MedLog record. Event IDs are
  random (``uuid4``), so every run writes new IDs and file names; the directory is emptied first;
* ``cleaned/clinical_notes.csv``: the post hoc clinical annotations;
* ``cleaned/endpoints.csv``: enrollment and Ablett transition times per patient.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ALERT_COLUMNS = [
    "patient_id",
    "alert_datetime",
    "date",
    "hour",
    "day_of_week",
    "assessment_datetime",
    "response_time_min",
    "current_ablett",
    "model_output",
    "model_probability",
    "possible_reason",
    "event_at_alert",
    "note",
]
CLINICAL_COLUMNS = {
    "note": "vietnam_clinical_note",
    "Louise note": "posthoc_clinical_note",
    "Alert Code": "alert_code",
    "CORRECTED START": "event_datetime",
    "Alert correctly identifying patient event": "alert_correct_patient_event",
    "Alert correctly identifying worsening in Tetanus severity or Ablett": "alert_correct_worsening_severity",
    "initial": "vietnam_reviewer",
    "yob": "patient_yob",
    "gender": "patient_gender",
}
CLINICAL_ORDER = [
    "patient_id",
    "patient_yob",
    "patient_gender",
    "event_datetime",
    "date",
    "hour",
    "day_of_week",
    "alert_code",
    "alert_correct_patient_event",
    "alert_correct_worsening_severity",
    "vietnam_clinical_note",
    "vietnam_reviewer",
    "posthoc_clinical_note",
]
ENDPOINT_COLUMNS = {
    "unnamed:_7": "ablett_3_4_transition_time",
    "ablet_3_4_transition": "ablett_3_4_transition_date",
    "ablett_at_enrolment": "enrollment_ablett",
    "date_enrolment": "date_enrollment",
    "time_enrolment": "time_enrollment",
    "significant_event_1": "significant_event1",
}
# Columns that the endpoints sheet lacks after the clean-up are left out.
ENDPOINT_ORDER = [
    "patient_id",
    "enrollment_datetime",
    "enrollment_ablett",
    "ablett_2_3_transition_datetime",
    "ablett_3_4_transition_datetime",
    "significant_event_1",
    "significant_event_1_datetime",
    "significant_event_2",
    "significant_event_2_datetime",
    "patient_summary",
]


def clean_alert_records(path: Path) -> pd.DataFrame:
    """Parse the alert export: times, patient ID, model probability, response time; drop alerts without output."""
    alerts = pd.read_csv(
        path,
        sep=";",
        dtype="string",
        na_values=["NA", "Na", "na", "", "<NA>"],
        keep_default_na=True,
        encoding_errors="replace",
    ).dropna(how="all")
    alerts.columns = alerts.columns.str.strip().str.lower().str.replace(" ", "_")
    alerts = alerts.apply(lambda x: x.str.strip() if x.dtype == "string" else x)

    alerts["alert_datetime"] = pd.to_datetime(
        alerts["date_alert"] + " " + alerts["time_alert"], dayfirst=False, errors="coerce"
    )
    alerts["assessment_datetime"] = pd.to_datetime(
        alerts["date_assessment"] + " " + alerts["time_assessment"], errors="coerce"
    )
    alerts = alerts.assign(
        patient_id=lambda df: df["studyid"].str.replace("24EIc-", "", regex=False),
        model_probability=lambda df: df["model_output"].str.extract(r"(\d+\.\d+)%").astype(float),
        response_time_min=lambda df: (df["assessment_datetime"] - df["alert_datetime"]).dt.total_seconds() / 60,
        hour=lambda df: df["alert_datetime"].dt.hour,
        day_of_week=lambda df: df["alert_datetime"].dt.dayofweek,
        date=lambda df: df["alert_datetime"].dt.date,
    ).drop(columns=["studyid"])

    negative = alerts["response_time_min"] < 0
    if negative.sum() > 0:
        logger.warning(
            "%d records have negative response times (range: %.2f to %.2f min); clipped to 0",
            int(negative.sum()),
            alerts["response_time_min"].min(),
            alerts.loc[negative, "response_time_min"].max(),
        )
    alerts["response_time_min"] = alerts["response_time_min"].clip(lower=0)
    alerts = alerts[[c for c in ALERT_COLUMNS if c in alerts.columns]]

    if alerts["model_output"].isna().any():
        logger.info("Removing %d alerts that have NA model output.", int(alerts["model_output"].isna().sum()))
        alerts = alerts[alerts["model_output"].notna()]
    if alerts["model_probability"].isna().any():
        logger.info("Removing %d alerts that have NA model probability.", int(alerts["model_probability"].isna().sum()))
        alerts = alerts[alerts["model_probability"].notna()]

    logger.info("Loaded %d records for %d patients.", len(alerts), alerts["patient_id"].nunique())
    logger.info("Number of records with non-empty alert reason: %d", int(alerts["possible_reason"].notna().sum()))
    return alerts


def create_medlog_record(row: pd.Series) -> tuple[dict, str]:
    """One alert as a MedLog record, with a new random event ID."""
    event_id = str(uuid.uuid4())
    record = {
        # 1. Header: provenance and execution context
        "header": {
            "medlog_version": "0.0.1",
            "event_id": event_id,
            "timestamp": row["alert_datetime"].isoformat() if pd.notna(row["alert_datetime"]) else None,
            "system_info": "Vietnam Clinical Alert System",
            "timezone": "ICT",
        },
        # 2. Model instance
        "model_instance": {"model_id": "24EIC-AI-Alert", "model_version": "1.0.0"},
        # 3. User identity: the process invoking the call
        "user_identity": {},
        # 4. Target identity: the patient the output is about
        "target_identity": {"patient_id": row["patient_id"]},
        # 5. Inputs
        "inputs": {
            "current_ablett_grade": row.get("current_ablett") if pd.notna(row["current_ablett"]) else "",
            "context": {"day_of_week": row.get("day_of_week"), "hour": row.get("hour")},
        },
        # 6. Internal artifacts: none are logged
        "internal_artifacts": {},
        # 7. Outputs: results intended for humans. The probability is parsed from the alert string the
        # clinician sees, so it is an output, not an internal artifact.
        "outputs": {
            "model_output": row.get("model_output"),
            "model_probability": row["model_probability"] / 100.0 if pd.notna(row["model_probability"]) else "",
        },
        # 8. Outcomes: downstream clinical actions
        "outcomes": {
            "assessment_timestamp": row["assessment_datetime"].isoformat()
            if pd.notna(row["assessment_datetime"])
            else "",
            "response_time_minutes": row.get("response_time_min"),
            "event_at_alert": row.get("event_at_alert"),
            "clinical_note": row.get("note") if pd.notna(row["note"]) else "",
        },
        # 9. User feedback
        "user_feedback": {"clinician_assessment": row.get("possible_reason")},
    }
    return record, event_id


def write_medlog_records(alerts: pd.DataFrame, json_dir: Path, csv_path: Path) -> pd.DataFrame:
    """Empty ``json_dir``, write one MedLog JSON per alert, and save the alerts with their event IDs."""
    json_dir.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    for file in json_dir.iterdir():
        if file.is_file():
            file.unlink()

    eids = []
    for _, row in alerts.iterrows():
        record, eid = create_medlog_record(row)
        eids.append(eid)
        with open(json_dir / f"medlog_{row['patient_id']}_{eid[:8]}.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=4, default=str)

    alerts = alerts.assign(eid=eids)
    alerts = alerts[["eid"] + [c for c in alerts.columns if c != "eid"]]
    alerts.to_csv(csv_path, index=False)
    logger.info("Exported %d MedLog records to %s", len(alerts), json_dir)
    return alerts


def clean_clinical_notes(path: Path) -> pd.DataFrame:
    """The post hoc annotation sheet with snake_case columns, patient ID and event time features."""
    clinical_raw = pd.read_excel(path, sheet_name="note_output_cleaned_LT")
    all_na_rows = clinical_raw.isna().all(axis=1)
    logger.info("Dropping %d rows with all NA values", int(all_na_rows.sum()))
    clinical_raw = clinical_raw[~all_na_rows]

    clinical = clinical_raw.rename(columns=CLINICAL_COLUMNS)
    clinical.columns = clinical.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    clinical["patient_id"] = clinical["studyid"].str.replace("24EIc-", "", regex=False)
    clinical["event_datetime"] = pd.to_datetime(clinical["event_datetime"], errors="coerce")
    clinical["date"] = clinical["event_datetime"].dt.date
    clinical["hour"] = clinical["event_datetime"].dt.hour
    clinical["day_of_week"] = clinical["event_datetime"].dt.dayofweek
    clinical = clinical[[c for c in CLINICAL_ORDER if c in clinical.columns]]
    logger.info("Cleaned %d clinical events.", len(clinical))
    return clinical


def _combine_dt(df: pd.DataFrame, date_col: str, time_col: str) -> pd.Series:
    """Date and time columns (Excel values, possibly floats) as one datetime; NaT where either is missing."""
    if date_col not in df.columns or time_col not in df.columns:
        return pd.Series([pd.NaT] * len(df))
    d = df[date_col].astype(str).str.replace(r"\.0$", "", regex=True).replace(["nan", "nat", "none"], np.nan)
    t = df[time_col].astype(str).str.replace(r"\.0$", "", regex=True).replace(["nan", "nat", "none"], np.nan)
    return pd.to_datetime(d + " " + t, errors="coerce", format="mixed")


def clean_endpoints(path: Path) -> pd.DataFrame:
    """The main endpoints sheet: enrollment grade and the enrollment, Ablett transition and event times."""
    endpoints = pd.read_excel(path, sheet_name="Main endpoints")
    endpoints.columns = (
        endpoints.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace("__", "_", regex=False)
    )
    endpoints = endpoints.rename(columns=ENDPOINT_COLUMNS)
    endpoints["patient_id"] = endpoints["studyid"].str.replace("24EIc-", "", regex=False)

    # One enrollment grade is recorded as "?2".
    endpoints["enrollment_ablett"] = (
        endpoints["enrollment_ablett"]
        .astype(str)
        .str.replace("?", "", regex=False)
        .replace("nan", np.nan)
        .astype(float)
    )
    endpoints["enrollment_datetime"] = _combine_dt(endpoints, "date_enrollment", "time_enrollment")
    endpoints["ablett_2_3_transition_datetime"] = _combine_dt(
        endpoints, "ablett_2_3_transition_date", "ablett_2_3_transition_time"
    )
    endpoints["ablett_3_4_transition_datetime"] = _combine_dt(
        endpoints, "ablett_3_4_transition_date", "ablett_3_4_transition_time"
    )
    endpoints["significant_event_1_datetime"] = _combine_dt(
        endpoints, "date_significant_event1", "time_significant_event_1"
    )
    endpoints["significant_event_2_datetime"] = _combine_dt(
        endpoints, "date_significant_event2", "time_significant_event_2"
    )
    endpoints = endpoints[[c for c in ENDPOINT_ORDER if c in endpoints.columns]]
    logger.info("Processed %d patient endpoints.", len(endpoints))
    return endpoints


def main_prepare() -> None:
    """Write the cleaned CSVs and the MedLog records to the configured paths."""
    from src.config import conf
    from src.figures import SourceDataUnavailableError

    v = conf.vietnam
    alert_path, notes_path = Path(v.alert_records_path), Path(v.clinical_notes_path)
    missing = [str(p) for p in (alert_path, notes_path) if not p.exists()]
    if missing:
        raise SourceDataUnavailableError(  # noqa: TRY003
            f"raw Vietnam export(s) not found: {', '.join(missing)} (paths in conf/default.config.yaml, vietnam)"
        )
    logger.info("Alert records: %s", alert_path)
    logger.info("Clinical notes: %s", notes_path)

    alerts = clean_alert_records(alert_path)
    write_medlog_records(alerts, Path(v.medlog_alerts_dir), Path(v.cleaned_alert_records_path))

    for path, table in (
        (Path(v.cleaned_clinical_notes_path), clean_clinical_notes(notes_path)),
        (Path(v.cleaned_endpoints_path), clean_endpoints(notes_path)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
    for path in (v.cleaned_alert_records_path, v.cleaned_clinical_notes_path, v.cleaned_endpoints_path):
        logger.info("wrote %s", path)
