"""The Vietnam row of Extended Data Table 1, from the cleaned records (``cli vietnam prepare``).

Duration runs from the first to the last alert (calendar days, inclusive). Age is the year of enrollment
minus the year of birth, which is the only part of the birth date that was recorded.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def main_stats() -> None:
    """Print the deployment duration, the patients with their sex and age, and the number of MedLog records."""
    from src.config import conf
    from src.figures import SourceDataUnavailableError

    v = conf.vietnam
    paths = [Path(v.cleaned_alert_records_path), Path(v.cleaned_clinical_notes_path), Path(v.cleaned_endpoints_path)]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SourceDataUnavailableError(  # noqa: TRY003
            f"cleaned Vietnam data not found: {', '.join(missing)}; run `cli vietnam prepare`"
        )
    alerts = pd.read_csv(paths[0], parse_dates=["alert_datetime"])
    notes = pd.read_csv(paths[1])
    endpoints = pd.read_csv(paths[2], parse_dates=["enrollment_datetime"])

    first, last = alerts["alert_datetime"].min(), alerts["alert_datetime"].max()
    patients = notes.groupby("patient_id")[["patient_yob", "patient_gender"]].first()
    patients = patients.join(endpoints.set_index("patient_id")["enrollment_datetime"])
    age = patients["enrollment_datetime"].dt.year - patients["patient_yob"]
    sex = patients["patient_gender"].str.lower().value_counts()

    print("Ho Chi Minh City, Vietnam (Extended Data Table 1)")
    print(f"  Duration:       {(last.normalize() - first.normalize()).days + 1} days ({first.date()} to {last.date()})")
    print(f"  Patients:       {alerts['patient_id'].nunique()} ({sex.get('male', 0)} M, {sex.get('female', 0)} F)")
    print(f"  Median age:     {age.median():g} (IQR {age.quantile(0.25):g}-{age.quantile(0.75):g})")
    print(f"  MedLog records: {len(alerts):,}")
