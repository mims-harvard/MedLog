"""Source Data workbooks of Figures 2 to 5 and Extended Data Figure 1.

Each figure command draws its panels from the source CSVs in ``data/<pilot>/source/`` alone (see the
pilot manifests), so these CSVs are the figure's source data. ``build_workbook`` packages them as
``MedLog_Source_Data_<Figure>.xlsx`` next to the CSVs: one sheet per panel and source table, named
``Figure <n><Panel> (<Description>)``, and laid out by ``src.figures.excel``. The values are as in the
CSV, to the 16 significant digits that openpyxl writes. Exceptions:

- A table drawn in two panels has one sheet for both (Fig. 3c-d, Fig. 5e-f).
- The first column of a Bern sheet is ``alarm`` (Circulatory or Respiratory) or ``group``, so a few of
  these sheets rename a column or shorten its labels.
- The titles of Fig. 3e and 3g give patient and record counts per Ablett phase; they are the
  ``n_patients`` and ``n_records`` columns of the Fig. 3f and 3h sheets.
- The Fig. 5b-d tables must hold the appointments per stratum (``n_records``), and 5c-d also the patients
  (``n_patients``); a note below the 5c and 5d tables explains the patient counts.

Fig. 1, Fig. 2a, Fig. 4a-b and Extended Data Fig. 2 are schematics, without source data.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.figures.excel import EXCEL_MAX_SHEET_NAME, write_workbook
from src.figures.registry import pilot_dirs, read_table

logger = logging.getLogger(__name__)

PATIENT_COUNTS_NOTE = (
    "Note: n_records is the number of appointments (MedLog records) in each stratum and n_patients the number "
    "of patients with at least one of them. A patient with appointments in both strata is counted in both, "
    "so n_patients sums to more than the 791,319 patients in the analysis."
)
# Age groups [0, 50], (50, 65], (65, inf): label in the source data -> label in the workbook
AGE_LABELS = {"≤ 50": "≤ 50", "51-65": "51–65", "> 65": "> 65"}  # noqa: RUF001 (en dash in the published label)


def short_alarm(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """Rename ``column`` to ``alarm`` with the short task label ("Circulatory failure (8 h)" -> "Circulatory")."""
    alarm = table[column].str.extract(r"(Circulatory|Respiratory)", expand=False)
    if alarm.isna().any():
        raise ValueError(f"unexpected {column} values: {table.loc[alarm.isna(), column].unique()}")  # noqa: TRY003
    return table.assign(**{column: alarm}).rename(columns={column: "alarm"})


def subgroup_auroc(table: pd.DataFrame) -> pd.DataFrame:
    """Extended Data Fig. 1a or 1b: subgroups in the order overall, sex, age, with the published age labels."""
    table = table.assign(subgroup=table["subgroup"].replace(AGE_LABELS))
    order = ["Overall", "Female", "Male", *AGE_LABELS.values()]
    table["subgroup"] = pd.Categorical(table["subgroup"], order, ordered=True)
    return short_alarm(table.sort_values("subgroup"), "task")


def sex_disparity(table: pd.DataFrame) -> pd.DataFrame:
    """Fig. 2i: short task labels, and without the columns that hold no value (no CI for the disparity)."""
    return short_alarm(table, "metric_name").dropna(axis=1, how="all")


@dataclass(frozen=True)
class Sheet:
    """One sheet of a workbook: a source CSV, optionally passed through ``transform``."""

    name: str  # "Figure <n><Panel letters> (<Description>)", at most 31 characters
    source: str  # CSV in the pilot's source directory
    transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    note: str | None = None  # written in bold below the table
    required_columns: tuple[str, ...] = ()  # columns the CSV must have, or the workbook is refused

    def __post_init__(self) -> None:
        if len(self.name) > EXCEL_MAX_SHEET_NAME:
            raise ValueError(f"sheet name {self.name!r} is longer than {EXCEL_MAX_SHEET_NAME} characters")  # noqa: TRY003

    def table(self, source_dir: Path) -> pd.DataFrame:
        """The sheet's table, read from ``source_dir`` (round-trip floats, as the plots read it)."""
        table = read_table(source_dir / self.source)
        missing = [c for c in self.required_columns if c not in table.columns]
        if missing:
            raise ValueError(f"{source_dir / self.source} lacks the column(s) {', '.join(missing)}")  # noqa: TRY003
        return table if self.transform is None else self.transform(table)


@dataclass(frozen=True)
class Workbook:
    """The Source Data workbook of one figure."""

    file: str
    pilot: str
    sheets: tuple[Sheet, ...]


WORKBOOKS: dict[str, Workbook] = {
    "fig2": Workbook(
        "MedLog_Source_Data_Figure_2.xlsx",
        "beacon",
        (
            Sheet("Figure 2B (Alarm Counts)", "fig2b_alarms_per_patient.csv"),
            Sheet("Figure 2C (Early Alarms)", "fig2c_first_hour_alarm_share.csv"),
            Sheet("Figure 2D (Hourly Alarms)", "fig2d_hourly_alarms.csv"),
            Sheet("Figure 2E (Lactate Recency)", "fig2e_lactate_recency.csv"),
            Sheet(
                "Figure 2F (Recency-Value Map)",
                "fig2f_lactate_recency_value.csv",
                transform=lambda table: table.rename(columns={"stratum": "group"}),
            ),
            Sheet("Figure 2G (Cumul. Incidence)", "fig2g_cumulative_incidence.csv"),
            Sheet("Figure 2H (Test Density)", "fig2h_test_density.csv"),
            Sheet("Figure 2H (Test Times)", "fig2h_test_times.csv"),
            Sheet("Figure 2H (Test Summary)", "fig2h_summary.csv"),
            Sheet("Figure 2I (Sex Disparity)", "fig2i_sex_auroc_disparity_cusum.csv", transform=sex_disparity),
        ),
    ),
    "fig3": Workbook(
        "MedLog_Source_Data_Figure_3.xlsx",
        "vietnam",
        (
            Sheet("Figure 3A (PPG Waveforms)", "fig3a_ppg_waveforms.csv"),
            Sheet("Figure 3B (Ablett Trajectories)", "fig3b_patient_trajectories.csv"),
            Sheet("Figure 3B (Alert Events)", "fig3b_alert_events.csv"),
            Sheet("Figure 3C-D (Model Probability)", "fig3cd_model_probability.csv"),
            Sheet("Figure 3E (Reason Counts)", "fig3e_alert_reasons_by_hour.csv"),
            Sheet("Figure 3F (Reason Shares)", "fig3f_alert_reasons_by_ablett.csv"),
            Sheet("Figure 3G (Response Counts)", "fig3g_clinician_response_by_hour.csv"),
            Sheet("Figure 3H (Response Shares)", "fig3h_clinician_response_by_ablett.csv"),
            Sheet("Figure 3I (Beat Morphology)", "fig3i_beat_morphology.csv"),
        ),
    ),
    "fig4": Workbook(
        "MedLog_Source_Data_Figure_4.xlsx",
        "ucsdh",
        (
            Sheet("Figure 4C (Agreement Matrix)", "fig4c_agreement_matrix.csv"),
            Sheet("Figure 4C (Mean Agreement)", "fig4c_question_mean_agreement.csv"),
            Sheet("Figure 4C (Patient Annotations)", "fig4c_patient_annotations.csv"),
        ),
    ),
    "fig5": Workbook(
        "MedLog_Source_Data_Figure_5.xlsx",
        "mssm",
        (
            Sheet("Figure 5A (ROC Curve)", "fig5a_roc_curve.csv"),
            Sheet("Figure 5B (Appointment Time)", "fig5b_time_of_day.csv", required_columns=("n_records",)),
            Sheet(
                "Figure 5C (Appointment Changed)",
                "fig5c_appointment_changed.csv",
                note=PATIENT_COUNTS_NOTE,
                required_columns=("n_records", "n_patients"),
            ),
            Sheet(
                "Figure 5D (Patient Called)",
                "fig5d_patient_contacted.csv",
                note=PATIENT_COUNTS_NOTE,
                required_columns=("n_records", "n_patients"),
            ),
            Sheet("Figure 5E-F (Weather Days)", "fig5ef_weather_by_day.csv"),
            Sheet("Figure 5E-F (Weather Summary)", "fig5ef_weather_by_condition.csv"),
        ),
    ),
    "edfig1": Workbook(
        "MedLog_Source_Data_Extended_Data_Figure_1.xlsx",
        "beacon",
        (
            Sheet("ED Figure 1A (Circulatory)", "edfig1a_auroc_circulatory.csv", transform=subgroup_auroc),
            Sheet("ED Figure 1B (Respiratory)", "edfig1b_auroc_respiratory.csv", transform=subgroup_auroc),
        ),
    ),
}


def workbook_sheets(figure: str, source_dir: Path) -> dict[str, pd.DataFrame]:
    """The workbook's sheets (name -> table), built from the source CSVs in ``source_dir``."""
    source_dir = Path(source_dir)
    sheets = WORKBOOKS[figure].sheets
    missing = sorted({s.source for s in sheets if not (source_dir / s.source).exists()})
    if missing:
        raise FileNotFoundError(  # noqa: TRY003
            f"missing source data in {source_dir}: {', '.join(missing)}; draw the figure first (`cli {figure}`)"
        )
    return {sheet.name: sheet.table(source_dir) for sheet in sheets}


def build_workbook(figure: str, source_dir: Path | None = None, out_dir: Path | None = None) -> Path:
    """Write the Source Data workbook of ``figure`` (default: next to its source CSVs) and return its path."""
    book = WORKBOOKS[figure]
    source_dir = Path(source_dir if source_dir is not None else pilot_dirs(book.pilot)[0])
    out = Path(out_dir if out_dir is not None else source_dir) / book.file
    tables = workbook_sheets(figure, source_dir)
    for sheet in book.sheets:
        logger.info("%-32s %6d rows  (%s)", sheet.name, len(tables[sheet.name]), sheet.source)
    write_workbook(out, tables, notes={sheet.name: sheet.note for sheet in book.sheets if sheet.note})
    logger.info("wrote %s", out)
    return out
