"""Figure 3b-h (Vietnam): patient trajectories, model probabilities, alert reasons and clinician responses.

Analysis: the cleaned alert records and Ablett endpoints (``data/vietnam/cleaned``, written by
``cli vietnam prepare``) are combined per alert:

* time of day (day 07:00-18:59, night otherwise) and day type (weekend = Saturday or Sunday);
* reason category, from the clinician's free-text label (unlabelled alerts are "Not labeled");
* clinician response, "Handled" or "Ignored", from the event recorded at the alert;
* Ablett phase (grade 2, 3 or 4), from the alert time and the patient's transition times in the
  endpoints timeline (not from the grade recorded with the alert).

Panels e-h use clinic hours only (06:00-15:59). Panels e and g count alerts per hour of day; panels f
and h give the proportions within each Ablett phase, and their tables also hold the number of patients
and records per phase, which the titles of e and g show.

Plots: each panel is drawn from its source-data tables alone.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.figures.style import save_pdf_svg_png, use_arial

logger = logging.getLogger(__name__)

C_BLUE = "#507DBC"
C_ACCENT = "#C1666B"

X_MAX = 100  # panel b shows the first 100 h after study enrollment
CLINIC_HOURS = list(range(6, 16))  # panels e-h: alerts from 06:00 to 15:59
HIGH_CONFIDENCE_PCT = 90  # model probability (%) from which an alert counts as high confidence

# Ablett phase of an alert (internal key) and its label in the figure and the source data.
PHASE_SPEC = [
    ("before_23", "Ablett 2"),
    ("between_23_34", "Ablett 3"),
    ("after_34", "Ablett 4"),
]
PHASES = [title for _, title in PHASE_SPEC]
ABLETT_COLORS = {2: "#81b29a", 3: "#f2cc8f", 4: "#e07a5f"}
PHASE_COLORS = {"Ablett 2": ABLETT_COLORS[2], "Ablett 3": ABLETT_COLORS[3], "Ablett 4": ABLETT_COLORS[4]}

# Clinician label (whitespace-normalised) -> reason category; other labels get no category.
REASON_MAP = {
    "False Alert": "False alert",
    "No Idea": "False alert",
    "Change Ablett score": "Tetanus progression",
    "Noised data, weaning time, HAI": "Hospital-acquired infection",
    "Weaning and HAI": "Hospital-acquired infection",
    "Weaning time": "Recovery phase",
    "Patient change position": "Recovery phase",
    "Sensor error due to long pressure": "Recovery phase",
    "Noised data, weaning time": "Recovery phase",
}
# Reason categories in figure order, and their labels in the figure and the source data.
REASON_ORDER = ["Tetanus progression", "False alert", "Recovery phase", "Hospital-acquired infection"]
REASON_LABELS = {
    "Tetanus progression": "True disease progression",
    "False alert": "Unexplained alert",
    "Recovery phase": "Recovery",
    "Hospital-acquired infection": "Hospital-acquired infection",
}
REASONS = [REASON_LABELS[r] for r in REASON_ORDER]
REASON_BAR_LABELS = {
    "True disease progression": "True disease\nprogression",
    "Unexplained alert": "Unexplained\nalert",
    "Recovery": "Recovery",
    "Hospital-acquired infection": "Hospital-acquired\ninfection",
}
# Panel e: solid lines in shades of blue, one marker per reason.
REASON_LINE_STYLE = {
    "True disease progression": {"color": "#1B3A5C", "marker": "s"},
    "Unexplained alert": {"color": "#A8D4F0", "marker": "o"},
    "Recovery": {"color": "#6AABD2", "marker": "^"},
    "Hospital-acquired infection": {"color": "#3670A0", "marker": "D"},
}
RESPONSES = ["Handled", "Ignored"]
RESPONSE_LINE_STYLE = {
    "Handled": {"color": "#1B3A5C", "marker": "o"},
    "Ignored": {"color": "#6AABD2", "marker": "s"},
}

ENDPOINT_DATES = [
    "enrollment_datetime",
    "ablett_2_3_transition_datetime",
    "ablett_3_4_transition_datetime",
    "significant_event_1_datetime",
    "significant_event_2_datetime",
]


# ---------------------------------------------------------------------------
# Analysis: cleaned records -> source-data tables
# ---------------------------------------------------------------------------


def read_cleaned() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cleaned alert records and Ablett endpoints, or SourceDataUnavailableError if they are missing."""
    from src.config import conf
    from src.figures import SourceDataUnavailableError

    paths = [Path(conf.vietnam.cleaned_alert_records_path), Path(conf.vietnam.cleaned_endpoints_path)]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SourceDataUnavailableError(  # noqa: TRY003
            f"cleaned Vietnam data not found: {', '.join(missing)}; run `cli vietnam prepare` to build them "
            f"from the raw exports in {conf.vietnam.data_dir}"
        )
    alerts = pd.read_csv(paths[0], parse_dates=["alert_datetime", "assessment_datetime"])
    for col in ("hour", "day_of_week"):
        alerts[col] = pd.to_numeric(alerts[col], errors="coerce")
    endpoints = pd.read_csv(paths[1], parse_dates=ENDPOINT_DATES)
    return alerts, endpoints


def _norm(s: object) -> object:
    """Strip a free-text label and collapse inner whitespace; missing stays missing."""
    if pd.isna(s):
        return np.nan
    return " ".join(str(s).strip().split())


def _event_status(s: object) -> object:
    """Clinician response from the event recorded at the alert: "Handled", "Ignored" or missing."""
    if pd.isna(s):
        return np.nan
    t = str(s).strip().lower()
    if t.startswith("alert ignored"):
        return "Ignored"
    if t.startswith("alert handled"):
        return "Handled"
    return np.nan


def annotate_alerts(alerts: pd.DataFrame, endpoints: pd.DataFrame) -> pd.DataFrame:
    """Alerts with time of day, day type, reason category, clinician response and Ablett phase."""
    alerts = alerts.copy()
    alerts["time_of_day"] = np.where(alerts["hour"].between(7, 18), "Day (07:00-19:00)", "Night (19:00-07:00)")
    alerts["day_type"] = np.where(alerts["day_of_week"] >= 5, "Weekend", "Weekday")
    alerts["possible_reason_norm"] = alerts["possible_reason"].map(_norm)
    alerts["reason_category"] = alerts["possible_reason_norm"].map(REASON_MAP)
    alerts.loc[alerts["possible_reason_norm"].isna(), "reason_category"] = "Not labeled"
    alerts["event_status"] = alerts["event_at_alert"].map(_event_status)

    transition_cols = ["patient_id", "ablett_2_3_transition_datetime", "ablett_3_4_transition_datetime"]
    merged = alerts.merge(endpoints[transition_cols], on="patient_id", how="left")

    # Grade 2 before the 2->3 transition (or if the patient has neither transition), grade 4 from the
    # 3->4 transition on, grade 3 otherwise.
    t = merged["alert_datetime"]
    t23 = merged["ablett_2_3_transition_datetime"]
    t34 = merged["ablett_3_4_transition_datetime"]
    valid = t.notna()
    neither_transition = t23.isna() & t34.isna()
    before = (valid & neither_transition) | (valid & ~neither_transition & t23.notna() & (t < t23))
    after = valid & t34.notna() & (t >= t34)
    between = valid & ~before & ~after
    phase = pd.Series(pd.NA, index=merged.index, dtype="string")
    phase.loc[before] = "before_23"
    phase.loc[after] = "after_34"
    phase.loc[between] = "between_23_34"
    merged["ablett_phase"] = phase
    return merged


def _rel_hours(t: pd.Timestamp, t0: pd.Timestamp) -> float:
    if pd.isna(t) or pd.isna(t0):
        return np.nan
    return (t - t0).total_seconds() / 3600


def _trajectory_sort_key(row: pd.Series) -> tuple:
    """Panel b row order: stayed at grade 2; 2 -> 3 (by time to it); stayed at 3; 3 -> 4 (by time); others."""
    t0, g0 = row["enrollment_datetime"], row["enrollment_ablett"]

    def rel_h(t: pd.Timestamp) -> float:
        if pd.isna(t) or pd.isna(t0):
            return 9999
        return (t - t0).total_seconds() / 3600

    h23, h34 = rel_h(row["ablett_2_3_transition_datetime"]), rel_h(row["ablett_3_4_transition_datetime"])
    if g0 == 2 and h23 == 9999:
        return (0, 0, 0)
    if g0 == 2 and h23 != 9999:
        return (1, h23, h34)
    if g0 == 3 and h34 == 9999:
        return (2, 0, 0)
    if g0 == 3 and h34 != 9999:
        return (3, 0, h34)
    return (4, 0, 0)


def _trajectory_tables(alerts: pd.DataFrame, endpoints: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Panel b: per patient grade at enrollment and transition times (h), and the alerts in the first 100 h."""
    ep = endpoints.copy()
    ep["_sort_key"] = ep.apply(_trajectory_sort_key, axis=1)
    ep = ep.sort_values("_sort_key").reset_index(drop=True)
    trajectories = pd.DataFrame({
        "row_order": np.arange(len(ep)),
        "patient_id": ep["patient_id"],
        "enrollment_ablett": ep["enrollment_ablett"],
        "ablett_2to3_hours": [
            _rel_hours(t, t0) for t, t0 in zip(ep["ablett_2_3_transition_datetime"], ep["enrollment_datetime"])
        ],
        "ablett_3to4_hours": [
            _rel_hours(t, t0) for t, t0 in zip(ep["ablett_3_4_transition_datetime"], ep["enrollment_datetime"])
        ],
    })
    am = alerts.merge(ep[["patient_id", "enrollment_datetime"]], on="patient_id", how="left")
    am["hours_since_enrollment"] = (am["alert_datetime"] - am["enrollment_datetime"]).dt.total_seconds() / 3600
    events = am[(am["hours_since_enrollment"] >= 0) & (am["hours_since_enrollment"] <= X_MAX)]
    return {
        "fig3b_patient_trajectories.csv": trajectories,
        "fig3b_alert_events.csv": events[["patient_id", "hours_since_enrollment", "model_probability"]],
    }


def _hourly_rows(work: pd.DataFrame, column: str, categories: list[str], labels: dict[str, str], key: str) -> list:
    """Long table of alert counts per Ablett phase, clinic hour and category of ``column``."""
    rows = []
    for phase_key, phase_title in PHASE_SPEC:
        sub = work[work["ablett_phase"] == phase_key]
        hourly = pd.crosstab(sub["hour"], sub[column]).reindex(index=CLINIC_HOURS, columns=categories, fill_value=0)
        for hour, row in hourly.iterrows():
            for category in categories:
                rows.append({
                    "ablett_phase": phase_title,
                    "hour": int(hour),
                    key: labels.get(category, category),
                    "n_alerts": int(row[category]),
                })
    return rows


def _proportion_rows(work: pd.DataFrame, column: str, categories: list[str], labels: dict[str, str], key: str) -> list:
    """Counts and percentages of each category of ``column`` within each Ablett phase, with phase sizes."""
    rows = []
    for phase_key, phase_title in PHASE_SPEC:
        sub = work[work["ablett_phase"] == phase_key]
        vc = sub[column].value_counts()
        counts = np.array([int(vc.get(c, 0)) for c in categories], dtype=float)
        total = counts.sum()
        pcts = counts / total * 100 if total > 0 else np.zeros_like(counts)
        for category, n, pct in zip(categories, counts, pcts):
            rows.append({
                "ablett_phase": phase_title,
                key: labels.get(category, category),
                "n_alerts": int(n),
                "pct_within_phase": pct,
                "n_patients": sub["patient_id"].nunique(),
                "n_records": len(sub),
            })
    return rows


def high_confidence_summary(by_context: pd.DataFrame) -> pd.DataFrame:
    """Share of high-confidence alerts per day/night and weekday/weekend, from the panel c-d table."""
    is_high_conf = by_context["model_probability"] >= HIGH_CONFIDENCE_PCT
    rows = []
    for panel, column, groups in (("c", "time_of_day", ("Night", "Day")), ("d", "day_type", ("Weekday", "Weekend"))):
        for group in groups:
            mask = by_context[column] == group
            n, n_hc = int(mask.sum()), int((mask & is_high_conf).sum())
            rows.append({
                "panel": panel,
                "group": group,
                "n_high_conf": n_hc,
                "n_alerts": n,
                "pct_high_conf": round(100 * n_hc / n, 1) if n else np.nan,
            })
    return pd.DataFrame(rows)


def _log_high_confidence(by_context: pd.DataFrame) -> None:
    summary = high_confidence_summary(by_context)
    logger.info("Alerts with model probability >= %d%% (panels c, d; %d alerts):", HIGH_CONFIDENCE_PCT, len(by_context))
    for panel, sel in summary.groupby("panel", sort=False):
        parts = [
            f"{r['group']} {r['n_high_conf']}/{r['n_alerts']} ({r['pct_high_conf']:.1f}%)"
            for r in sel.to_dict("records")
        ]
        logger.info("  panel %s: %s", panel, " vs. ".join(parts))


def compute_source_data() -> dict[str, pd.DataFrame]:
    """The seven tables of panels b-h."""
    alerts, endpoints = read_cleaned()
    logger.info("Loaded %d alert records and %d patient endpoints", len(alerts), len(endpoints))
    awt = annotate_alerts(alerts, endpoints)
    tables: dict[str, pd.DataFrame] = {}

    # Panels c, d: model probability of every alert, tagged by day/night and weekday/weekend.
    dist = awt.dropna(subset=["model_probability"]).copy()
    dist["time_of_day"] = np.where(dist["time_of_day"].str.startswith("Night"), "Night", "Day")
    by_context = dist[["patient_id", "model_probability", "time_of_day", "day_type"]]
    tables["fig3cd_model_probability.csv"] = by_context
    _log_high_confidence(by_context)

    # Panel b: trajectories (rows in plot order) and alert events.
    tables.update(_trajectory_tables(alerts, endpoints))

    in_clinic_hours = (awt["hour"] >= 6) & (awt["hour"] < 16)

    # Panels e, f: labelled alerts (an unknown label counts as labelled but has no category).
    reasons = awt[(awt["reason_category"] != "Not labeled") & in_clinic_hours]
    tables["fig3e_alert_reasons_by_hour.csv"] = pd.DataFrame(
        _hourly_rows(reasons, "reason_category", REASON_ORDER, REASON_LABELS, "reason_category")
    )
    tables["fig3f_alert_reasons_by_ablett.csv"] = pd.DataFrame(
        _proportion_rows(reasons, "reason_category", REASON_ORDER, REASON_LABELS, "reason_category")
    )

    # Panels g, h: alerts with a recorded clinician response.
    responses = awt[awt["event_status"].notna() & in_clinic_hours]
    tables["fig3g_clinician_response_by_hour.csv"] = pd.DataFrame(
        _hourly_rows(responses, "event_status", RESPONSES, {}, "response")
    )
    tables["fig3h_clinician_response_by_ablett.csv"] = pd.DataFrame(
        _proportion_rows(responses, "event_status", RESPONSES, {}, "response")
    )
    for name, key in (
        ("fig3f_alert_reasons_by_ablett.csv", "reasons"),
        ("fig3h_clinician_response_by_ablett.csv", "responses"),
    ):
        sizes = tables[name].drop_duplicates("ablett_phase")
        logger.info(
            "Clinic-hour alerts with %s by Ablett phase: %s",
            key,
            ", ".join(
                f"{r['ablett_phase']} {r['n_records']} ({r['n_patients']} patients)" for r in sizes.to_dict("records")
            ),
        )
    return tables


# ---------------------------------------------------------------------------
# Plots: source-data tables -> panels
# ---------------------------------------------------------------------------


def _grade_segments(g_start: int, h23: float, h34: float) -> tuple[list[tuple[float, float, int]], list[float]]:
    """A patient's bar over 0-100 h as (start, end, grade) segments, and the transition times inside it."""
    segments: list[tuple[float, float, int]] = []
    ticks: list[float] = []
    current_x = 0
    if g_start == 2:
        end_2 = min(h23, X_MAX) if not pd.isna(h23) else X_MAX
        segments.append((0, end_2, 2))
        current_x = end_2
        if not pd.isna(h23) and h23 <= X_MAX:
            ticks.append(h23)
    if (g_start == 3) or (g_start == 2 and not pd.isna(h23) and h23 < X_MAX):
        start_3 = current_x
        end_3 = min(h34, X_MAX) if not pd.isna(h34) else X_MAX
        if end_3 > start_3:
            segments.append((start_3, end_3, 3))
            current_x = end_3
            if not pd.isna(h34) and h34 <= X_MAX:
                ticks.append(h34)
    if current_x < X_MAX:
        final_g = 4 if (g_start == 4 or not pd.isna(h34)) else (3 if (g_start == 3 or not pd.isna(h23)) else 2)
        segments.append((current_x, X_MAX, final_g))
    return segments, ticks


def _start_grade(row: pd.Series) -> int:
    return int(row["enrollment_ablett"]) if not pd.isna(row["enrollment_ablett"]) else 2


def _short_label(pid: str) -> str:
    """Patient number shown in panel b: the last part of the patient ID ("003-002" -> "2")."""
    return str(int(str(pid).split("-")[-1]))


def _style_left_spine_only(ax) -> None:
    for spine in ["top", "right", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color("black")
    ax.spines["left"].set_linewidth(1.0)


def _draw_alert_density(ax_kde, alert_hours: np.ndarray, x_grid: np.ndarray) -> None:
    """Gaussian KDE of the alert times (bandwidth factor 0.15), scaled to leave a 15% gap above the peak."""
    from scipy.stats import gaussian_kde

    if len(alert_hours) >= 2:
        with contextlib.suppress(Exception):  # e.g. a singular covariance; the row is left empty
            density = gaussian_kde(alert_hours, bw_method=0.15)(x_grid)
            ax_kde.fill_between(x_grid, density, color="black", alpha=0.15)
            ax_kde.plot(x_grid, density, color="black", linewidth=0.7, alpha=0.6)
    ax_kde.autoscale_view()
    y_top = ax_kde.get_ylim()[1]
    if y_top == 0:
        y_top = 1
    ax_kde.set_ylim(0, y_top * 1.15)
    ax_kde.margins(x=0, y=0)
    ax_kde.set_yticks([])
    ax_kde.set_ylabel("", rotation=0)
    _style_left_spine_only(ax_kde)


def plot_patient_trajectories(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel b: Ablett grade over the first 100 h per patient, with alert ticks and an alert density above."""
    trajectories = tables["fig3b_patient_trajectories.csv"].sort_values("row_order").reset_index(drop=True)
    events = tables["fig3b_alert_events.csv"]
    use_arial()

    n_patients = len(trajectories)
    fig, axes = plt.subplots(
        nrows=2 * n_patients,
        ncols=1,
        figsize=(8, 0.4 * n_patients),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 3] * n_patients, "hspace": 0.0},
    )
    x_grid = np.linspace(0, X_MAX, 500)

    for i, row in trajectories.iterrows():
        ax_kde, ax_traj = axes[2 * i], axes[2 * i + 1]
        pid = row["patient_id"]
        segments, _ = _grade_segments(_start_grade(row), row["ablett_2to3_hours"], row["ablett_3to4_hours"])
        for start, end, grade in segments:
            ax_traj.hlines(y=0.5, xmin=start, xmax=end, colors=ABLETT_COLORS[grade], linewidth=30, capstyle="butt")

        alert_hours = events.loc[events["patient_id"] == pid, "hours_since_enrollment"].to_numpy()
        if len(alert_hours) > 0:
            ax_traj.vlines(x=alert_hours, ymin=0, ymax=1, colors="black", linewidth=0.5, alpha=0.8, zorder=15)

        ax_traj.set_ylim(0, 1)
        ax_traj.margins(y=0)
        ax_traj.set_yticks([])
        ax_traj.set_ylabel(_short_label(pid), rotation=0, ha="right", va="center", fontsize=10)
        _style_left_spine_only(ax_traj)

        _draw_alert_density(ax_kde, alert_hours, x_grid)

        if i == n_patients - 1:
            ax_traj.spines["bottom"].set_visible(True)
            ax_traj.spines["bottom"].set_color("black")

    for ax in axes:
        ax.spines["right"].set_visible(False)
        ax.set_xlim(0, X_MAX)
        ax.tick_params(axis="x", which="both", length=0)
    axes[-1].tick_params(axis="x", which="both", length=4)
    axes[-1].set_xlabel("Hours since study enrollment", fontsize=11)
    fig.subplots_adjust(hspace=0.0, bottom=0.08)
    save_pdf_svg_png(fig, out_dir / "fig3b_patient_trajectories")


def _plot_model_probability(table: pd.DataFrame, column: str, groups: tuple[str, str], stem: Path) -> None:
    """eCDF (top) and density histogram (bottom, 30 bins) of the model probability in two groups."""
    use_arial()
    col = "model_probability"
    support = table[col].dropna()
    lo, hi = (0.0, 100.0) if support.empty else (float(support.min()), float(support.max()))
    data = [
        (table.loc[table[column] == group, col].dropna().sort_values().to_numpy(), group, color)
        for group, color in zip(groups, (C_ACCENT, C_BLUE))
    ]

    fig, (ax_ecdf, ax_hist) = plt.subplots(
        2, 1, figsize=(3.5, 3.2), sharex=True, gridspec_kw={"height_ratios": [1, 1], "hspace": 0.2}
    )
    for x, label, color in data:
        if len(x) == 0:
            continue
        y_ecdf = np.arange(1, len(x) + 1) / len(x)
        ax_ecdf.step(x, y_ecdf, where="post", label=f"{label} (n={len(x)})", color=color, linewidth=2)
    ax_ecdf.set_ylabel("eCDF")
    ax_ecdf.set_ylim(0, 1.02)
    ax_ecdf.set_xlim(left=lo, right=hi)
    ax_ecdf.spines["top"].set_visible(False)
    ax_ecdf.spines["right"].set_visible(False)
    ax_ecdf.grid(True, axis="both", linestyle="--", alpha=0.45)

    bin_edges = np.linspace(lo, hi, 30 + 1)
    for x, label, color in data:
        if len(x) == 0:
            continue
        ax_hist.hist(
            x,
            bins=bin_edges,
            density=True,
            alpha=0.45,
            color=color,
            edgecolor=color,
            linewidth=0.8,
            label=f"{label} (n={len(x)})",
        )
    ax_hist.set_xlabel("Model probability (%)")
    ax_hist.set_ylabel("Density")
    ax_hist.set_xlim(left=lo, right=hi)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.grid(True, axis="y", linestyle="--", alpha=0.45, zorder=0)

    # One legend below the histogram, with the eCDF lines as handles.
    handles, labels = ax_ecdf.get_legend_handles_labels()
    ax_hist.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.8), ncol=1, frameon=False)
    save_pdf_svg_png(fig, stem)


def plot_model_probability_day_night(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel c: model probabilities of alerts by day (07:00-18:59) vs. night."""
    _plot_model_probability(
        tables["fig3cd_model_probability.csv"],
        "time_of_day",
        ("Day", "Night"),
        out_dir / "fig3c_model_probability_day_night",
    )


def plot_model_probability_weekday_weekend(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel d: model probabilities of alerts on weekdays vs. weekends."""
    _plot_model_probability(
        tables["fig3cd_model_probability.csv"],
        "day_type",
        ("Weekday", "Weekend"),
        out_dir / "fig3d_model_probability_weekday_weekend",
    )


def _phase_sizes(proportions: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """{phase: (patients, records)} from a panel f or h table."""
    first = proportions.drop_duplicates("ablett_phase").set_index("ablett_phase")
    return {phase: (int(first.loc[phase, "n_patients"]), int(first.loc[phase, "n_records"])) for phase in PHASES}


# Layout of panels e-h. Margins and legend positions are given as fractions of a figure REFERENCE_HEIGHT_IN
# tall. The plots are then drawn a set height (the same for panels e, f and g, which sit side by side in the
# assembled figure), with the margins and legend offsets kept in inches.
REFERENCE_HEIGHT_IN = 4
SUBPLOT_TOP = 0.88  # matplotlib's default
AXES_HEIGHT_IN = 2.05  # panels e, f and g


def _fit_height(bottom: float, axes_height_in: float) -> tuple[float, float, float, float]:
    """(figure height, bottom, top, scale) for plots ``axes_height_in`` tall.

    ``bottom`` is the lower subplot margin at REFERENCE_HEIGHT_IN; ``scale`` converts other figure
    fractions (such as a legend position) from the reference to the new height.
    """
    height = axes_height_in + (bottom + 1 - SUBPLOT_TOP) * REFERENCE_HEIGHT_IN
    scale = REFERENCE_HEIGHT_IN / height
    return height, bottom * scale, 1 - (1 - SUBPLOT_TOP) * scale, scale


def _plot_hourly_lines(
    hourly_all: pd.DataFrame, sizes: dict, key: str, styles: dict[str, dict], bottom: float, legend_y: float
) -> plt.Figure:
    """Three plots (one per Ablett phase) of alert counts per clinic hour, one line per category.

    ``bottom`` (lower margin) and ``legend_y`` (legend position) are fractions of the reference height.
    """
    use_arial()
    categories = list(styles)
    height, bottom, top, scale = _fit_height(bottom, AXES_HEIGHT_IN)
    fig, axes = plt.subplots(1, 3, figsize=(9, height))
    fig.subplots_adjust(bottom=bottom, top=top, wspace=0.28)

    for ax, phase in zip(axes, PHASES):
        hourly = (
            hourly_all[hourly_all["ablett_phase"] == phase]
            .pivot(index="hour", columns=key, values="n_alerts")
            .reindex(index=CLINIC_HOURS, columns=categories, fill_value=0)
        )
        for category in categories:
            sty = styles[category]
            ax.plot(
                hourly.index,
                hourly[category],
                marker=sty["marker"],
                linestyle="-",
                label=category,
                linewidth=1.8,
                markersize=6,
                color=sty["color"],
            )
        n_pat, n_rec = sizes[phase]
        ax.set_title(f"{phase} ({n_pat} patients, {n_rec} alerts)")
        ax.set_xlabel("Hour of day", fontsize=11)
        ax.set_ylabel("Number of alerts", fontsize=11)
        ax.set_xticks(CLINIC_HOURS)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

    handles = [
        Line2D([0], [0], color=styles[c]["color"], lw=1.8, marker=styles[c]["marker"], markersize=6) for c in categories
    ]
    fig.legend(handles, categories, loc="lower center", bbox_to_anchor=(0.5, legend_y * scale), ncol=4, frameon=False)
    return fig


def plot_alert_reasons_by_hour(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel e: labelled alerts per clinic hour by reason, one plot per Ablett phase.

    The phase sizes in the titles come from the panel f table (same alerts).
    """
    fig = _plot_hourly_lines(
        tables["fig3e_alert_reasons_by_hour.csv"],
        _phase_sizes(tables["fig3f_alert_reasons_by_ablett.csv"]),
        "reason_category",
        REASON_LINE_STYLE,
        bottom=0.28,
        legend_y=0.05,
    )
    save_pdf_svg_png(fig, out_dir / "fig3e_alert_reasons_by_hour")


def plot_clinician_response_by_hour(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel g: alerts handled vs. ignored per clinic hour, one plot per Ablett phase.

    The phase sizes in the titles come from the panel h table (same alerts).
    """
    fig = _plot_hourly_lines(
        tables["fig3g_clinician_response_by_hour.csv"],
        _phase_sizes(tables["fig3h_clinician_response_by_ablett.csv"]),
        "response",
        RESPONSE_LINE_STYLE,
        bottom=0.22,
        legend_y=-0.05,
    )
    save_pdf_svg_png(fig, out_dir / "fig3g_clinician_response_by_hour")


def _annotate_bars(ax, bars, values) -> None:
    for bar, h in zip(bars, values):
        if h > 0:
            y = h + max(ax.get_ylim()[1] * 0.01, 0.5)
            ax.text(bar.get_x() + bar.get_width() / 2, y, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)


BARS_BOTTOM = 0.22  # lower margin of panels f and h, as a fraction of the reference height


def _plot_phase_bars(proportions: pd.DataFrame, key: str, categories: list[str], layout: dict, stem: Path) -> None:
    """Grouped bars (one per Ablett phase) of the share of each category within the phase.

    ``layout["legend_y"]`` is the legend position below the axes, in heights of the axes at the reference
    figure height. ``layout["axes_height_in"]`` draws the plot that tall; without it, the figure has the
    reference height.
    """
    use_arial()
    height, legend_y, adjust = REFERENCE_HEIGHT_IN, layout["legend_y"], {"bottom": BARS_BOTTOM}
    if "axes_height_in" in layout:
        legend_y *= (SUBPLOT_TOP - BARS_BOTTOM) * REFERENCE_HEIGHT_IN / layout["axes_height_in"]
        height, adjust["bottom"], adjust["top"], _ = _fit_height(BARS_BOTTOM, layout["axes_height_in"])
    values = (
        proportions.pivot(index=key, columns="ablett_phase", values="pct_within_phase")
        .reindex(index=categories, columns=PHASES)
        .to_numpy(dtype=float)
    )
    sizes = _phase_sizes(proportions)
    legend_labels = [f"{p} ({sizes[p][0]} patients, {sizes[p][1]} MedLog records)" for p in PHASES]

    x = np.arange(len(categories), dtype=float)
    bar_width = 0.22
    offsets = (np.arange(len(PHASES)) - (len(PHASES) - 1) / 2) * bar_width
    fig, ax = plt.subplots(figsize=(layout["width_in"], height))
    for j, phase in enumerate(PHASES):
        bars = ax.bar(
            x + offsets[j],
            values[:, j],
            bar_width,
            color=PHASE_COLORS[phase],
            edgecolor="black",
            linewidth=0.6,
            label=legend_labels[j],
            zorder=4,
        )
        _annotate_bars(ax, bars, values[:, j])

    ax.set_xticks(x)
    ax.set_xticklabels(layout["xticklabels"], fontsize=layout["xtick_fontsize"])
    ax.set_ylabel("Proportion of alerts within Ablett group (%)")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, legend_y), ncol=1, frameon=False, **layout["legend"])
    fig.subplots_adjust(**adjust)
    # The y label can be longer than the plot is tall: keep it whole in the export.
    save_pdf_svg_png(fig, stem, extra_artists=[ax.yaxis.label])


# Panel f is drawn as tall as panels e and g; panel h keeps the reference height.
REASON_BARS = {
    "width_in": 9,
    "axes_height_in": AXES_HEIGHT_IN,
    "xticklabels": [REASON_BAR_LABELS[r] for r in REASONS],
    "xtick_fontsize": 9,
    "legend_y": -0.18,
    "legend": {},
}
RESPONSE_BARS = {
    "width_in": 6,
    "xticklabels": RESPONSES,
    "xtick_fontsize": 10,
    "legend_y": -0.12,
    "legend": {"fontsize": 9},
}


def plot_alert_reasons_proportions(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel f: share of each alert reason within each Ablett phase (clinic hours, labelled alerts)."""
    _plot_phase_bars(
        tables["fig3f_alert_reasons_by_ablett.csv"],
        "reason_category",
        REASONS,
        REASON_BARS,
        out_dir / "fig3f_alert_reasons_by_ablett",
    )


def plot_clinician_response_proportions(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel h: share of alerts handled vs. ignored within each Ablett phase (clinic hours)."""
    _plot_phase_bars(
        tables["fig3h_clinician_response_by_ablett.csv"],
        "response",
        RESPONSES,
        RESPONSE_BARS,
        out_dir / "fig3h_clinician_response_by_ablett",
    )
