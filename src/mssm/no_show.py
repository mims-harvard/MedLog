"""Figure 5 (New York): the Mount Sinai patient attendance (no show) prediction model.

Analysis: the cached aggregates in ``data/mssm/cache/*.pkl`` are reshaped into one source-data table
per panel. The aggregates are computed at Mount Sinai from the de-identified encounter table, which
holds protected health information and is not available here. One MedLog record is one appointment,
scored by the last prediction made in the 24 h before it, and every confidence interval is a 95%
patient-level cluster bootstrap (500 resamples). The aggregates hold no counts, so the appointments
and patients per stratum of panels b-d (``STRATUM_COUNTS``) are added to those tables here.

Plots: each panel is drawn from its source-data table alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from src.figures.style import save_pdf_svg_png, use_arial

C_BLUE = "#6B8ABE"
C_ACCENT = "#203049"
C_GRAY = "#BFBFBF"
C_PURPLE = "#A03E99"
C_HEAT = "#D27F65"

# Severe weather event days (National Weather Service, New York City), by category.
EVENT_CATEGORIES = {
    "2025-06-19": "Severe thunderstorms",
    "2025-07-03": "Severe thunderstorms",
    "2025-07-08": "Severe thunderstorms",
    "2025-07-14": "Flash flooding",
    "2025-07-25": "Severe thunderstorms",
    "2025-07-31": "Flash flooding",
    "2025-08-13": "Severe thunderstorms",
    "2025-09-06": "Severe thunderstorms",
    "2025-09-07": "Severe thunderstorms",
    "2025-12-02": "Interior snow",
    "2025-12-13": "Winter storm",
    "2025-12-14": "Winter storm",
    "2025-12-23": "Interior snow",
    "2025-12-26": "Winter storm",
    "2025-12-27": "Winter storm",
}
CATEGORY_COLORS = {
    "Heat wave": C_HEAT,
    "Severe thunderstorms": C_ACCENT,
    "Flash flooding": C_BLUE,
    "Interior snow": C_PURPLE,
    "Winter storm": C_PURPLE,
    "Control": C_GRAY,
}
CATEGORY_ORDER = ["Heat wave", "Severe thunderstorms", "Flash flooding", "Interior snow", "Winter storm", "Control"]

# The whole of June counts as the heat wave; its row in the weather table is the monthly average.
HEAT_WAVE_LABEL = "June (average)"

# x-axis order of the stratified panels (the cached aggregates are sorted alphabetically).
STRATUM_ORDERS = {
    "Appointment_Changed": ["Yes", "No"],
    "Patient_Called": ["Yes", "No"],
    "time_of_day": ["Morning", "Afternoon", "Evening", "Night"],
}

# Source table of each stratified panel -> (cached aggregate, stratifying column).
STRATIFIED_PANELS = {
    "fig5b_time_of_day.csv": ("time_of_day.pkl", "time_of_day"),
    "fig5c_appointment_changed.csv": ("appt_changed.pkl", "Appointment_Changed"),
    "fig5d_patient_contacted.csv": ("patient_called.pkl", "Patient_Called"),
}

# Appointments (MedLog records) in the analysis; every stratified panel splits all of them.
TOTAL_RECORDS = 2_914_264

# Appointments and patients per stratum of panels b-d, as counted at Mount Sinai (panel b: appointments
# only). A patient with appointments in both strata of a panel counts in both, so the patients of a panel
# sum to more than the 791,319 patients of the cohort.
STRATUM_COUNTS: dict[str, dict[str, dict[str, int]]] = {
    "fig5b_time_of_day.csv": {
        "Morning": {"n_records": 2_600_145},
        "Afternoon": {"n_records": 201_370},
        "Evening": {"n_records": 2_122},
        "Night": {"n_records": 110_627},
    },
    "fig5c_appointment_changed.csv": {
        "Yes": {"n_records": 2_911_457, "n_patients": 791_155},
        "No": {"n_records": 2_807, "n_patients": 2_356},
    },
    "fig5d_patient_contacted.csv": {
        "Yes": {"n_records": 2_245_374, "n_patients": 716_986},
        "No": {"n_records": 668_890, "n_patients": 291_315},
    },
}


# ---------------------------------------------------------------------------
# Analysis: cached aggregates -> source-data tables
# ---------------------------------------------------------------------------


def _cache_dir() -> Path:
    from src.config import conf

    return Path(conf.mssm.cache_dir)


def _read_pickle(name: str):
    path = _cache_dir() / name
    if not path.exists():
        from src.figures import SourceDataUnavailableError

        raise SourceDataUnavailableError(  # noqa: TRY003
            f"{path} is missing; the New York aggregates are computed at Mount Sinai from the de-identified "
            "encounter table, which is not available here"
        )
    return pd.read_pickle(path)  # noqa: S301


def with_stratum_counts(name: str, table: pd.DataFrame) -> pd.DataFrame:
    """Append the ``STRATUM_COUNTS`` columns of a panel b-d table, after checking its strata and record total."""
    counts = pd.DataFrame.from_dict(STRATUM_COUNTS[name], orient="index")
    if set(counts.index) != set(table["stratum"]):
        raise ValueError(  # noqa: TRY003
            f"{name}: counts are for strata {sorted(counts.index)}, the table has {sorted(table['stratum'])}"
        )
    if int(counts["n_records"].sum()) != TOTAL_RECORDS:
        raise ValueError(f"{name}: the records per stratum sum to {counts['n_records'].sum():,}, not {TOTAL_RECORDS:,}")  # noqa: TRY003
    return table.join(counts, on="stratum")


def compute_source_data() -> dict[str, pd.DataFrame]:
    """One table per panel. CI columns are absolute bounds (value -/+ the cached error-bar half-widths)."""
    tables: dict[str, pd.DataFrame] = {}

    # Panel a: ROC curve, false and true positive rate per threshold plus the scalar AUROC.
    roc = _read_pickle("roc_curve.pkl")
    tables["fig5a_roc_curve.csv"] = pd.DataFrame({
        "false_positive_rate": roc["fpr"],
        "true_positive_rate": roc["tpr"],
        "auroc": roc["auroc"],
    })

    # Panels b-d: predicted vs. observed no show rate by time of day, appointment change and outreach call.
    for name, (pkl, x_col) in STRATIFIED_PANELS.items():
        d = _read_pickle(pkl).copy()
        d[x_col] = pd.Categorical(d[x_col], categories=STRATUM_ORDERS[x_col], ordered=True)
        d = d.sort_values(x_col)
        table = pd.DataFrame({
            "stratum": d[x_col].astype(str),
            "predicted_no_show_rate": d["mean_prob"].to_numpy(),
            "predicted_ci_lower": (d["mean_prob"] - d["prob_lower"]).to_numpy(),
            "predicted_ci_upper": (d["mean_prob"] + d["prob_upper"]).to_numpy(),
            "observed_no_show_rate": d["true_rate"].to_numpy(),
            "observed_ci_lower": (d["true_rate"] - d["nsr_lower"]).to_numpy(),
            "observed_ci_upper": (d["true_rate"] + d["nsr_upper"]).to_numpy(),
        })
        tables[name] = with_stratum_counts(name, table)

    # Panels e-f: weather, relative to the "Normal Day" baseline (not a weather event day, not in June,
    # not a control day). By condition, and per event or control day.
    ref = _read_pickle("weather_normal_reference.pkl")
    normal_auroc, normal_nsr = ref["normal_auroc"], ref["normal_nsr"]

    wr = _read_pickle("weather_results.pkl").copy()
    tables["fig5ef_weather_by_condition.csv"] = pd.DataFrame({
        "condition": wr["label"],
        "auroc": wr["auroc"],
        "auroc_ci_lower": wr["auroc"] - wr["auroc_lower"],
        "auroc_ci_upper": wr["auroc"] + wr["auroc_upper"],
        "observed_no_show_rate": wr["base_rate"],
        "observed_ci_lower": wr["base_rate"] - wr["nsr_lower"],
        "observed_ci_upper": wr["base_rate"] + wr["nsr_upper"],
        "delta_auroc_vs_normal": wr["auroc"] - normal_auroc,
        "delta_no_show_vs_normal": wr["base_rate"] - normal_nsr,
        "n": wr["n"],
    })

    # The heat wave month is plotted as one point next to the event days. It is not among the
    # individual days, so its row is taken from the table by condition.
    ind = _read_pickle("weather_individual_days.pkl").copy()
    hw = wr.set_index("label").loc["Heat Wave Month"]
    heat_row = pd.DataFrame([
        {
            "date": HEAT_WAVE_LABEL,
            "type": "Weather Event",
            "auroc": hw["auroc"],
            "auroc_lower": hw["auroc_lower"],
            "auroc_upper": hw["auroc_upper"],
            "base_rate": hw["base_rate"],
            "nsr_lower": hw["nsr_lower"],
            "nsr_upper": hw["nsr_upper"],
            "n": int(hw["n"]),
        }
    ])
    ind = pd.concat([heat_row, ind], ignore_index=True)
    tables["fig5ef_weather_by_day.csv"] = pd.DataFrame({
        "date": ind["date"],
        "type": ind["type"],
        "auroc": ind["auroc"],
        "auroc_ci_lower": ind["auroc"] - ind["auroc_lower"],
        "auroc_ci_upper": ind["auroc"] + ind["auroc_upper"],
        "observed_no_show_rate": ind["base_rate"],
        "observed_ci_lower": ind["base_rate"] - ind["nsr_lower"],
        "observed_ci_upper": ind["base_rate"] + ind["nsr_upper"],
        "delta_auroc_vs_normal": ind["auroc"] - normal_auroc,
        "delta_no_show_vs_normal": ind["base_rate"] - normal_nsr,
        "n": ind["n"],
    })
    return tables


# ---------------------------------------------------------------------------
# Plots: source-data tables -> panels
# ---------------------------------------------------------------------------


def _style_axes(ax) -> None:
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_roc_curve(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel a: ROC curve across all records."""
    roc = tables["fig5a_roc_curve.csv"]
    auroc = roc["auroc"].iloc[0]
    use_arial()

    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.plot(
        roc["false_positive_rate"],
        roc["true_positive_rate"],
        color=C_BLUE,
        linewidth=2,
        label=f"AUROC = {auroc:.3f}",
    )
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False positive rate", fontsize=10)
    ax.set_ylabel("True positive rate", fontsize=10)
    ax.tick_params(axis="both", labelsize=9)
    _style_axes(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    save_pdf_svg_png(fig, out_dir / "fig5a_roc_curve")


def _plot_predicted_vs_observed(table: pd.DataFrame, xlabel: str, stem: Path) -> None:
    """Side-by-side bars of the mean predicted and the observed no show rate per stratum, with 95% CIs."""
    use_arial()
    x = np.arange(len(table))
    width = 0.38
    predicted = table["predicted_no_show_rate"]
    observed = table["observed_no_show_rate"]

    fig, ax = plt.subplots(figsize=(3.25, 4))
    ax.bar(
        x - width / 2,
        predicted,
        width,
        yerr=[predicted - table["predicted_ci_lower"], table["predicted_ci_upper"] - predicted],
        capsize=3,
        color=C_BLUE,
        edgecolor="black",
        linewidth=0.6,
        label="Predicted",
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        observed,
        width,
        yerr=[observed - table["observed_ci_lower"], table["observed_ci_upper"] - observed],
        capsize=3,
        color=C_ACCENT,
        edgecolor="black",
        linewidth=0.6,
        label="Observed",
        zorder=3,
    )
    ax.set_ylabel("No show rate", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(table["stratum"], fontsize=9)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xlabel(xlabel, fontsize=10)
    _style_axes(ax)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, fontsize=9)
    fig.tight_layout()
    save_pdf_svg_png(fig, stem)


def plot_time_of_day(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel b: by appointment time of day."""
    _plot_predicted_vs_observed(tables["fig5b_time_of_day.csv"], "Time of day", out_dir / "fig5b_time_of_day")


def plot_appointment_changed(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel c: by whether the appointment was modified after the initial scheduling."""
    _plot_predicted_vs_observed(
        tables["fig5c_appointment_changed.csv"], "Appointment changed", out_dir / "fig5c_appointment_changed"
    )


def plot_patient_contacted(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel d: by whether a patient outreach call was documented."""
    _plot_predicted_vs_observed(
        tables["fig5d_patient_contacted.csv"], "Patient contacted", out_dir / "fig5d_patient_contacted"
    )


def _fmt_event_date(date_str: str) -> str:
    return pd.to_datetime(date_str).strftime("%B %-d")


def _legend_label(category: str) -> str:
    if category in ("Interior snow", "Winter storm"):
        return "Winter storm or interior snow"
    if category == "Control":
        return "Randomly sampled day"
    return category


def _weather_rows(days: pd.DataFrame) -> pd.DataFrame:
    """Plot rows in order: the heat wave month, the event days by date, then the control days by date."""
    heat = days[days["date"] == HEAT_WAVE_LABEL].assign(category="Heat wave", label=HEAT_WAVE_LABEL)
    events = days[(days["type"] == "Weather Event") & (days["date"] != HEAT_WAVE_LABEL)].sort_values("date")
    events = events.assign(category=events["date"].map(EVENT_CATEGORIES), label=events["date"].map(_fmt_event_date))
    controls = days[days["type"] == "Control"].sort_values("date")
    controls = controls.assign(category="Control", label=controls["date"].map(_fmt_event_date))
    rows = pd.concat([heat, events, controls], ignore_index=True)
    rows["color"] = rows["category"].map(CATEGORY_COLORS)
    return rows


def plot_weather_event_deltas(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panels e-f: change in observed no show rate (e) and AUROC (f) per severe weather day, vs. normal days."""
    days = tables["fig5ef_weather_by_day.csv"]
    normal = tables["fig5ef_weather_by_condition.csv"].set_index("condition").loc["Normal Day"]
    normal_auroc, normal_nsr = normal["auroc"], normal["observed_no_show_rate"]
    use_arial()

    df = _weather_rows(days)
    # Error-bar half-widths around each delta (the CIs of the day's own rate and AUROC).
    half_widths = {
        "delta_no_show_vs_normal": (
            df["observed_no_show_rate"] - df["observed_ci_lower"],
            df["observed_ci_upper"] - df["observed_no_show_rate"],
        ),
        "delta_auroc_vs_normal": (df["auroc"] - df["auroc_ci_lower"], df["auroc_ci_upper"] - df["auroc"]),
    }

    n_severe = int((df["category"] != "Control").sum())  # heat wave + event days
    y = np.arange(len(df), dtype=float)
    y[n_severe:] += 1.0  # one-row gap before the control days

    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True, gridspec_kw={"width_ratios": [4, 4, 1.5]})
    for ax, xcol, xlabel in [
        (axes[0], "delta_no_show_vs_normal", "Δ no show rate (weather event day — normal day)"),
        (axes[1], "delta_auroc_vs_normal", "Δ AUROC (weather event day — normal day)"),
    ]:
        lo, hi = half_widths[xcol]
        ax.errorbar(
            df[xcol], y, xerr=[lo.fillna(0), hi.fillna(0)], fmt="none", ecolor="gray", elinewidth=1, capsize=3, zorder=2
        )
        ax.scatter(df[xcol], y, s=30, c=df["color"], edgecolor="black", linewidth=0.6, zorder=3)
        ax.axvline(0, color="black", linestyle="--", linewidth=1.8, alpha=0.8, zorder=1)
        ax.set_xlabel(xlabel, fontsize=10)
        _style_axes(ax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.tick_params(axis="both", labelsize=9)

    # Third column: number of records per row.
    axes[2].set_xticks([])
    axes[2].set_xlim(0, 1)
    for side in ("top", "right", "left", "bottom"):
        axes[2].spines[side].set_visible(False)
    axes[2].tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    axes[2].tick_params(axis="y", which="both", left=False)
    for i, n in enumerate(df["n"]):
        axes[2].text(0.1, y[i], f"$n$={int(n):,}", ha="left", va="center", fontsize=9)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df["label"], fontsize=9)
    axes[0].invert_yaxis()

    seen: set[str] = set()
    legend_entries = []
    for category in CATEGORY_ORDER:
        if category not in df["category"].unique():
            continue
        label = _legend_label(category)
        if label not in seen:
            legend_entries.append((label, CATEGORY_COLORS[category]))
            seen.add(label)
    patch_handles = [Patch(facecolor=c, edgecolor="black", linewidth=0.6, label=lab) for lab, c in legend_entries]
    normal_handle = Line2D(
        [0],
        [0],
        color="black",
        linestyle="--",
        linewidth=1.8,
        alpha=0.8,
        label=(
            f"Days without severe weather events (average no show rate = {normal_nsr:.3f}, "
            f"average AUROC = {normal_auroc:.3f})"
        ),
    )
    patch_legend = fig.legend(
        handles=patch_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.06),
        ncol=len(patch_handles),
        frameon=False,
        fontsize=9,
    )
    fig.add_artist(patch_legend)
    fig.legend(
        handles=[normal_handle], loc="lower center", bbox_to_anchor=(0.5, 0.00), ncol=1, frameon=False, fontsize=9
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save_pdf_svg_png(fig, out_dir / "fig5ef_weather_event_deltas")
