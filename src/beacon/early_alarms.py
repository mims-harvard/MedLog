"""Figure 2b-d (Bern, BEACON): alarm burden in the first 72 h after ICU admission.

Analysis (``compute_source_data``): every MedLog record (one five-minute BEACON prediction) of the first
72 h after admission is assigned to a 1-h bin. Patients are grouped per alarm type by whether they had the
matching organ failure at any time during the stay (``Dynamic_CircFailure_Event`` for circulatory,
``Dynamic_RespFailure_mid_Event`` for respiratory alarms). A patient-level bootstrap (500 resamples of the
group's patients, seed 42) gives the summed alarm count per bin of each group, and from it the alarms per
patient in the first 72 h (panel b), the share of those alarms that fire in the first hour (panel c) and
the hourly count of circulatory alarms (panel d), each with a 95% percentile interval. The alarm counts
quoted in the Bern results are logged.

Plots: each panel is drawn from its source-data table alone.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CUTOFF_DAYS = 3  # analysis window: first 3 days after admission
BIN_HOURS = 1  # width of each time bin in hours
N_BOOTSTRAP = 500  # bootstrap iterations for CI estimation
CI_ALPHA = 0.95  # confidence interval level
EARLY_WINDOW_HOURS = 1  # window for the early-alarm summary (h)
CUTOFF_HOURS = CUTOFF_DAYS * 24

# Each alarm type is paired with its clinically matched event label, so that the groups capture the
# patients who ever experienced the corresponding failure.
CIRC_ALARM_COL = "circ_alarm"
RESP_ALARM_COL = "resp_alarm"
CIRC_EVENT_COL = "Dynamic_CircFailure_Event"
RESP_EVENT_COL = "Dynamic_RespFailure_mid_Event"
COLUMNS = ["patient_id", "datetime", "rel_datetime", CIRC_ALARM_COL, RESP_ALARM_COL, CIRC_EVENT_COL, RESP_EVENT_COL]

ALARMS = [("circ", "Circulatory"), ("resp", "Respiratory")]
GROUPS = [("no_event", "Without organ failure"), ("event", "With organ failure")]

_LO_PCT = (1 - CI_ALPHA) / 2 * 100
_HI_PCT = (1 + CI_ALPHA) / 2 * 100


# ---------------------------------------------------------------------------
# Analysis: assembled.parquet -> source-data tables
# ---------------------------------------------------------------------------


def bootstrap_alarm_counts(
    df: pd.DataFrame,
    alarm_col: str,
    event_group_col: str,
    group_val: bool,
    all_bins: list,
    n_bootstrap: int = 500,
    alpha: float = 0.95,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Bootstrap the patient-level alarm counts per time bin.

    Each iteration samples the group's patients with replacement and sums their per-bin alarm counts. A
    patient's counts are drawn as a unit, so the cross-bin correlation is preserved and any aggregation
    over bins can use the joint bootstrap distribution ``boot_totals`` (n_bootstrap x n_bins).

    Returns (mean, lo, hi, n_patients, boot_totals): per-bin bootstrap mean and percentile interval.
    """
    group_df = df[df[event_group_col] == group_val].copy()
    patients = group_df["patient_id"].unique()
    n_patients = len(patients)

    # Per-patient alarm sums per bin (patients absent in a bin contribute 0): (n_patients, n_bins)
    pat_bin_counts = (
        group_df.assign(**{alarm_col: group_df[alarm_col].astype(int)})
        .groupby(["patient_id", "bin"])[alarm_col]
        .sum()
        .unstack(fill_value=0)
        .reindex(columns=all_bins, fill_value=0)
    )
    pat_bin_counts = pat_bin_counts.reindex(patients, fill_value=0)
    counts_matrix = pat_bin_counts.values

    rng = np.random.default_rng(seed)
    boot_totals = np.zeros((n_bootstrap, len(all_bins)))
    for i in range(n_bootstrap):
        idx = rng.integers(0, n_patients, size=n_patients)
        boot_totals[i] = counts_matrix[idx].sum(axis=0)

    mean = boot_totals.mean(axis=0)
    lo = np.percentile(boot_totals, (1 - alpha) / 2 * 100, axis=0)
    hi = np.percentile(boot_totals, (1 + alpha) / 2 * 100, axis=0)
    return mean, lo, hi, n_patients, boot_totals


def _prepare(assembled: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Records of the first 72 h with their 1-h bin, and the patients' outcome groups."""
    assembled["hours_since_admission"] = assembled["rel_datetime"].astype(float) / 3600.0
    df = assembled[assembled["hours_since_admission"].between(0, CUTOFF_HOURS)].copy()
    df["bin"] = (df["hours_since_admission"] // BIN_HOURS).astype(int)  # 0 = first BIN_HOURS hours
    all_bins = list(range(CUTOFF_HOURS // BIN_HOURS))

    # Outcome groups from the full stay
    circ_event_pids = set(assembled.loc[assembled[CIRC_EVENT_COL].astype(float) == 1.0, "patient_id"].unique())
    resp_event_pids = set(assembled.loc[assembled[RESP_EVENT_COL].astype(float) == 1.0, "patient_id"].unique())
    df["circ_event_group"] = df["patient_id"].isin(circ_event_pids)
    df["resp_event_group"] = df["patient_id"].isin(resp_event_pids)
    df[CIRC_ALARM_COL] = df[CIRC_ALARM_COL].fillna(False).astype(bool)
    df[RESP_ALARM_COL] = df[RESP_ALARM_COL].fillna(False).astype(bool)

    n_total = df["patient_id"].nunique()
    n_circ_ev = df[df["circ_event_group"]]["patient_id"].nunique()
    n_resp_ev = df[df["resp_event_group"]]["patient_id"].nunique()
    logger.info(
        "Patients in analysis window: %d; circulatory failure %d (%.0f%%), no circulatory failure %d (%.0f%%); "
        "respiratory failure %d (%.0f%%), no respiratory failure %d (%.0f%%)",
        n_total,
        n_circ_ev,
        100 * n_circ_ev / n_total,
        n_total - n_circ_ev,
        100 * (n_total - n_circ_ev) / n_total,
        n_resp_ev,
        100 * n_resp_ev / n_total,
        n_total - n_resp_ev,
        100 * (n_total - n_resp_ev) / n_total,
    )
    logger.info(
        "Alarms in the window: %s circulatory, %s respiratory",
        f"{df[CIRC_ALARM_COL].sum():,}",
        f"{df[RESP_ALARM_COL].sum():,}",
    )
    return df, all_bins


def _bootstrap_groups(df: pd.DataFrame, all_bins: list[int]) -> dict[str, dict]:
    """Bootstrap of every (alarm type, outcome group)."""
    t0 = time.time()
    results = {}
    for alarm_col, event_col, label in [
        (CIRC_ALARM_COL, "circ_event_group", "circ"),
        (RESP_ALARM_COL, "resp_event_group", "resp"),
    ]:
        for group_val, group_label in [(True, "event"), (False, "no_event")]:
            mean, lo, hi, n_pat, boot_totals = bootstrap_alarm_counts(
                df,
                alarm_col=alarm_col,
                event_group_col=event_col,
                group_val=group_val,
                all_bins=all_bins,
                n_bootstrap=N_BOOTSTRAP,
                alpha=CI_ALPHA,
            )
            key = f"{label}_{group_label}"
            results[key] = {"mean": mean, "lo": lo, "hi": hi, "n_patients": n_pat, "boot_totals": boot_totals}
            logger.info(
                "  bootstrap %s: n=%d, peak mean=%.1f, elapsed %.1f s", key, n_pat, mean.max(), time.time() - t0
            )
    return results


def _panel_tables(results: dict[str, dict], early_bin_indices: list[int]) -> dict[str, pd.DataFrame]:
    """Plotted values of panels b (alarms per patient), c (first-hour share) and d (hourly circulatory alarms)."""
    rows_b, rows_c, rows_d = [], [], []
    for a_key, a_lab in ALARMS:
        for g_key, g_lab in GROUPS:
            r = results[f"{a_key}_{g_key}"]
            n = r["n_patients"]
            bt = r["boot_totals"]  # (n_bootstrap, n_bins)
            boot_total = bt.sum(axis=1)
            boot_early = bt[:, early_bin_indices].sum(axis=1)
            per_pt = boot_total / n
            pct = np.where(boot_total > 0, boot_early / boot_total * 100, np.nan)
            # panel b: mean alarms per patient over the observation window
            rows_b.append({
                "alarm": a_lab,
                "group": g_lab,
                "n_patients": n,
                "alarms_per_patient_mean": per_pt.mean(),
                "ci_lo": np.percentile(per_pt, _LO_PCT),
                "ci_hi": np.percentile(per_pt, _HI_PCT),
            })
            # panel c: share of the alarms within the first EARLY_WINDOW_HOURS h
            rows_c.append({
                "alarm": a_lab,
                "group": g_lab,
                "n_patients": n,
                "early_alarm_pct_mean": np.nanmean(pct),
                "ci_lo": np.nanpercentile(pct, _LO_PCT),
                "ci_hi": np.nanpercentile(pct, _HI_PCT),
            })
            # panel d: per-bin count of circulatory alarms over the first CUTOFF_HOURS h
            if a_key != "circ":
                continue
            for b, (m, lo, hi) in enumerate(zip(r["mean"], r["lo"], r["hi"])):
                rows_d.append({
                    "alarm": a_lab,
                    "group": g_lab,
                    "n_patients": n,
                    "hours_since_admission": b * BIN_HOURS,
                    "alarm_count_mean": m,
                    "ci_lo": lo,
                    "ci_hi": hi,
                })
    return {
        "fig2b_alarms_per_patient.csv": pd.DataFrame(rows_b),
        "fig2c_first_hour_alarm_share.csv": pd.DataFrame(rows_c),
        "fig2d_hourly_alarms.csv": pd.DataFrame(rows_d),
    }


def _log_alarm_counts(
    assembled: pd.DataFrame, win: pd.DataFrame, early_bin_indices: list[int], results: dict[str, dict]
) -> None:
    """Alarm counts quoted in the results: exact counts per alarm type and group.

    Two estimators of the first-hour share: the point estimate (pooled first-hour alarms / alarms in the
    first 72 h) and the bootstrap mean of that ratio (what panel c plots). Panel b counts the first 72 h
    only; the whole-stay rate is given for comparison.
    """
    rows_txt = []
    for alarm_col, a_key, a_lab, ev_col in [
        (CIRC_ALARM_COL, "circ", "Circulatory", "circ_event_group"),
        (RESP_ALARM_COL, "resp", "Respiratory", "resp_event_group"),
    ]:
        for g_key, g_lab, g_mask in [
            ("all", "all patients", pd.Series(True, index=win.index)),
            ("event", "with organ failure", win[ev_col]),
            ("no_event", "without organ failure", ~win[ev_col]),
        ]:
            w = win[g_mask]
            n_pat = w["patient_id"].nunique()
            total, first = int(w[alarm_col].sum()), int(w.loc[w["bin"].isin(early_bin_indices), alarm_col].sum())
            stay_pat = assembled["patient_id"].isin(w["patient_id"].unique())
            row = {
                "alarm": a_lab,
                "group": g_lab,
                "patients": n_pat,
                "alarms_first_h": first,
                "alarms_72h": total,
                "first_h_share_point": 100 * first / total,
                "alarms_per_patient_72h_point": total / n_pat,
                "alarms_per_patient_stay": assembled.loc[stay_pat, alarm_col].fillna(False).astype(bool).sum() / n_pat,
            }
            if g_key != "all":
                bt = results[f"{a_key}_{g_key}"]["boot_totals"]
                pct = np.where(bt.sum(1) > 0, bt[:, early_bin_indices].sum(1) / bt.sum(1) * 100, np.nan)
                row.update(
                    first_h_share_boot_mean=np.nanmean(pct),
                    first_h_share_ci_lo=np.nanpercentile(pct, _LO_PCT),
                    first_h_share_ci_hi=np.nanpercentile(pct, _HI_PCT),
                )
            rows_txt.append(row)
    numbers_bcd = pd.DataFrame(rows_txt)
    logger.info(
        "Alarm counts, Fig. 2b-d:\n%s\nfirst hour = %.1f%% of the first %d h",
        numbers_bcd.to_string(index=False, float_format=lambda v: f"{v:.2f}"),
        100 * len(early_bin_indices) * BIN_HOURS / CUTOFF_HOURS,
        CUTOFF_HOURS,
    )


def compute_source_data() -> dict[str, pd.DataFrame]:
    """Source data of Fig. 2b-d, from the BEACON records."""
    from src.beacon.data import load_assembled

    assembled = load_assembled(COLUMNS)
    assembled["datetime"] = pd.to_datetime(assembled["datetime"], utc=True)
    logger.info(
        "assembled: %s records, %d patients, %s to %s; rel_datetime %.1f to %.1f h",
        f"{len(assembled):,}",
        assembled["patient_id"].nunique(),
        assembled["datetime"].min().date(),
        assembled["datetime"].max().date(),
        assembled["rel_datetime"].min() / 3600,
        assembled["rel_datetime"].max() / 3600,
    )

    df, all_bins = _prepare(assembled)
    results = _bootstrap_groups(df, all_bins)
    # Bin k covers [k * BIN_HOURS, (k + 1) * BIN_HOURS); the early window holds the complete bins only.
    early_bin_indices = [b for b in all_bins if (b + 1) * BIN_HOURS <= EARLY_WINDOW_HOURS]
    tables = _panel_tables(results, early_bin_indices)

    win = df[df["bin"].isin(all_bins)]  # records entering the bootstrap (bins 0 to 71)
    _log_alarm_counts(assembled, win, early_bin_indices, results)
    return tables


# ---------------------------------------------------------------------------
# Plots: source-data tables -> panels
# ---------------------------------------------------------------------------

# Group names in the source data -> legend labels of the panels
GROUP_LABELS = {
    "Without organ failure": "Patients without organ failure",
    "With organ failure": "Patients with organ failure",
}
PLOT_GROUPS = ["Patients without organ failure", "Patients with organ failure"]
COLORS = {"Patients without organ failure": "#507DBC", "Patients with organ failure": "#011936"}


def panel_rows(panel: pd.DataFrame, value_col: str) -> list[dict]:
    """One dict per (alarm, group) in plotting order: alarm type, then without/with organ failure."""
    rows = []
    for alarm_label in ["Circulatory", "Respiratory"]:
        for group in ["Without organ failure", "With organ failure"]:
            r = panel[(panel["alarm"] == alarm_label) & (panel["group"] == group)].iloc[0]
            rows.append({
                "alarm": alarm_label,
                "group": GROUP_LABELS[group],
                "n_patients": int(r["n_patients"]),
                "mean": r[value_col],
                "lo": r["ci_lo"],
                "hi": r["ci_hi"],
            })
    return rows


def _alarms_per_patient_figure(panel_b, alarm_label, x_label):
    """Panel b for one alarm type."""
    import matplotlib.pyplot as plt

    alarm_data = [d for d in panel_rows(panel_b, "alarms_per_patient_mean") if d["alarm"] == alarm_label]
    width = 0.3
    fig, ax = plt.subplots(figsize=(2, 2.5))
    x = np.array([0])
    for i, group_label in enumerate(PLOT_GROUPS):
        d = next(dd for dd in alarm_data if dd["group"] == group_label)
        yerr = [[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]]
        offset = (i - 0.5) * width
        ax.bar(
            x + offset,
            d["mean"],
            width,
            yerr=yerr,
            capsize=4,
            color=COLORS[group_label],
            edgecolor="black",
            linewidth=0.8,
            alpha=0.9,
        )
    ax.set_xticks([0])
    ax.set_xticklabels([x_label], fontsize=10)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Alarms per patient\n(MedLog fields #4, #7)", fontsize=11, fontweight="bold")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    plt.tight_layout()
    return fig


def _early_alarm_fraction_figure(panel_c):
    """Panel c."""
    import matplotlib.pyplot as plt

    plot_data = panel_rows(panel_c, "early_alarm_pct_mean")
    alarm_labels = ["Circulatory alarm", "Respiratory alarm"]
    x = np.arange(len(alarm_labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(3, 2.5))
    for i, group_label in enumerate(PLOT_GROUPS):
        group_data = [d for d in plot_data if d["group"] == group_label]
        means = [d["mean"] for d in group_data]
        yerr = [
            [d["mean"] - d["lo"] for d in group_data],
            [d["hi"] - d["mean"] for d in group_data],
        ]
        offset = (i - 0.5) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=yerr,
            capsize=4,
            label=group_label,
            color=COLORS[group_label],
            edgecolor="black",
            linewidth=0.8,
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(alarm_labels, fontsize=10)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Alarms in first hour (%)", fontsize=11, fontweight="bold")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


def plot_early_alarm_fraction(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Fig. 2c: share of the first-72-h alarms in the first hour (bootstrap mean, 95% CI), and the legend
    shared by panels b and c as a separate figure."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from src.beacon.style import save_all, use_font

    use_font()
    fig = _early_alarm_fraction_figure(tables["fig2c_first_hour_alarm_share.csv"])
    save_all(fig, out_dir / "fig2c_first_hour_alarm_share")
    plt.close(fig)

    fig_leg = plt.figure(figsize=(3.2, 0.5))
    handles = [Patch(facecolor=COLORS[g], edgecolor="black", linewidth=0.8, alpha=0.9) for g in PLOT_GROUPS]
    fig_leg.legend(handles, PLOT_GROUPS, loc="center left", frameon=False, fontsize=10, ncol=1, handlelength=2.2)
    save_all(fig_leg, out_dir / "fig2bc_legend")
    plt.close(fig_leg)


def plot_alarms_per_patient(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Fig. 2b: alarms per patient in the first 72 h by outcome group, one panel per alarm type (independent y-axes)."""
    import matplotlib.pyplot as plt

    from src.beacon.style import save_all, use_font

    panel_b = tables["fig2b_alarms_per_patient.csv"]
    use_font()
    for alarm_label, x_label in [("Circulatory", "Circulatory alarm"), ("Respiratory", "Respiratory alarm")]:
        fig = _alarms_per_patient_figure(panel_b, alarm_label, x_label)
        save_all(fig, out_dir / f"fig2b_alarms_per_patient_{alarm_label.lower()}")
        plt.close(fig)
    logger.info(
        "Fig. 2b patients: %s",
        "; ".join(
            f"{r['alarm']}, {r['group']}: n={r['n_patients']}" for r in panel_rows(panel_b, "alarms_per_patient_mean")
        ),
    )


def plot_hourly_alarms(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Fig. 2d: summed circulatory alarms per hour after admission (bootstrap mean, 95% CI), first 6 h and
    the full 72 h on the same y-axis.

    The bracket that marks the suppression policy over the first hour is an annotation of the assembled
    figure and is not drawn here.
    """
    import matplotlib.pyplot as plt

    from src.beacon.style import save_all, use_font

    panel_d = tables["fig2d_hourly_alarms.csv"]
    use_font()
    circ_colors = {"no_event": "#507DBC", "event": "#011936"}
    circ_labels = {
        "no_event": "Without circulatory failure",
        "event": "With circulatory failure",
    }
    circ_d = {
        g_key: panel_d[(panel_d["alarm"] == "Circulatory") & (panel_d["group"] == g)].sort_values(
            "hours_since_admission"
        )
        for g_key, g in [("no_event", "Without organ failure"), ("event", "With organ failure")]
    }
    x = circ_d["event"]["hours_since_admission"].to_numpy()
    zoom_hours = 6

    fig, (ax_zoom, ax_full) = plt.subplots(1, 2, figsize=(7, 3), gridspec_kw={"width_ratios": [1, 2]})
    for ax, xlim in [(ax_zoom, (0, zoom_hours)), (ax_full, (0, CUTOFF_HOURS))]:
        for group_val_str in ["no_event", "event"]:
            r = circ_d[group_val_str]
            n = int(r["n_patients"].iloc[0])
            color = circ_colors[group_val_str]
            lbl = f"{circ_labels[group_val_str]} (n={n})"
            ax.plot(x, r["alarm_count_mean"].to_numpy(), color=color, linewidth=2, label=lbl)
            ax.fill_between(x, r["ci_lo"].to_numpy(), r["ci_hi"].to_numpy(), color=color, alpha=0.20)
        ax.set_xlim(*xlim)
        ax.set_xlabel("Hours since admission", fontsize=11, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)

    # Zoom panel
    ax_zoom.set_ylabel("Alarms per hour", fontsize=11, fontweight="bold")
    ax_zoom.set_title("First 6 hours", fontsize=11, fontweight="bold")
    ax_zoom.set_ylim(0)
    ax_zoom.set_xticks(range(0, zoom_hours + 1, 1))

    # Full panel (y-axis matched to the zoom), with the zoom region shaded and day grid lines
    ax_full.set_ylim(ax_zoom.get_ylim())
    ax_full.set_title("Full 72 hours", fontsize=11, fontweight="bold")
    ax_full.axvspan(0, zoom_hours, color="#DDDDDD", alpha=0.5, zorder=0)
    for d in range(1, CUTOFF_DAYS + 1):
        ax_full.axvline(d * 24, color="grey", linewidth=0.6, linestyle="--", alpha=0.5)
    ax_full.legend(fontsize=8, frameon=False, loc="upper right")

    plt.tight_layout()
    save_all(fig, out_dir / "fig2d_hourly_alarms")
    plt.close(fig)
