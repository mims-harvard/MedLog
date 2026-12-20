"""Figure 2e-f (Bern, BEACON): model predictions and lactate recency.

Analysis (``compute_source_data``): lactate recency is the time since the last lactate measurement at each
MedLog record (one five-minute BEACON prediction). Panel e is the mean circulatory output prediction (with
its s.e.m.) per 2.4-h recency bin over 0 to 24 h, among the records followed by circulatory failure within
8 h (``Dynamic_CircFailure_8Hours == 1``). Panel f is the mean prediction per cell of a recency (24 1-h
bins) x lactate value (20 bins, minimum to 99th percentile of all records) grid, for the records with and
without circulatory failure within 8 h, with the heatmap layout (axis range, colour scale from the 5th to
the 95th percentile of all predictions, patients and records per stratum) as a separate table. The fall of
the mean prediction with lactate recency quoted in the results is logged.

Plots: each panel is drawn from its source-data tables alone.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes

logger = logging.getLogger(__name__)

SCORE, RECENCY, VALUE, LABEL = "circ_raw_prediction", "Lactate_recency", "Lactate_value", "Dynamic_CircFailure_8Hours"
COLUMNS = ["patient_id", "datetime", SCORE, RECENCY, VALUE, LABEL]

MAX_RECENCY_H = 24  # x-axis range of panels e and f
PANEL_E_HEIGHT_IN = 3.6  # figure height of panel e; panel f gets axes as tall as those of panel e
N_BINS_E = 10  # 2.4-h bins of panel e

HEATMAP_STRATA = {0: "No circulatory failure within 8 h", 1: "Circulatory failure within 8 h"}


def _check(condition: bool, message: str) -> None:
    """Stop with ``message`` when a consistency check fails."""
    if not condition:
        raise RuntimeError(message)


# ---------------------------------------------------------------------------
# Analysis: assembled.parquet -> source-data tables
# ---------------------------------------------------------------------------


def recency_fall(df, score_col, recency_col, label_col, max_recency=24, n_bins=10):
    """Records followed by failure (``label_col == 1``) and their mean score per recency bin (the Fig. 2e bars)."""
    sub = df[df[label_col] == 1].dropna(subset=[recency_col, score_col]).copy()
    sub = sub[sub[recency_col] <= max_recency]
    edges = np.linspace(0, max_recency, n_bins + 1)
    sub["_bin"] = pd.cut(sub[recency_col], bins=edges, labels=False, include_lowest=True)  # keep recency == 0 h
    agg = (
        sub.groupby("_bin")
        .agg(mean=(score_col, "mean"), n=(score_col, "count"), n_patients=("patient_id", "nunique"))
        .reset_index()
    )
    agg["lo_h"] = edges[agg["_bin"].astype(int)]
    agg["hi_h"] = edges[agg["_bin"].astype(int) + 1]
    return sub, agg


def _log_recency_fall(scores_with_recency: pd.DataFrame) -> None:
    """How far the mean prediction falls as the last lactate becomes stale, among the records followed by
    circulatory failure within 8 h; the same records and bins as the Fig. 2e bars."""
    sub, agg = recency_fall(scores_with_recency, SCORE, RECENCY, LABEL, MAX_RECENCY_H, N_BINS_E)
    first, last = agg["mean"].iloc[0], agg["mean"].iloc[-1]
    logger.info(
        "\n".join([
            "Mean prediction by lactate recency (Fig. 2e)",
            f"  records followed by circulatory failure within 8 h: {sub['patient_id'].nunique()} patients, "
            f"{len(sub):,} MedLog records",
            agg[["lo_h", "hi_h", "mean", "n", "n_patients"]].to_string(
                index=False, formatters={"mean": "{:.3f}".format}
            ),
            f"  most recent bin ({agg['lo_h'].iloc[0]:.1f}-{agg['hi_h'].iloc[0]:.1f} h): mean prediction {first:.3f}",
            f"  stalest bin ({agg['lo_h'].iloc[-1]:.1f}-{agg['hi_h'].iloc[-1]:.1f} h): mean prediction {last:.3f}",
            f"  fall from the most recent to the stalest bin: {first - last:.3f} absolute, "
            f"{100 * (first - last) / first:.0f}% relative",
        ])
    )


def _recency_barplot_table(scores_with_recency: pd.DataFrame) -> pd.DataFrame:
    """Panel e: mean output prediction (and s.e.m.) per 2.4-h lactate-recency bin, records followed by failure."""
    sub_e = scores_with_recency[scores_with_recency[LABEL] == 1].dropna(subset=[RECENCY, SCORE]).copy()
    sub_e = sub_e[sub_e[RECENCY] <= MAX_RECENCY_H]
    edges_e = np.linspace(0, MAX_RECENCY_H, N_BINS_E + 1)
    sub_e["bin"] = pd.cut(sub_e[RECENCY], bins=edges_e, labels=False, include_lowest=True)  # keep recency == 0 h
    agg_e = (
        sub_e.groupby("bin", observed=True)
        .agg(
            mean_output_prediction=(SCORE, "mean"),
            n_records=(SCORE, "count"),
            n_patients=("patient_id", "nunique"),
        )
        .reset_index()
    )
    agg_e["recency_lo_h"] = edges_e[agg_e["bin"].astype(int)]
    agg_e["recency_hi_h"] = edges_e[agg_e["bin"].astype(int) + 1]
    agg_e["sem"] = sub_e.groupby("bin", observed=True)[SCORE].std().fillna(0.0).to_numpy() / np.sqrt(
        agg_e["n_records"].to_numpy()
    )
    agg_e = agg_e[["recency_lo_h", "recency_hi_h", "mean_output_prediction", "sem", "n_records", "n_patients"]]
    logger.info("panel e: %s records from %d patients", f"{agg_e['n_records'].sum():,}", sub_e["patient_id"].nunique())
    return agg_e


def heatmap_source(
    df,
    score_col,
    recency_col,
    value_col,
    strat_col,
    strat_labels,
    min_recency=0,
    max_recency=24,
    n_recency_bins=24,
    n_y_bins=20,
):
    """Grid of mean predictions per (value bin, recency bin) and stratum, and the heatmap layout.

    Value axis: minimum to 99th percentile of all records; colour scale: 5th to 95th percentile of all
    predictions; records outside the axis ranges are excluded. Strata with fewer than 10 records are skipped.
    """
    curr_min_y = df[value_col].min()
    curr_max_y = df[value_col].quantile(0.99)
    r_edges = np.linspace(min_recency, max_recency, n_recency_bins + 1)
    v_edges = np.linspace(curr_min_y, curr_max_y, n_y_bins + 1)
    scores_all = df[score_col].dropna()
    out, layout = [], []
    for sv, sv_label in strat_labels.items():
        s = df[df[strat_col] == sv].dropna(subset=[recency_col, value_col, score_col]).copy()
        s = s[(s[recency_col] >= min_recency) & (s[recency_col] <= max_recency)]
        s = s[(s[value_col] >= curr_min_y) & (s[value_col] <= curr_max_y)]
        if len(s) < 10:
            continue
        s["r_bin"] = pd.cut(s[recency_col], bins=r_edges, labels=False, include_lowest=True).astype(int)
        s["v_bin"] = pd.cut(s[value_col], bins=v_edges, labels=False, include_lowest=True).astype(int)
        agg = (
            s.groupby(["v_bin", "r_bin"], observed=True)[score_col]
            .agg(mean_output_prediction="mean", n_records="count")
            .reset_index()
        )
        agg["stratum"] = sv_label
        agg["recency_bin_center_h"] = (r_edges[agg["r_bin"]] + r_edges[agg["r_bin"] + 1]) / 2
        agg["value_bin_center"] = (v_edges[agg["v_bin"]] + v_edges[agg["v_bin"] + 1]) / 2
        out.append(agg[["stratum", "recency_bin_center_h", "value_bin_center", "mean_output_prediction", "n_records"]])
        layout.append({
            "stratum": sv_label,
            "n_patients": s["patient_id"].nunique(),
            "n_records": len(s),
            "recency_min_h": min_recency,
            "recency_max_h": max_recency,
            "n_recency_bins": n_recency_bins,
            "value_min": curr_min_y,
            "value_max": curr_max_y,
            "n_value_bins": n_y_bins,
            "color_vmin": scores_all.quantile(0.05),
            "color_vmax": scores_all.quantile(0.95),
        })
    return pd.concat(out, ignore_index=True), pd.DataFrame(layout)


def compute_source_data() -> dict[str, pd.DataFrame]:
    """Source data of Fig. 2e-f, from the BEACON records."""
    from src.beacon.data import load_assembled

    scores_with_recency = load_assembled(COLUMNS).rename(columns={"datetime": "time"})
    logger.info(
        "Loaded assembled: %s records, %d patients, %s to %s",
        f"{len(scores_with_recency):,}",
        scores_with_recency["patient_id"].nunique(),
        scores_with_recency["time"].min().date(),
        scores_with_recency["time"].max().date(),
    )
    _log_recency_fall(scores_with_recency)

    agg_e = _recency_barplot_table(scores_with_recency)
    agg_f, layout_f = heatmap_source(scores_with_recency, SCORE, RECENCY, VALUE, LABEL, HEATMAP_STRATA)
    for st, g in agg_f.groupby("stratum"):
        logger.info(
            "panel f, %s: %s records in %d non-empty cells (%d cells with < 5 records)",
            st,
            f"{g['n_records'].sum():,}",
            len(g),
            (g["n_records"] < 5).sum(),
        )
    return {
        "fig2e_lactate_recency.csv": agg_e,
        "fig2f_lactate_recency_value.csv": agg_f,
        "fig2f_heatmap_layout.csv": layout_f,
    }


# ---------------------------------------------------------------------------
# Plots: source-data tables -> panels
# ---------------------------------------------------------------------------

SCORE_COL = "mean_output_prediction"


def recency_cmap():
    """Diverging colormap of panels e and f: dark blue -> white -> dark red."""
    import matplotlib.colors as mcolors

    return mcolors.LinearSegmentedColormap.from_list(
        "white_to_blue", ["#203049", "#94B2E5", "#FFFFFF", "#E59FA6", "#971D2B"]
    )


def _recency_value_heatmap(
    grid,
    layout,
    strata,
    var="Lactate",
    recency_unit="hours",
    figsize=None,
    cmap="RdYlGn_r",
    horizontal_lines=None,
    strata_label_map=None,
    x_label_map=None,
    y_label_map=None,
    colorbar_label=None,
):
    """Heatmap of mean predictions per (value bin, recency bin), one panel per stratum.

    grid: fig2f_lactate_recency_value.csv (non-empty cells only); layout: fig2f_heatmap_layout.csv.
    """
    import matplotlib.pyplot as plt

    strata_label_map = strata_label_map or {}
    x_label_map = x_label_map or {}
    y_label_map = y_label_map or {}

    fig, axes = plt.subplots(1, len(strata), figsize=figsize or (14, 6), squeeze=False, constrained_layout=True)
    for s_idx, stratum in enumerate(strata):
        ax = cast("Axes", axes[0][s_idx])
        lay = layout[layout["stratum"] == stratum].iloc[0]
        min_recency, max_recency = int(lay["recency_min_h"]), int(lay["recency_max_h"])
        n_recency_bins, n_y_bins = int(lay["n_recency_bins"]), int(lay["n_value_bins"])
        curr_min_y, curr_max_y = lay["value_min"], lay["value_max"]
        vmin, vmax = lay["color_vmin"], lay["color_vmax"]

        # Cell indices from the bin centres (edges as in the analysis)
        r_edges = np.linspace(min_recency, max_recency, n_recency_bins + 1)
        v_edges = np.linspace(curr_min_y, curr_max_y, n_y_bins + 1)
        g = grid[grid["stratum"] == stratum]
        r_bin = np.rint((g["recency_bin_center_h"].to_numpy() - min_recency) / np.diff(r_edges)[0] - 0.5).astype(int)
        v_bin = np.rint((g["value_bin_center"].to_numpy() - curr_min_y) / np.diff(v_edges)[0] - 0.5).astype(int)
        _check(
            np.array_equal((r_edges[r_bin] + r_edges[r_bin + 1]) / 2, g["recency_bin_center_h"].to_numpy()),
            f"panel f: recency bin centres of {stratum!r} do not match the layout",
        )
        _check(
            np.array_equal((v_edges[v_bin] + v_edges[v_bin + 1]) / 2, g["value_bin_center"].to_numpy()),
            f"panel f: value bin centres of {stratum!r} do not match the layout",
        )

        # Full n_y_bins x n_recency_bins grid (empty cells NaN), highest value bin in the top row
        cells = np.full((n_y_bins, n_recency_bins), np.nan)
        cells[v_bin, r_bin] = g["mean_output_prediction"].to_numpy()
        cells = np.ascontiguousarray(cells[::-1])

        # Map the pixels to data units (hours, value)
        im = ax.imshow(
            cells,
            aspect="auto",
            origin="upper",
            extent=(min_recency, max_recency, curr_min_y, curr_max_y),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_xlabel(x_label_map.get(f"{var} recency", f"{var} recency ({recency_unit})"), fontsize=14)
        ax.set_ylabel(y_label_map.get(f"{var} value", f"{var} value"), fontsize=14)
        ax.set_xticks(np.arange(min_recency, max_recency + 1, 3))  # every 3 hours
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Title with the patient and record counts of the stratum
        n_pts, n_alerts = int(lay["n_patients"]), int(lay["n_records"])
        title_template = strata_label_map.get(stratum, stratum)
        ax.set_title(title_template.format(patients=n_pts, alerts=n_alerts), fontsize=14, pad=12)
        if horizontal_lines:
            for line in horizontal_lines:
                ax.axhline(line, color="black", lw=1.5, ls="--")
        ax.tick_params(labelsize=12)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), pad=0.02, fraction=0.03)
    cbar.set_label(colorbar_label or "", fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    return fig


def plot_recency_value_heatmap(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Fig. 2f: mean output prediction by lactate recency and value, with and without circulatory failure
    within 8 h (dashed line at 2 mmol/L).

    The figure height is set so that the heatmap axes are as tall as the axes of panel e: the titles above
    the heatmaps take height that panel e does not have, and with equal axes the two panels line up side by
    side at the same scale.
    """
    import matplotlib.pyplot as plt

    from src.beacon.style import save_all, use_font

    use_font()
    panel_e = _recency_barplot_figure(tables["fig2e_lactate_recency.csv"])
    target = _axes_height_in(panel_e)
    plt.close(panel_e)
    trial = _recency_value_heatmap_figure(tables, height=PANEL_E_HEIGHT_IN)
    height = PANEL_E_HEIGHT_IN + target - _axes_height_in(trial)  # the layout keeps titles and labels fixed
    plt.close(trial)
    fig = _recency_value_heatmap_figure(tables, height=height)
    _check(abs(_axes_height_in(fig) - target) < 0.005, "panel f: heatmap axes differ in height from panel e")
    save_all(fig, out_dir / "fig2f_lactate_recency_value")
    plt.close(fig)


def _axes_height_in(fig) -> float:
    """Height of the figure's first axes in inches, after the constrained layout has run."""
    fig.draw_without_rendering()
    return fig.axes[0].get_position().height * fig.get_figheight()


def _recency_value_heatmap_figure(tables: dict[str, pd.DataFrame], height: float):
    """Panel f, 10 in wide and ``height`` in tall."""
    return _recency_value_heatmap(
        tables["fig2f_lactate_recency_value.csv"],
        tables["fig2f_heatmap_layout.csv"],
        strata=["Circulatory failure within 8 h", "No circulatory failure within 8 h"],
        figsize=(10, height),
        horizontal_lines=[2.0],
        strata_label_map={
            "No circulatory failure within 8 h": (
                "No circulatory failure within 8 hours\n({patients:,} patients, {alerts:,} MedLog records)"
            ),
            "Circulatory failure within 8 h": (
                "Circulatory failure within 8 hours\n({patients:,} patients, {alerts:,} MedLog records)"
            ),
        },
        colorbar_label="Output prediction",
        cmap=recency_cmap(),
    )


def _recency_barplot_figure(panel_e):
    """Panel e, 6 in wide and PANEL_E_HEIGHT_IN tall."""
    import matplotlib.pyplot as plt

    agg = panel_e.assign(bin_label=panel_e["recency_lo_h"].map(lambda lo: f"{lo:.1f}"))
    cmap = recency_cmap()
    norm = plt.Normalize(agg[SCORE_COL].min(), agg[SCORE_COL].max())
    colors = [cmap(norm(val)) for val in agg[SCORE_COL]]

    fig, ax = plt.subplots(figsize=(6, PANEL_E_HEIGHT_IN), constrained_layout=True)
    ax.bar(
        agg["bin_label"],
        agg[SCORE_COL],
        yerr=agg["sem"],
        capsize=3,
        color=colors,
        edgecolor="black",
        linewidth=0.8,
        zorder=4,
        error_kw={"ecolor": "#222222", "linewidth": 1.0, "zorder": 5},
    )
    ax.set_xlabel("Lactate recency (hours)", fontsize=14)
    ax.set_ylabel("Mean output prediction", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.4, linewidth=0.7, zorder=0, axis="y")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.5)
    cbar.set_label("Output prediction", fontsize=14)
    cbar.ax.tick_params(labelsize=12)
    return fig


def plot_recency_barplot(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Fig. 2e: mean output prediction (s.e.m.) per 2.4-h lactate-recency bin, records followed by
    circulatory failure within 8 h; bars coloured by their value, labelled with the lower bin edge."""
    import matplotlib.pyplot as plt

    from src.beacon.style import save_all, use_font

    use_font()
    fig = _recency_barplot_figure(tables["fig2e_lactate_recency.csv"])
    save_all(fig, out_dir / "fig2e_lactate_recency")
    plt.close(fig)
