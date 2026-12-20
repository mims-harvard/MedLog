"""Fig. 2i and Extended Data Fig. 1a-b (Bern, BEACON): model performance by sex and age group.

Analysis (``compute_source_data``), on the age-filtered BEACON MedLog records (one record = one
five-minute prediction):

* AUROC of the circulatory and of the respiratory failure prediction (8-h horizon) overall, by sex and by
  age group ([0, 50], (50, 65], (65, inf) years), with 95% patient-level cluster-bootstrap CIs (500
  resamples, seed 42): one table per task (Extended Data Fig. 1a-b).
* AUROC per sex in consecutive non-overlapping 18-day windows, the sex disparity per window (maximum
  minus minimum AUROC), its one-sided upper CUSUM (Page) and the warning line (4 baseline standard
  deviations, the larger of the two tasks) (Fig. 2i).

The AUROC, bootstrap, window and CUSUM computations are those of the fairness library in ``src/fairness``.

Plots, from the source data alone: ``plot_subgroup_auroc`` (Extended Data Fig. 1) and
``plot_disparity_cusum`` (Fig. 2i). The latter recomputes the CUSUM and the warning line from the
disparity column and raises if they differ from the exported columns.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.transforms import blended_transform_factory

from src.beacon.style import use_font

logger = logging.getLogger(__name__)

# Source-data tables: subgroup AUROC of each task (Extended Data Fig. 1a, b) and the disparity series (Fig. 2i)
AUROC_TABLES = {
    "Circulatory failure (8 h)": "edfig1a_auroc_circulatory.csv",
    "Respiratory failure (8 h)": "edfig1b_auroc_respiratory.csv",
}
DISPARITY_TABLE = "fig2i_sex_auroc_disparity_cusum.csv"


# ---------------------------------------------------------------------------
# Analysis parameters
# ---------------------------------------------------------------------------

SCORE_LABEL_PAIRS = [
    {
        "score": "circ_raw_prediction",
        "label": "Dynamic_CircFailure_8Hours",
        "name": "Circulatory failure (8 h)",
        "title": "Circulatory failure within 8 hours of prediction\n(MedLog field #8)",
    },
    {
        "score": "resp_raw_prediction",
        "label": "Dynamic_RespFailure_mid_8Hours",
        "name": "Respiratory failure (8 h)",
        "title": "Respiratory failure within 8 hours of prediction\n(MedLog field #8)",
    },
]
SEX_MAP = {"M": "Male", "F": "Female"}
AGE_BINS = [0, 50, 65, np.inf]  # [0, 50], (50, 65], (65, inf): open top bin
AGE_LABELS = ["\u2264 50", "51-65", "> 65"]
SEX_STRAT = {"col": "sex", "label": "Sex", "group_col": "sex_label", "bins": None, "bin_labels": None, "map": SEX_MAP}
ALARM_COLUMNS = ["circ_alarm", "resp_alarm"]

N_BOOTSTRAP = 500  # subgroup AUROC CIs
CI_ALPHA = 0.05
SEED = 42
ROLLING_N_BOOTSTRAP = 200  # per-window CIs (not exported)
MIN_EVENTS = 5  # per window and sex: positive and negative records
MIN_TOTAL = 20  # per window and sex: records
WINDOW = "18D"
CUSUM_THRESHOLD_SIGMA = 4.0

# Columns of assembled.parquet the analysis reads.
COLUMNS = [
    "patient_id",
    "datetime",
    "sex",
    "age",
    *(pair[key] for pair in SCORE_LABEL_PAIRS for key in ("score", "label")),
    *ALARM_COLUMNS,
]

# ---------------------------------------------------------------------------
# Plot constants
# ---------------------------------------------------------------------------

SUBGROUP_COLORS = {
    "Overall": "#E2E2E2",
    "Male": "#203049",
    "Female": "#6B8ABE",
    "\u2264 50": "#BD8087",
    "51-65": "#AA4F59",
    "> 65": "#971D2B",
}
SUBGROUP_ORDER = ["Overall", "Male", "Female", "\u2264 50", "51-65", "> 65"]
NA_COLOR = "#595959"

# Stratification display labels and colours of the disparity and CUSUM panel.
STRAT_LABELS = {
    "sex_label": "Sex",
    "age_group": "Age",
    "age_sex": "Age \u00d7 Sex",
    "Sex": "Sex",
    "Age group": "Age",
    "Age \u00d7 Sex": "Age \u00d7 Sex",
}
STRAT_COLORS = {"Sex": "#3C5488", "Age": "#00A087", "Age \u00d7 Sex": "#6A3D9A"}
TASK_COLOR_CYCLE = ["#203049", "#6B8ABE", "#AA4F59", "#BD8087", "#971D2B"]

FIGSIZE_DISP = (4.2, 3)
AUROC_YLIM = (0.5, 1.0)
DPI = 300

# Extended Data Fig. 1: both tasks side by side, with panel letters.
PANEL_LABEL_PT = 10.7
TEXTWIDTH_IN = 6.5
JOINT_FIGSIZE = (2 * 5 + 0.3, 2.5)

# Axis text of the performance bars; MedLog schema fields #4 target identity, #7 outputs, #8 outcomes.
PERF_YLABEL = "AUROC\n(MedLog fields #7, #8)"
PERF_XLABEL = "Subgroup by age or sex\n(MedLog field #4)"


# ---------------------------------------------------------------------------
# Analysis: assembled.parquet -> source-data tables
# ---------------------------------------------------------------------------


def _load_records() -> pd.DataFrame:
    """The age-filtered records with their sex and age-group labels."""
    from src.beacon.data import load_assembled

    assembled = load_assembled(COLUMNS)
    assembled["datetime"] = pd.to_datetime(assembled["datetime"], utc=True)
    assembled["sex_label"] = assembled["sex"].map(SEX_MAP)
    assembled["age_group"] = pd.cut(assembled["age"], bins=AGE_BINS, labels=AGE_LABELS, include_lowest=True)
    logger.info("Loaded: %s rows, %d patients", f"{assembled.shape[0]:,}", assembled["patient_id"].nunique())
    logger.info("Sex: %s", assembled.groupby("sex_label", observed=True)["patient_id"].nunique().to_dict())
    logger.info("Age: %s", assembled.groupby("age_group", observed=True)["patient_id"].nunique().to_dict())
    return assembled


def subgroup_auroc(assembled: pd.DataFrame) -> pd.DataFrame:
    """AUROC with cluster-bootstrap CI per task, overall, by sex and by age group."""
    from src.fairness.static import compute_results_all_df

    return compute_results_all_df(assembled, SCORE_LABEL_PAIRS, n_bootstrap=N_BOOTSTRAP, ci_alpha=CI_ALPHA, seed=SEED)


def sex_auroc_windows(assembled: pd.DataFrame) -> pd.DataFrame:
    """AUROC and alarm rate per sex in each 18-day window."""
    from src.fairness.dynamic import compute_fairness_over_time

    sg_conf = [{key: SEX_STRAT[key] for key in ("col", "label", "bins", "bin_labels", "map")}]
    return compute_fairness_over_time(
        scores_df=assembled.copy(),
        general_df=assembled[["patient_id", "sex", "age"]].drop_duplicates("patient_id"),
        subgroup_configs=sg_conf,
        auc_pairs=SCORE_LABEL_PAIRS,
        alarm_columns=ALARM_COLUMNS,
        min_events=MIN_EVENTS,
        min_total=MIN_TOTAL,
        n_bootstrap=ROLLING_N_BOOTSTRAP,
        window=WINDOW,
    )


def sex_disparity(rolling_auc: pd.DataFrame) -> pd.DataFrame:
    """Maximum minus minimum over the sexes per window, metric and task."""
    from src.fairness.dynamic import compute_disparity_over_time

    disp = compute_disparity_over_time(rolling_auc)
    norm = {SEX_STRAT["label"]: SEX_STRAT["group_col"]}  # "Sex" -> "sex_label"
    disp["subgroup_config"] = disp["subgroup_config"].map(lambda x: norm.get(x, x))
    return disp


def _auroc_tables(results_all_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Extended Data Fig. 1 source data: one table per task, with the subgroups in plot order."""
    cols = ["task", "subgroup", "auroc", "auroc_lo", "auroc_hi", "n_patients", "n_pos", "prevalence"]
    cols = [c for c in cols if c in results_all_df.columns]
    tables = {}
    for task, name in AUROC_TABLES.items():
        rows = results_all_df[results_all_df["task"] == task].set_index("subgroup")
        tables[name] = rows.loc[[sg for sg in SUBGROUP_ORDER if sg in rows.index]].reset_index()[cols]
    return tables


def _sex_auroc_disparity(disp_full: pd.DataFrame) -> pd.DataFrame:
    """The sex AUROC-disparity series of Fig. 2i."""
    disp = disp_full[
        disp_full["metric_type"].str.contains("disparity", na=False)
        & ~disp_full["metric_type"].str.contains("alarm", na=False)
    ]
    sex_cfg = next((c for c in sorted(disp["subgroup_config"].unique()) if STRAT_LABELS.get(c, str(c)) == "Sex"), None)
    return disp[(disp["metric_type"] == "auc_disparity") & (disp["subgroup_config"] == sex_cfg)]


def _disparity_cusum_table(disp_full: pd.DataFrame) -> pd.DataFrame:
    """Fig. 2i source data: disparity, CUSUM and the shared warning line per task and window."""
    from src.fairness.dynamic import _estimate_cusum_params, compute_cusum

    sub = _sex_auroc_disparity(disp_full)
    has_ci = {"value_lo", "value_hi"}.issubset(sub.columns)

    # Per-task 4-sigma threshold, then the shared warning line (their maximum), as in the figure.
    thr = {}
    for mname, g in sub.groupby("metric_name"):
        vals = g.sort_values("window_center")["value"].values
        if np.sum(~np.isnan(vals)) >= 3:
            _, _, bl = _estimate_cusum_params(vals)
            thr[mname] = CUSUM_THRESHOLD_SIGMA * max(bl, 1e-4)
    shared_thr = max(thr.values(), default=float("nan"))

    rows_k = []
    for mname, g in sub.groupby("metric_name"):
        g = g.sort_values("window_center").reset_index(drop=True)
        vals = g["value"].values
        cusum = compute_cusum(vals) if np.sum(~np.isnan(vals)) >= 3 else np.full(len(vals), np.nan)
        for i in range(len(g)):
            rows_k.append({
                "metric_name": mname,
                "window_center": g.loc[i, "window_center"],
                "disparity": g.loc[i, "value"],
                "disparity_lo": g.loc[i, "value_lo"] if has_ci else np.nan,
                "disparity_hi": g.loc[i, "value_hi"] if has_ci else np.nan,
                "cusum": cusum[i],
                "warning_threshold": shared_thr,
            })
    return pd.DataFrame(rows_k)


def compute_source_data() -> dict[str, pd.DataFrame]:
    """Subgroup AUROC tables (Extended Data Fig. 1a-b) and the sex AUROC-disparity CUSUM table (Fig. 2i).

    Also logs the numbers quoted in the results.
    """
    assembled = _load_records()

    results_all_df = subgroup_auroc(assembled)
    rolling_auc = sex_auroc_windows(assembled)
    disp_full = sex_disparity(rolling_auc)
    logger.info("Disparity: %d rows, metrics: %s", len(disp_full), sorted(disp_full["metric_type"].unique()))

    tables = {**_auroc_tables(results_all_df), DISPARITY_TABLE: _disparity_cusum_table(disp_full)}
    logger.info("Numbers quoted in the results:\n%s", fairness_numbers(tables))
    return tables


# ---------------------------------------------------------------------------
# Numbers quoted in the results, from the source-data tables
# ---------------------------------------------------------------------------


def _results_all(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The subgroup AUROC of both tasks, from the Extended Data Fig. 1 source data."""
    return pd.concat([tables[name] for name in AUROC_TABLES.values()], ignore_index=True)


def _auroc_numbers(results_all_df: pd.DataFrame) -> list[str]:
    """Subgroup AUROCs per task and the sex and age contrasts."""
    circ, resp = (pair["name"] for pair in SCORE_LABEL_PAIRS)

    def auc(task, sg):
        r = _task_row(results_all_df, task, sg)
        if r.empty or np.isnan(r.iloc[0]["auroc"]):
            return None
        return r.iloc[0]

    lines = ["=" * 72, "Subgroup AUROC  (Extended Data Fig. 1a-b)"]
    for task in [circ, resp]:
        lines.append(f"\n{task}")
        for sg in SUBGROUP_ORDER:
            r = auc(task, sg)
            if r is not None:
                lines.append(
                    f"  {sg:<8}: AUROC {r['auroc']:.3f} (95% CI {r['auroc_lo']:.3f}-{r['auroc_hi']:.3f}; "
                    f"n={int(r['n_patients'])}, {int(r['n_pos'])} events)"
                )
        m, f = auc(task, "Male"), auc(task, "Female")
        if m is not None and f is not None:
            lines.append(f"  -> Female minus Male AUROC: {f['auroc'] - m['auroc']:+.3f}")
        y, o = auc(task, "\u2264 50"), auc(task, "> 65")
        if y is not None and o is not None:
            lines.append(f"  -> age trend (> 65 minus \u2264 50 AUROC): {o['auroc'] - y['auroc']:+.3f}")

    return lines


def _cusum_numbers(k: pd.DataFrame) -> list[str]:
    """Per task: disparity and CUSUM peaks and whether the CUSUM crosses the warning line of Fig. 2i.

    The warning line is the larger of the two per-task 4-sigma thresholds, as plotted.
    """
    from src.fairness.dynamic import _estimate_cusum_params, compute_cusum

    k = k.copy()
    k["window_center"] = pd.to_datetime(k["window_center"], utc=True)
    series = {}  # metric_name -> (window centres, disparity, CUSUM, per-task threshold)
    for mname in sorted(k["metric_name"].unique()):
        ts = k[k["metric_name"] == mname].sort_values("window_center")
        vals, wcs = ts["disparity"].values, ts["window_center"].values
        if np.sum(~np.isnan(vals)) < 3:
            continue
        _, _, bl_std = _estimate_cusum_params(vals)
        series[mname] = (wcs, vals, compute_cusum(vals), CUSUM_THRESHOLD_SIGMA * max(bl_std, 1e-4))
    shared_thr = max((t for *_, t in series.values()), default=float("nan"))

    lines = [
        "=" * 72,
        f"Sex AUROC-disparity CUSUM  (Fig. 2i; {WINDOW} windows)",
        f"  subgroup_config = {SEX_STRAT['group_col']!r}",
        f"  warning line plotted in Fig. 2i ({CUSUM_THRESHOLD_SIGMA:.0f} sigma) = {shared_thr:.3f}",
    ]
    for mname, (wcs, vals, cusum, thr_i) in series.items():
        pk, dpk = int(np.nanargmax(cusum)), int(np.nanargmax(vals))
        exceed = np.where(cusum > shared_thr)[0]
        lines += [
            f"\n  {mname}",
            f"    {len(vals)} windows: {pd.Timestamp(wcs[0]).date()} -> {pd.Timestamp(wcs[-1]).date()}",
            f"    peak disparity (max-min AUROC) = {vals[dpk]:.3f} on {pd.Timestamp(wcs[dpk]).date()}",
            f"    peak CUSUM = {cusum[pk]:.3f} on {pd.Timestamp(wcs[pk]).date()}  "
            f"(per-task {CUSUM_THRESHOLD_SIGMA:.0f}-sigma thr = {thr_i:.3f})",
        ]
        if len(exceed):
            lines.append(f"    EXCEEDS warning line at: {', '.join(str(pd.Timestamp(wcs[i]).date()) for i in exceed)}")
        else:
            lines.append(f"    does NOT cross warning line (max CUSUM {np.nanmax(cusum):.3f} vs {shared_thr:.3f})")
    return lines


def fairness_numbers(tables: dict[str, pd.DataFrame]) -> str:
    """Subgroup AUROCs and the CUSUM of the sex disparity, from the three source-data tables."""
    return "\n".join([*_auroc_numbers(_results_all(tables)), "", *_cusum_numbers(tables[DISPARITY_TABLE])])


# ---------------------------------------------------------------------------
# Plots: source-data tables -> panels
# ---------------------------------------------------------------------------


def _use_style() -> None:
    """Arial with italic math in Arial, and the rcParams of the fairness panels."""
    use_font()
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 7,
        "mathtext.fontset": "custom",  # $n$ in italic Arial
    })


def _task_row(results_all_df: pd.DataFrame, task_name: str, sg: str) -> pd.DataFrame:
    return results_all_df[(results_all_df["task"] == task_name) & (results_all_df["subgroup"] == sg)]


def _draw_auroc_bars(ax_perf, results_all_df: pd.DataFrame, task_name: str, ylim, ylabel: str) -> None:
    """Left panel: AUROC per subgroup with its 95% CI."""
    x = np.arange(len(SUBGROUP_ORDER))
    for sg_idx, sg in enumerate(SUBGROUP_ORDER):
        c = SUBGROUP_COLORS.get(sg, "#999999")
        row = _task_row(results_all_df, task_name, sg)
        if row.empty or np.isnan(row.iloc[0]["auroc"]):
            continue
        r = row.iloc[0]
        val = r["auroc"]
        err_lo = max(0.0, val - r["auroc_lo"])
        err_hi = max(0.0, r["auroc_hi"] - val)
        ax_perf.bar(
            sg_idx,
            val,
            0.65,
            yerr=[[err_lo], [err_hi]],
            color=c,
            alpha=1.0,
            edgecolor="black",
            linewidth=0.5,
            error_kw={"linewidth": 1.0, "capsize": 2, "capthick": 1.0},
            zorder=3,
        )

    ax_perf.set_ylim(*ylim)
    ax_perf.set_xticks(x)
    ax_perf.set_xticklabels(SUBGROUP_ORDER, fontsize=8)
    ax_perf.set_ylabel(ylabel, fontsize=8)
    ax_perf.spines["top"].set_visible(False)
    ax_perf.spines["right"].set_visible(False)


def _draw_composition(ax_n, results_all_df: pd.DataFrame, task_name: str) -> None:
    """Right panel: patients per sex and age group as stacked shares of the task cohort (Overall row)."""
    strat_groups = {
        "Sex": [sg for sg in SUBGROUP_ORDER if sg in ("Male", "Female")],
        "Age": [sg for sg in SUBGROUP_ORDER if sg in ("\u2264 50", "51-65", "> 65")],
    }
    sg_n = {}
    for sg in SUBGROUP_ORDER:
        row = _task_row(results_all_df, task_name, sg)
        n_raw = row.iloc[0]["n_patients"] if not row.empty else 0
        sg_n[sg] = int(n_raw) if not (row.empty or np.isnan(n_raw)) else 0

    strat_sums = [sum(sg_n.get(sg, 0) for sg in sgl) for sgl in strat_groups.values()]
    n_total = max([sg_n.get("Overall", 0), *strat_sums])

    x_positions = list(range(len(strat_groups)))
    for x_pos, sg_list in enumerate(strat_groups.values()):
        segments = [(sg, sg_n.get(sg, 0), SUBGROUP_COLORS.get(sg, "#999999")) for sg in sg_list]
        n_na = n_total - sum(n for _, n, _ in segments)
        if n_na > 0:
            segments.append(("N/A", n_na, NA_COLOR))
        bottom = 0.0
        for seg_name, n_pat, c in segments:
            frac = n_pat / n_total if n_total > 0 else 0
            ax_n.bar(x_pos, frac, bottom=bottom, color=c, alpha=1.0, width=0.7, edgecolor="white", linewidth=0.8)
            if frac > 0.08:
                ax_n.text(x_pos, bottom + frac / 2, seg_name, ha="center", va="bottom", fontsize=7, color="white")
                ax_n.text(x_pos, bottom + frac / 2, f"$n$ = {n_pat}", ha="center", va="top", fontsize=6, color="white")
            elif n_pat > 0:
                ax_n.text(
                    x_pos,
                    bottom + frac / 2,
                    f"{seg_name}, $n$ = {n_pat}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color=NA_COLOR,
                )
            bottom += frac

    ax_n.set_ylim(0, 1)
    ax_n.set_xticks(x_positions)
    ax_n.set_xticklabels(list(strat_groups.keys()), fontsize=8)
    ax_n.set_ylabel(f"Proportion (N={n_total})", fontsize=8)
    ax_n.spines["top"].set_visible(False)
    ax_n.spines["right"].set_visible(False)


def plot_subgroup_auroc(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Extended Data Fig. 1: subgroup AUROC and cohort composition for circulatory (a) and respiratory (b) failure.

    Saved uncropped at full size, so the panel letters print at PANEL_LABEL_PT when the figure is placed
    at TEXTWIDTH_IN.
    """
    results_all_df = _results_all(tables)
    _use_style()
    fig = plt.figure(figsize=JOINT_FIGSIZE, layout="constrained")
    cast(ConstrainedLayoutEngine, fig.get_layout_engine()).set(wspace=0.06)
    for sf, pair, letter in zip(fig.subfigures(1, 2, wspace=0.03), SCORE_LABEL_PAIRS, "ab"):
        ax_perf, ax_n = sf.subplots(1, 2, gridspec_kw={"width_ratios": [2, 1.2]})
        sf.suptitle(pair["title"], fontsize=9)
        _draw_auroc_bars(ax_perf, results_all_df, pair["name"], AUROC_YLIM, PERF_YLABEL)
        _draw_composition(ax_n, results_all_df, pair["name"])
        sf.supxlabel(PERF_XLABEL, fontsize=8)
        sf.text(
            0,
            1,
            letter,
            fontsize=PANEL_LABEL_PT * JOINT_FIGSIZE[0] / TEXTWIDTH_IN,
            fontweight="bold",
            ha="left",
            va="top",
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png", "svg"):
        fig.savefig(out_dir / f"edfig1_subgroup_auroc.{fmt}", dpi=DPI)
    plt.close(fig)


def _disparity_from_source(k: pd.DataFrame) -> pd.DataFrame:
    """The disparity table of the plot, from the Fig. 2i source data.

    The plot recomputes the CUSUM and the warning line from the disparity column; raises if they differ
    from the exported ``cusum`` and ``warning_threshold`` columns. The export takes the warning line over
    the tasks with at least 3 non-missing windows and the plot over all tasks, so the check also fails
    when a task has fewer valid windows but two in its baseline block (the BEACON data have 6 of 6 valid
    windows per task).
    """
    from src.fairness.dynamic import _estimate_cusum_params, compute_cusum

    k = k.copy()
    k["window_center"] = pd.to_datetime(k["window_center"], utc=True)
    k = k.sort_values(["metric_name", "window_center"]).reset_index(drop=True)
    thr = {}
    for m, g in k.groupby("metric_name"):
        if not np.allclose(compute_cusum(g["disparity"].values), g["cusum"].values, equal_nan=True):
            raise ValueError(f"CUSUM recomputed from {DISPARITY_TABLE} differs from its cusum column: {m}")  # noqa: TRY003
        thr[m] = CUSUM_THRESHOLD_SIGMA * max(_estimate_cusum_params(g["disparity"].values)[2], 1e-4)
    if not np.isclose(max(thr.values()), k["warning_threshold"].iloc[0]):
        msg = f"warning line recomputed from {DISPARITY_TABLE} differs from its warning_threshold column"
        raise ValueError(msg)
    return pd.DataFrame({
        "window_center": k["window_center"],
        "metric_type": "auc_disparity",
        "metric_name": k["metric_name"],
        "subgroup_config": "sex_label",
        "subgroup": "disparity",
        "value": k["disparity"],
        "value_lo": k["disparity_lo"],
        "value_hi": k["disparity_hi"],
    })


def _strip_prefix(metric_name: str) -> str:
    """'AUROC - Circulatory failure (8 h)' (en dash) -> 'Circulatory failure (8 h)'."""
    for sep in [" \u2013 ", " -- "]:
        if sep in metric_name:
            return metric_name.split(sep, 1)[1]
    return metric_name


def _format_metric_label(mtype: str) -> str:
    """Internal metric type -> display label ('auc_disparity' -> 'AUROC')."""
    label = mtype.replace("_disparity", "").replace("_", " ").upper()
    return label.replace("TPR AT FPR", "EOD").replace("AUC", "AUROC")


def _disparity_cusum_figure(strat_sub: pd.DataFrame, strat_label: str, mtype_label: str, threshold_sigma, figsize):
    """Disparity per window and task (top), its CUSUM and the shared warning line (bottom)."""
    from src.fairness.dynamic import _estimate_cusum_params, compute_cusum

    color = STRAT_COLORS.get(strat_label, "grey")
    fig, (ax_disp, ax_cusum) = plt.subplots(
        2, 1, sharex=True, figsize=figsize, gridspec_kw={"height_ratios": [1, 1], "hspace": 0.15}
    )
    all_wcs = sorted(strat_sub["window_center"].unique())
    mnames = sorted(strat_sub["metric_name"].unique())
    task_colors = (
        [color] if len(mnames) == 1 else [TASK_COLOR_CYCLE[ti % len(TASK_COLOR_CYCLE)] for ti in range(len(mnames))]
    )

    max_h4 = 0.0
    for ti, mname in enumerate(mnames):
        tc = task_colors[ti]
        task_sub = strat_sub[strat_sub["metric_name"] == mname].sort_values("window_center")
        short = _strip_prefix(mname)
        # Top: disparity time series
        ax_disp.plot(
            task_sub["window_center"], task_sub["value"], color=tc, linewidth=2.0, marker="o", ms=4, label=short
        )
        if task_sub["value_lo"].notna().any():
            ax_disp.fill_between(
                task_sub["window_center"], task_sub["value_lo"], task_sub["value_hi"], alpha=0.15, color=tc
            )
        # Bottom: CUSUM
        vals = task_sub["value"].values
        cusum_vals = compute_cusum(vals)
        ax_cusum.plot(
            task_sub["window_center"].values,
            cusum_vals,
            color=tc,
            linewidth=2.0,
            marker="o",
            ms=3,
            label=short,
            zorder=10,
        )
        # Threshold from the baseline standard deviation (the estimator of compute_cusum)
        _, _, bl_std = _estimate_cusum_params(vals)
        max_h4 = max(max_h4, threshold_sigma * max(bl_std, 1e-4))

    # Disparity axes: no x ticks, vertical grid lines at the window centres
    ax_disp.axhline(0, ls="--", lw=0.6, color="grey", alpha=0.5)
    ax_disp.set_title(f"{strat_label} \u2014 {mtype_label} disparity", fontweight="bold", fontsize=10, pad=8)
    ax_disp.set_ylabel("Disparity", fontsize=10)
    ax_disp.tick_params(labelsize=10)
    ax_disp.set_ylim(0, None)
    ax_disp.set_xticks([])
    ax_disp.tick_params(axis="x", length=0)
    ax_disp.spines["top"].set_visible(False)
    ax_disp.spines["right"].set_visible(False)
    ax_disp.grid(axis="x", linestyle="--", alpha=0.5)

    # CUSUM axes with the warning line and its label
    ax_cusum.axhline(
        max_h4, color="#971D2B", linewidth=1.5, linestyle="--", alpha=1.0, label=f"Warning ({threshold_sigma}\u03c3)"
    )
    ax_cusum.text(
        1.0,
        max_h4,
        f"Warning ({threshold_sigma:g}\u03c3)",
        color="#971D2B",
        fontsize=11,
        ha="right",
        va="bottom",
        transform=blended_transform_factory(ax_cusum.transAxes, ax_cusum.transData),
    )
    ax_cusum.set_ylabel("CUSUM", fontsize=10)
    ax_cusum.set_xlabel("Time", fontsize=10)
    ax_cusum.set_xticks(all_wcs)
    ax_cusum.set_xticklabels([f"{w.month}/{w.day}\n{w.year}" for w in all_wcs], fontsize=11, ha="center", va="top")
    ax_cusum.tick_params(labelsize=10)
    ax_cusum.tick_params(axis="x")
    ax_cusum.spines["top"].set_visible(False)
    ax_cusum.spines["right"].set_visible(False)
    ax_cusum.grid(axis="x", linestyle="--", alpha=0.5)
    return fig


def plot_disparity_cusum(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Fig. 2i: sex AUROC disparity per 18-day window and its CUSUM with the 4-sigma warning line."""
    disp = _disparity_from_source(tables[DISPARITY_TABLE])
    _use_style()
    mtype, strat = "auc_disparity", "sex_label"
    fig = _disparity_cusum_figure(
        disp, STRAT_LABELS[strat], _format_metric_label(mtype), CUSUM_THRESHOLD_SIGMA, FIGSIZE_DISP
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "svg", "pdf"):
        fig.savefig(out_dir / f"fig2i_sex_auroc_disparity_cusum.{fmt}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
