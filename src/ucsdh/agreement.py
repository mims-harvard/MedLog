"""Figure 4c (San Diego): agreement of repeated LLM answers per patient and SEP-1 question.

Analysis: ``data/ucsdh/medlog_data.csv`` has one row per logged LLM inference (columns ``batch, run, csn,
question, answer``; ``csn`` identifies the patient encounter, ``batch`` the month). For each patient,
question and run, the agreement is the fraction of answer pairs that are equal; it is then averaged over
the runs of that patient and question. Patients (columns) are ordered by Ward clustering of their
agreement profiles and labelled P1, P2, ... in sorted ``csn`` order; questions (rows) are ordered by
ascending mean agreement across patients. Three source-data tables hold the matrix, the per-question
mean and the record count and month of each patient.

Plot, drawn from the three tables alone: the heatmap with a record-count strip and a month strip above
it and the per-question mean agreement as bars on its right, and the legend of the month strip as a
separate figure.
"""

from __future__ import annotations

import itertools
import logging
import textwrap
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

from src.figures import SourceDataUnavailableError
from src.figures.style import save_pdf_svg_png, use_arial

logger = logging.getLogger(__name__)

# Question texts of medlog_data.csv that are replaced by a canonical text; other questions are kept.
QUESTION_CSV_TO_CANONICAL = {
    "Was the patient enrolled in a clinical for sepsis?": "Was the patient enrolled in a clinical trial for sepsis?",
}

# Source-data tables and output stems (as in src/ucsdh/manifest.py).
MATRIX_CSV = "fig4c_agreement_matrix.csv"
MEAN_CSV = "fig4c_question_mean_agreement.csv"
ANNOTATIONS_CSV = "fig4c_patient_annotations.csv"
HEATMAP_STEM = "fig4c_agreement_heatmap"
LEGEND_STEM = "fig4c_month_legend"

AGREEMENT_COLORS = ["#e76f51", "#f4a261", "#e9c46a", "#32936F"]  # colormap, from low to high agreement
MISSING_COLOR = "#EBEBEB"  # cells of questions without an LLM call, and the grid lines
BATCH_COLORS = ["#92AFD6", "#507DBC", "#375680"]  # batches (months) in sorted order
RECORD_COLOR = "#6c757d"  # record-count strip

# The published panel was drawn on a display that doubles matplotlib's default 100 dpi. The dpi sets the
# resolution at which the colorbar is rasterized in the vector exports, so every figure is given it.
FIGURE_DPI = 200


# ---------------------------------------------------------------------------
# Analysis: medlog_data.csv -> agreement per patient and question -> source-data tables
# ---------------------------------------------------------------------------


def load_medlog_data(path: Path | None = None) -> pd.DataFrame:
    """Read ``medlog_data.csv`` (``path``, by default from the config)."""
    if path is None:
        from src.config import conf

        path = conf.ucsdh.medlog_data_path
    path = Path(path)
    logger.info("Loading medlog data from %s", path)
    if not path.exists():
        raise SourceDataUnavailableError(  # noqa: TRY003
            f"{path} is missing; it is the extract of the San Diego (UCSDH) MedLog records, one row per LLM "
            "inference with columns batch, run, csn, question, answer"
        )
    df = pd.read_csv(path)
    warn_if_csn_repeated_across_batches(df)
    return df


def warn_if_csn_repeated_across_batches(df: pd.DataFrame) -> None:
    """Warn if a patient (csn) appears in more than one batch; the batch strip shows only one of them."""
    n_batches = df.groupby("csn")["batch"].nunique(dropna=True)
    n_repeated = int((n_batches > 1).sum())
    if n_repeated:
        logger.warning(
            "%d patients (CSNs) appear in more than one batch: the month strip and legend use the first of "
            "their batches in sorted order",
            n_repeated,
        )


def _pairwise_agreement(answers: list) -> float:
    """Fraction of pairs of answers that are equal (1 for fewer than two answers)."""
    if len(answers) < 2:
        return 1.0
    n_agree = sum(1 for a, b in itertools.combinations(answers, 2) if a == b)
    n_pairs = len(answers) * (len(answers) - 1) // 2
    return n_agree / n_pairs if n_pairs else 1.0


def compute_agreement(df: pd.DataFrame) -> tuple[dict[str, dict[str, float]], list[str], list[str]]:
    """Average pairwise agreement of each patient and question.

    Returns ``agreement[csn][question]`` (questions under their canonical text), the questions in
    alphabetical order and the patients (csn) in sorted order; patient ``i`` of that order is P{i + 1}.
    """
    df = df.copy()
    df["question_canonical"] = df["question"].map(lambda q: QUESTION_CSV_TO_CANONICAL.get(q, q))
    case_order = sorted(df["csn"].unique())
    question_order = sorted(df["question_canonical"].unique())

    # Pairwise agreement within each (csn, question, run), over all answers of the run, then the mean
    # over the runs of each (csn, question).
    run_agreements = df.groupby(["csn", "question_canonical", "run"], sort=False)["answer"].apply(
        lambda s: _pairwise_agreement(s.astype(str).tolist())
    )
    agreement_by_csn_question = run_agreements.groupby(level=[0, 1]).mean()

    agreement: dict[str, dict[str, float]] = {csn: {} for csn in case_order}
    for (csn, q), val in agreement_by_csn_question.items():
        agreement[str(csn)][str(q)] = float(val)
    return agreement, question_order, case_order


def _log_agreement(df: pd.DataFrame, question_order: list[str]) -> None:
    logger.info(
        "Computed agreement for %d patients and %d questions (%d MedLog records, %d batches)",
        df["csn"].nunique(),
        len(question_order),
        len(df),
        df["batch"].nunique(),
    )


def _clustered_matrix(
    agreement: dict[str, dict[str, float]], question_order: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Question x patient matrix (NaN where no LLM call was made), columns in Ward-clustering order.

    Returns the matrix and the P labels of its columns. For the clustering only, missing cells are set
    to the mean of the matrix.
    """
    cases = list(agreement)
    case_labels = [f"P{i + 1}" for i in range(len(cases))]
    matrix = np.zeros((len(question_order), len(cases)))
    for i, question in enumerate(question_order):
        for j, case in enumerate(cases):
            matrix[i, j] = agreement[case].get(question, np.nan)

    by_patient = matrix.T
    by_patient_filled = np.nan_to_num(by_patient, nan=float(np.nanmean(by_patient)))
    order = leaves_list(linkage(pdist(by_patient_filled, metric="euclidean"), method="ward"))
    return matrix[:, order], [case_labels[i] for i in order]


def source_tables(
    agreement: dict[str, dict[str, float]], df: pd.DataFrame, question_order: list[str]
) -> dict[str, pd.DataFrame]:
    """The three source-data tables of panel c, in plotted order.

    - ``MATRIX_CSV``: agreement, one row per question (ascending mean agreement), one column per
      patient (clustered order), empty where no LLM call was made.
    - ``MEAN_CSV``: mean agreement of each question across the patients it was asked for (the bars).
    - ``ANNOTATIONS_CSV``: batch and number of MedLog records of each patient (the two strips), in the
      column order of the matrix.
    """
    matrix, case_labels = _clustered_matrix(agreement, question_order)
    mean_agreement = np.nanmean(matrix, axis=1)
    sort_idx = np.argsort(mean_agreement)
    matrix = matrix[sort_idx, :]
    questions_sorted = [question_order[i] for i in sort_idx]

    heatmap = pd.DataFrame(matrix, columns=case_labels)
    heatmap.insert(0, "question", questions_sorted)
    means = pd.DataFrame({"question": questions_sorted, "mean_pairwise_agreement": mean_agreement[sort_idx]})

    # A P label indexes the sorted csn list (the key order of ``agreement``).
    cases = list(agreement)
    df_csn = df["csn"].astype(str)
    counts_by_csn = df.assign(_csn_str=df_csn).groupby("_csn_str").size()
    rows = []
    for label in case_labels:
        csn = str(cases[int(label[1:]) - 1])
        batches = sorted(df.loc[df_csn == csn, "batch"].astype(str).unique().tolist())
        rows.append({
            "patient_label": label,
            "batch": batches[0] if batches else "",
            "n_medlog_records": int(counts_by_csn.get(csn, 0)),
        })
    return {MATRIX_CSV: heatmap, MEAN_CSV: means, ANNOTATIONS_CSV: pd.DataFrame(rows)}


def compute_source_data() -> dict[str, pd.DataFrame]:
    """Source data of panel c: the agreement matrix, the per-question mean and the patient annotations."""
    df = load_medlog_data()
    agreement, question_order, _ = compute_agreement(df)
    _log_agreement(df, question_order)
    return source_tables(agreement, df, question_order)


# ---------------------------------------------------------------------------
# Plots: source-data tables -> panel c
# ---------------------------------------------------------------------------


def _panel_data(tables: dict[str, pd.DataFrame]) -> tuple[np.ndarray, list[str], list[str], np.ndarray, pd.DataFrame]:
    """The three tables as plotted: matrix, its questions and P labels, per-question means, annotations.

    Raises ``ValueError`` unless the tables list the same questions and patients in the same order.
    """
    matrix_table, means, annotations = tables[MATRIX_CSV], tables[MEAN_CSV], tables[ANNOTATIONS_CSV]
    questions = matrix_table["question"].astype(str).tolist()
    columns = [c for c in matrix_table.columns if c != "question"]
    patients = [str(c) for c in columns]
    if means["question"].astype(str).tolist() != questions:
        raise ValueError(f"{MEAN_CSV} does not list the questions of {MATRIX_CSV} in the same order")  # noqa: TRY003
    if annotations["patient_label"].astype(str).tolist() != patients:
        raise ValueError(f"{ANNOTATIONS_CSV} does not list the patients of {MATRIX_CSV} in the same order")  # noqa: TRY003
    matrix = matrix_table[columns].to_numpy(dtype=float)
    return matrix, questions, patients, means["mean_pairwise_agreement"].to_numpy(dtype=float), annotations


def _agreement_cmap() -> LinearSegmentedColormap:
    cmap = LinearSegmentedColormap.from_list("custom", AGREEMENT_COLORS)
    cmap.set_bad(color=MISSING_COLOR)
    return cmap


def _value_range(matrix: np.ndarray) -> tuple[float, float]:
    """Colour scale limits: the smallest and largest agreement in the matrix."""
    if np.any(~np.isnan(matrix)):
        return np.nanmin(matrix), np.nanmax(matrix)
    return 0.0, 1.0


def _batch_color_map(batches: list[str]) -> dict[str, str]:
    """Colour of each batch: ``BATCH_COLORS`` in sorted batch order."""
    batches = sorted(batches)
    if len(batches) > len(BATCH_COLORS):
        raise ValueError(f"{len(batches)} batches, but BATCH_COLORS has only {len(BATCH_COLORS)} colours")  # noqa: TRY003
    return {b: BATCH_COLORS[i] for i, b in enumerate(batches)}


def _patient_batches(annotations: pd.DataFrame) -> list[str]:
    return annotations["batch"].astype(str).tolist()


def draw_heatmap_barplot(tables: dict[str, pd.DataFrame]) -> Figure:
    """Heatmap, record-count and month strips above it, mean agreement bars on its right."""
    matrix, questions, patients, mean_agreement, annotations = _panel_data(tables)
    question_labels = [textwrap.fill(q, width=40) for q in questions]
    n_questions, n_patients = matrix.shape

    cmap = _agreement_cmap()
    vmin, vmax = _value_range(matrix)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    record_counts = [int(n) for n in annotations["n_medlog_records"]]
    patient_batches = _patient_batches(annotations)
    batch_to_color = _batch_color_map(sorted(set(patient_batches)))
    batch_bar_colors = [batch_to_color[b] for b in patient_batches]

    # Left column: record-count strip, batch strip, heatmap. Right column: bars next to the heatmap.
    fig = plt.figure(figsize=(18, 10))
    fig.set_dpi(FIGURE_DPI)
    gs = fig.add_gridspec(
        nrows=3,
        ncols=2,
        height_ratios=[0.12, 0.03, 1.0],
        width_ratios=[4.0, 1.0],
        wspace=0.05,
        hspace=0.05,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_batch = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_heat = fig.add_subplot(gs[2, 0], sharex=ax_top)
    ax_bar = fig.add_subplot(gs[2, 1], sharey=ax_heat)

    x_positions = np.arange(n_patients) + 0.5

    # Number of MedLog records of each patient.
    ax_top.bar(
        x_positions,
        record_counts,
        color=RECORD_COLOR,
        edgecolor="black",
        linewidth=0.4,
        width=0.9,
        alpha=0.9,
    )
    ax_top.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax_top.set_ylabel("")
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False)
    for spine in ax_top.spines.values():
        spine.set_visible(False)
    ax_top.spines["left"].set_visible(True)
    ax_top.spines["left"].set_color("black")
    ax_top.spines["left"].set_linewidth(1)

    # Batch (month) of each patient.
    ax_batch.bar(
        x_positions,
        np.ones(n_patients),
        color=batch_bar_colors,
        edgecolor="black",
        linewidth=0.4,
        width=0.9,
        alpha=0.95,
    )
    ax_batch.set_ylim(0, 1.0)
    ax_batch.set_yticks([])
    ax_batch.tick_params(axis="x", bottom=False, labelbottom=False)
    for spine in ax_batch.spines.values():
        spine.set_visible(False)

    # Heatmap; its colorbar is added below, aligned with it.
    sns.heatmap(
        matrix,
        xticklabels=patients,
        yticklabels=question_labels,
        annot=False,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        cbar=False,
        ax=ax_heat,
        linewidths=0.5,
        linecolor=MISSING_COLOR,
    )
    ax_heat.set_xlabel("Patient ID", fontsize=12, labelpad=10)

    # Keep the strips aligned with the heatmap columns.
    ax_batch.set_xlim(ax_heat.get_xlim())
    ax_top.set_xlim(ax_heat.get_xlim())

    for spine in ax_heat.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1)

    # Mean agreement per question, coloured on the heatmap's scale.
    bar_colors = [cmap(norm(np.nan_to_num(v, nan=vmin))) for v in mean_agreement]
    ax_bar.barh(
        [x + 0.5 for x in range(n_questions)],
        mean_agreement,
        color=bar_colors,
        alpha=0.9,
        edgecolor="black",
        linewidth=0.5,
    )
    ax_bar.set_xlabel("Mean pairwise agreement", fontsize=12)
    ax_bar.set_xlim(vmin, vmax)

    # Lowest agreement at the top, on both shared y axes.
    ax_heat.set_ylim(n_questions, 0)
    ax_bar.set_ylim(n_questions, 0)

    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.tick_params(axis="y", which="both", left=False, labelleft=False)

    # Colorbar on the far right, as tall as the heatmap.
    heatmap_pos = ax_heat.get_position()
    cbar_ax = fig.add_axes((0.94, heatmap_pos.y0, 0.015, heatmap_pos.height))
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cbar_ax)
    cbar.set_label("Pairwise agreement", fontsize=12)

    fig.subplots_adjust(left=0.2, right=0.92, wspace=0.05, hspace=0.05)
    return fig


def draw_batch_legend(tables: dict[str, pd.DataFrame]) -> Figure:
    """Legend of the batch strip: one patch per batch."""
    batches = sorted(set(_patient_batches(tables[ANNOTATIONS_CSV])))
    colors = _batch_color_map(batches)
    handles = [mpatches.Patch(color=colors[b], label=b) for b in batches]
    fig, ax = plt.subplots(figsize=(4, max(1.5, 0.35 * len(batches))))
    fig.set_dpi(FIGURE_DPI)
    ax.legend(handles=handles, loc="center", frameon=False, fontsize=11)
    ax.axis("off")
    return fig


def plot_heatmap_barplot(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Panel c: the agreement heatmap with its strips and bars, and the legend of the month strip."""
    use_arial(size=None)
    save_pdf_svg_png(draw_heatmap_barplot(tables), Path(out_dir) / HEATMAP_STEM)
    save_pdf_svg_png(draw_batch_legend(tables), Path(out_dir) / LEGEND_STEM)
