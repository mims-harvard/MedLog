"""Figure 4 (San Diego, LLM-based SEP-1 abstraction): panels and their source data.

Panels a-b are schematics; only panel c is drawn from data.
"""

from src.figures.spec import Figure, Panel, Step

FIGURES = [
    Figure("fig4", "Figure 4", "San Diego, LLM-based SEP-1 quality abstraction", pilot="ucsdh"),
]

AGREEMENT = Step(
    key="ucsdh.agreement",
    pilot="ucsdh",
    compute="src.ucsdh.agreement:compute_source_data",
    inputs="data/ucsdh/medlog_data.csv (LLM answers per month, run, encounter and question)",
    files=(
        "fig4c_agreement_matrix.csv",
        "fig4c_question_mean_agreement.csv",
        "fig4c_patient_annotations.csv",
    ),
)

PANELS = [
    Panel(
        "fig4",
        "c",
        "Pairwise agreement of repeated LLM answers per patient and SEP-1 question, with record counts and month",
        AGREEMENT,
        sources=(
            "fig4c_agreement_matrix.csv",
            "fig4c_question_mean_agreement.csv",
            "fig4c_patient_annotations.csv",
        ),
        plot="src.ucsdh.agreement:plot_heatmap_barplot",
        outputs=("fig4c_agreement_heatmap", "fig4c_month_legend"),
    ),
]
