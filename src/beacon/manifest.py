"""Bern pilot (BEACON): Figure 2, Extended Data Figure 1 and Supplementary Figures 3-4."""

from src.figures.spec import Figure, Panel, Step

FIGURES = [
    Figure("fig2", "Figure 2", "Bern, BEACON ICU organ failure early warning", pilot="beacon"),
    Figure("edfig1", "Extended Data Figure 1", "Bern, BEACON performance across demographic groups", pilot="beacon"),
    Figure("sfig3", "Supplementary Figure 3", "Bern, clinician response excluding the first 2 h", pilot="beacon"),
    Figure(
        "sfig4", "Supplementary Figure 4", "Bern, Fig. 2h with the baseline split by lactate recency", pilot="beacon"
    ),
]

_PARQUET = "data/beacon/assembled.parquet (BEACON MedLog records, one row per five-minute prediction)"

EARLY_ALARMS = Step(
    key="beacon.early_alarms",
    pilot="beacon",
    compute="src.beacon.early_alarms:compute_source_data",
    inputs=_PARQUET,
    files=(
        "fig2b_alarms_per_patient.csv",
        "fig2c_first_hour_alarm_share.csv",
        "fig2d_hourly_alarms.csv",
    ),
)
FEATURE_RECENCY = Step(
    key="beacon.feature_recency",
    pilot="beacon",
    compute="src.beacon.feature_recency:compute_source_data",
    inputs=_PARQUET,
    files=(
        "fig2e_lactate_recency.csv",
        "fig2f_lactate_recency_value.csv",
        "fig2f_heatmap_layout.csv",
    ),
)
HUMAN_RESPONSE = Step(
    key="beacon.human_response",
    pilot="beacon",
    compute="src.beacon.human_response:compute_source_data",
    inputs=_PARQUET,
    files=(
        "fig2g_cumulative_incidence.csv",
        "fig2g_summary.csv",
        "sfig3a_cumulative_incidence.csv",
        "sfig3a_summary.csv",
    ),
)
RECENCY_RESPONSE = Step(
    key="beacon.recency_response",
    pilot="beacon",
    compute="src.beacon.recency_response:compute_source_data",
    inputs=_PARQUET,
    files=(
        "fig2h_test_density.csv",
        "fig2h_test_times.csv",
        "fig2h_summary.csv",
        "sfig3b_test_density.csv",
        "sfig3b_test_times.csv",
        "sfig3b_summary.csv",
        "sfig4_test_density.csv",
        "sfig4_test_times.csv",
        "sfig4_summary.csv",
        "stable3_recency_threshold_sensitivity.csv",  # Supplementary Table 3 (no plot)
    ),
)
FAIRNESS = Step(
    key="beacon.fairness",
    pilot="beacon",
    compute="src.beacon.fairness:compute_source_data",
    inputs=_PARQUET,
    files=(
        "fig2i_sex_auroc_disparity_cusum.csv",
        "edfig1a_auroc_circulatory.csv",
        "edfig1b_auroc_respiratory.csv",
    ),
)

PANELS = [
    Panel(
        "fig2",
        "b",
        "Alarms per patient in the first 72 h, by organ failure",
        EARLY_ALARMS,
        sources=("fig2b_alarms_per_patient.csv",),
        plot="src.beacon.early_alarms:plot_alarms_per_patient",
        outputs=("fig2b_alarms_per_patient_circulatory", "fig2b_alarms_per_patient_respiratory"),
    ),
    Panel(
        "fig2",
        "c",
        "Share of first-72-h alarms in the first hour",
        EARLY_ALARMS,
        sources=("fig2c_first_hour_alarm_share.csv",),
        plot="src.beacon.early_alarms:plot_early_alarm_fraction",
        outputs=("fig2c_first_hour_alarm_share", "fig2bc_legend"),
    ),
    Panel(
        "fig2",
        "d",
        "Hourly circulatory alarms over the first 72 h",
        EARLY_ALARMS,
        sources=("fig2d_hourly_alarms.csv",),
        plot="src.beacon.early_alarms:plot_hourly_alarms",
        outputs=("fig2d_hourly_alarms",),
    ),
    Panel(
        "fig2",
        "e",
        "Mean prediction by lactate recency",
        FEATURE_RECENCY,
        sources=("fig2e_lactate_recency.csv",),
        plot="src.beacon.feature_recency:plot_recency_barplot",
        outputs=("fig2e_lactate_recency",),
    ),
    # Panel f is drawn with axes as tall as those of panel e, which it measures from the panel e table.
    Panel(
        "fig2",
        "f",
        "Mean prediction by lactate value and recency",
        FEATURE_RECENCY,
        sources=("fig2f_lactate_recency_value.csv", "fig2f_heatmap_layout.csv", "fig2e_lactate_recency.csv"),
        plot="src.beacon.feature_recency:plot_recency_value_heatmap",
        outputs=("fig2f_lactate_recency_value",),
    ),
    Panel(
        "fig2",
        "g",
        "Cumulative probability of a lactate test around alarm onset",
        HUMAN_RESPONSE,
        sources=("fig2g_cumulative_incidence.csv", "fig2g_summary.csv"),
        plot="src.beacon.human_response:plot_cumulative_incidence",
        outputs=("fig2g_cumulative_incidence",),
    ),
    Panel(
        "fig2",
        "h",
        "First lactate test after onset, by lactate recency",
        RECENCY_RESPONSE,
        sources=("fig2h_test_density.csv", "fig2h_test_times.csv", "fig2h_summary.csv"),
        plot="src.beacon.recency_response:plot_recency_density",
        outputs=("fig2h_test_density",),
    ),
    Panel(
        "fig2",
        "i",
        "Sex AUROC disparity over 18-day windows and its CUSUM",
        FAIRNESS,
        sources=("fig2i_sex_auroc_disparity_cusum.csv",),
        plot="src.beacon.fairness:plot_disparity_cusum",
        outputs=("fig2i_sex_auroc_disparity_cusum",),
    ),
    Panel(
        "edfig1",
        "a-b",
        "AUROC overall and by sex and age, circulatory (a) and respiratory (b) failure",
        FAIRNESS,
        sources=("edfig1a_auroc_circulatory.csv", "edfig1b_auroc_respiratory.csv"),
        plot="src.beacon.fairness:plot_subgroup_auroc",
        outputs=("edfig1_subgroup_auroc",),
    ),
    Panel(
        "sfig3",
        "a",
        "Cumulative probability of a lactate test, first 2 h after admission excluded",
        HUMAN_RESPONSE,
        sources=("sfig3a_cumulative_incidence.csv", "sfig3a_summary.csv"),
        plot="src.beacon.human_response:plot_cumulative_incidence_2h",
        outputs=("sfig3a_cumulative_incidence",),
    ),
    Panel(
        "sfig3",
        "b",
        "First lactate test after onset by lactate recency, first 2 h after admission excluded",
        RECENCY_RESPONSE,
        sources=("sfig3b_test_density.csv", "sfig3b_test_times.csv", "sfig3b_summary.csv"),
        plot="src.beacon.recency_response:plot_recency_density_2h",
        outputs=("sfig3b_test_density",),
    ),
    Panel(
        "sfig4",
        "",
        "Fig. 2h with the baseline split by lactate recency",
        RECENCY_RESPONSE,
        sources=("sfig4_test_density.csv", "sfig4_test_times.csv", "sfig4_summary.csv"),
        plot="src.beacon.recency_response:plot_recency_density_stratified_baseline",
        outputs=("sfig4_test_density",),
    ),
]
