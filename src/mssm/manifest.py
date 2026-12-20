"""Figure 5 (New York, Mount Sinai patient attendance prediction): panels and their source data."""

from src.figures.spec import Figure, Panel, Step

FIGURES = [
    Figure("fig5", "Figure 5", "New York, patient attendance (no show) prediction", pilot="mssm"),
]

NO_SHOW = Step(
    key="mssm.no_show",
    pilot="mssm",
    compute="src.mssm.no_show:compute_source_data",
    inputs="data/mssm/cache/*.pkl (aggregates of the de-identified encounter table)",
    files=(
        "fig5a_roc_curve.csv",
        "fig5b_time_of_day.csv",
        "fig5c_appointment_changed.csv",
        "fig5d_patient_contacted.csv",
        "fig5ef_weather_by_day.csv",
        "fig5ef_weather_by_condition.csv",
    ),
)

PANELS = [
    Panel(
        "fig5",
        "a",
        "ROC curve of the deployed model",
        NO_SHOW,
        sources=("fig5a_roc_curve.csv",),
        plot="src.mssm.no_show:plot_roc_curve",
        outputs=("fig5a_roc_curve",),
    ),
    Panel(
        "fig5",
        "b",
        "Predicted vs. observed no show rate by time of day",
        NO_SHOW,
        sources=("fig5b_time_of_day.csv",),
        plot="src.mssm.no_show:plot_time_of_day",
        outputs=("fig5b_time_of_day",),
    ),
    Panel(
        "fig5",
        "c",
        "Predicted vs. observed no show rate by appointment change",
        NO_SHOW,
        sources=("fig5c_appointment_changed.csv",),
        plot="src.mssm.no_show:plot_appointment_changed",
        outputs=("fig5c_appointment_changed",),
    ),
    Panel(
        "fig5",
        "d",
        "Predicted vs. observed no show rate by patient outreach call",
        NO_SHOW,
        sources=("fig5d_patient_contacted.csv",),
        plot="src.mssm.no_show:plot_patient_contacted",
        outputs=("fig5d_patient_contacted",),
    ),
    Panel(
        "fig5",
        "e-f",
        "Change in no show rate (e) and AUROC (f) on severe weather days",
        NO_SHOW,
        sources=("fig5ef_weather_by_day.csv", "fig5ef_weather_by_condition.csv"),
        plot="src.mssm.no_show:plot_weather_event_deltas",
        outputs=("fig5ef_weather_event_deltas",),
    ),
]
