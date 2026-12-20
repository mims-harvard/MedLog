"""Figure 3 (Vietnam, wearable tetanus progression monitoring): panels and their source data."""

from src.figures.spec import Figure, Panel, Step

FIGURES = [
    Figure("fig3", "Figure 3", "Vietnam, tetanus progression from wearable PPG", pilot="vietnam"),
]

WAVEFORMS = Step(
    key="vietnam.waveforms",
    pilot="vietnam",
    compute="src.vietnam.waveforms:compute_source_data",
    inputs="data/vietnam/waveforms (raw PPG of the representative subject) and the raw alert export",
    files=("fig3a_ppg_waveforms.csv",),
)
ALERTS = Step(
    key="vietnam.alerts",
    pilot="vietnam",
    compute="src.vietnam.alerts:compute_source_data",
    inputs="data/vietnam/cleaned/alert_records.csv and endpoints.csv (cleaned alerts and Ablett endpoints)",
    files=(
        "fig3b_patient_trajectories.csv",
        "fig3b_alert_events.csv",
        "fig3cd_model_probability.csv",
        "fig3e_alert_reasons_by_hour.csv",
        "fig3f_alert_reasons_by_ablett.csv",
        "fig3g_clinician_response_by_hour.csv",
        "fig3h_clinician_response_by_ablett.csv",
    ),
)
BEAT_OVERLAY = Step(
    key="vietnam.beat_overlay",
    pilot="vietnam",
    compute="src.vietnam.beat_overlay:compute_source_data",
    inputs="data/vietnam/waveforms (raw PPG of the representative subject) and the raw alert export",
    files=("fig3i_beat_morphology.csv",),
)

PANELS = [
    Panel(
        "fig3",
        "a",
        "PPG waveforms by alert group (Subject 2), first 5 s of each window",
        WAVEFORMS,
        sources=("fig3a_ppg_waveforms.csv",),
        plot="src.vietnam.waveforms:plot_waveforms",
        outputs=("fig3a_ppg_waveforms",),
    ),
    Panel(
        "fig3",
        "b",
        "Patient trajectories (Ablett grade) and alert activity",
        ALERTS,
        sources=("fig3b_patient_trajectories.csv", "fig3b_alert_events.csv"),
        plot="src.vietnam.alerts:plot_patient_trajectories",
        outputs=("fig3b_patient_trajectories",),
    ),
    Panel(
        "fig3",
        "c",
        "Model probabilities, day vs. night",
        ALERTS,
        sources=("fig3cd_model_probability.csv",),
        plot="src.vietnam.alerts:plot_model_probability_day_night",
        outputs=("fig3c_model_probability_day_night",),
    ),
    Panel(
        "fig3",
        "d",
        "Model probabilities, weekday vs. weekend",
        ALERTS,
        sources=("fig3cd_model_probability.csv",),
        plot="src.vietnam.alerts:plot_model_probability_weekday_weekend",
        outputs=("fig3d_model_probability_weekday_weekend",),
    ),
    # The titles of panels e and g give the number of patients per phase, which only the f and h tables hold.
    Panel(
        "fig3",
        "e",
        "Alert reasons per hour of day, by Ablett phase",
        ALERTS,
        sources=("fig3e_alert_reasons_by_hour.csv", "fig3f_alert_reasons_by_ablett.csv"),
        plot="src.vietnam.alerts:plot_alert_reasons_by_hour",
        outputs=("fig3e_alert_reasons_by_hour",),
    ),
    Panel(
        "fig3",
        "f",
        "Alert reasons, proportions within Ablett phase",
        ALERTS,
        sources=("fig3f_alert_reasons_by_ablett.csv",),
        plot="src.vietnam.alerts:plot_alert_reasons_proportions",
        outputs=("fig3f_alert_reasons_by_ablett",),
    ),
    Panel(
        "fig3",
        "g",
        "Alerts handled vs. ignored per hour of day, by Ablett phase",
        ALERTS,
        sources=("fig3g_clinician_response_by_hour.csv", "fig3h_clinician_response_by_ablett.csv"),
        plot="src.vietnam.alerts:plot_clinician_response_by_hour",
        outputs=("fig3g_clinician_response_by_hour",),
    ),
    Panel(
        "fig3",
        "h",
        "Alerts handled vs. ignored, proportions within Ablett phase",
        ALERTS,
        sources=("fig3h_clinician_response_by_ablett.csv",),
        plot="src.vietnam.alerts:plot_clinician_response_proportions",
        outputs=("fig3h_clinician_response_by_ablett",),
    ),
    Panel(
        "fig3",
        "i",
        "Median beat morphology, dismissed alerts vs. baseline",
        BEAT_OVERLAY,
        sources=("fig3i_beat_morphology.csv",),
        plot="src.vietnam.beat_overlay:plot_beat_overlay",
        outputs=("fig3i_beat_morphology",),
    ),
]
