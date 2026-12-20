"""Numbers quoted in the New York results, from the cached aggregates in ``data/mssm/cache``."""

from __future__ import annotations

import pandas as pd

from src.mssm.no_show import _read_pickle

# Appointment hours of each time-of-day stratum.
TIME_OF_DAY_HOURS = {
    "Morning (04-11)": [4, 5, 6, 7, 8, 9, 10, 11],
    "Afternoon (12-16)": [12, 13, 14, 15, 16],
    "Evening (17-21)": [17, 18, 19, 20, 21],
    "Night (22-03)": [22, 23, 0, 1, 2, 3],
}
TIME_OF_DAY_HOURS["Morning, afternoon and night"] = (
    TIME_OF_DAY_HOURS["Morning (04-11)"] + TIME_OF_DAY_HOURS["Afternoon (12-16)"] + TIME_OF_DAY_HOURS["Night (22-03)"]
)


def _header(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def _calibration_gaps() -> None:
    """Observed minus predicted no show rate per stratum of panels b-d; below 0, the model over-predicts no shows."""
    _header("Calibration by stratum (Fig. 5b-d)")
    for pkl, x_col, name in [
        ("time_of_day.pkl", "time_of_day", "b: appointment time of day"),
        ("appt_changed.pkl", "Appointment_Changed", "c: appointment modified after the initial scheduling"),
        ("patient_called.pkl", "Patient_Called", "d: documented patient outreach call"),
    ]:
        d = _read_pickle(pkl).copy()
        d["gap_pp"] = (d["true_rate"] - d["mean_prob"]) * 100
        print(f"\n[{name}]")
        for _, r in d.iterrows():
            direction = "under-predicts no shows" if r["gap_pp"] > 0 else "over-predicts no shows"
            print(
                f"  {r[x_col]!s:<10} observed={r['true_rate'] * 100:5.1f}%  predicted={r['mean_prob'] * 100:5.1f}%  "
                f"gap={r['gap_pp']:+5.1f} pp  {direction}"
            )


def _evening_appointments() -> None:
    """Records, no show rates and service mix of the evening appointments (17:00-21:59)."""
    _header("Evening appointments (17:00-21:59)")
    hourly = _read_pickle("hourly_metrics.pkl")
    total_records = int(hourly["n_predictions"].sum())
    evening = hourly[(hourly["hour"] >= 17) & (hourly["hour"] <= 21)]
    evening_records = int(evening["n_predictions"].sum())
    predicted = (evening["mean_pred"] * evening["n_predictions"]).sum() / evening_records
    observed = (evening["base_rate"] * evening["n_predictions"]).sum() / evening_records
    print(f"Records at all hours: {total_records:,}")
    print(f"Evening records: {evening_records:,} ({evening_records / total_records * 100:.2f}% of all records)")
    print(f"Evening no show rate: observed {observed * 100:.1f}%, predicted {predicted * 100:.1f}%")
    print("Per hour:")
    for _, r in evening.iterrows():
        print(
            f"  {int(r['hour']):02d}:00  observed={r['base_rate'] * 100:5.1f}%  predicted={r['mean_pred'] * 100:5.1f}%  "
            f"n={int(r['n_predictions']):,}"
        )

    # Service mix per stratum: appointment counts summed over the stratum's hours, as shares of their total.
    print("\nService mix by time of day (three largest services, and women's health):")
    counts = _read_pickle("hour_domain_counts.pkl")
    for name, hours in TIME_OF_DAY_HOURS.items():
        by_service = counts.loc[hours].sum()
        share = by_service / by_service.sum() * 100
        top3 = ", ".join(f"{k} {v:.1f}%" for k, v in share.sort_values(ascending=False).head(3).items())
        print(f"  {name:<29} n={int(by_service.sum()):>9,}  {top3}; womens_health {share['womens_health']:.1f}%")


def _weather_effect() -> None:
    """No show rate and AUROC on severe weather events relative to days without one (Fig. 5e-f)."""
    _header("Severe weather events (Fig. 5e-f)")
    by_condition = _read_pickle("weather_results.pkl").set_index("label")
    normal_nsr = by_condition.loc["Normal Day", "base_rate"]
    normal_auroc = by_condition.loc["Normal Day", "auroc"]
    days = _read_pickle("weather_individual_days.pkl")
    events = days[days["type"] == "Weather Event"][["date", "auroc", "base_rate", "n"]].copy()
    # The heat wave (the whole of June) counts as one event next to the event days.
    heat = by_condition.loc["Heat Wave Month"]
    heat_row = pd.DataFrame([
        {"date": "Heat Wave Month", "auroc": heat["auroc"], "base_rate": heat["base_rate"], "n": int(heat["n"])}
    ])
    events = pd.concat([events, heat_row], ignore_index=True)
    events["no_show_increase_pp"] = (events["base_rate"] - normal_nsr) * 100
    events["auroc_decline"] = normal_auroc - events["auroc"]
    worst = events.loc[events["auroc_decline"].idxmax()]
    print(f"Days without severe weather events: no show rate {normal_nsr:.3f}, AUROC {normal_auroc:.3f}")
    print(
        f"No show rate across {len(events)} events: mean increase {events['no_show_increase_pp'].mean():+.2f} pp "
        f"(range {events['no_show_increase_pp'].min():+.1f} to {events['no_show_increase_pp'].max():+.1f})"
    )
    print(
        f"Largest AUROC decline: {worst['auroc_decline']:.3f} ({worst['auroc_decline'] / normal_auroc * 100:.1f}%) "
        f"on {worst['date']} (AUROC {worst['auroc']:.3f})"
    )


def main_stats() -> None:
    """Print the overall AUROC, the calibration gaps, the evening appointments and the weather effect."""
    _header("Overall performance (Fig. 5a)")
    print(f"AUROC across all records: {_read_pickle('overall_auroc.pkl')['overall_auroc']:.3f}")
    _calibration_gaps()
    _evening_appointments()
    _weather_effect()
