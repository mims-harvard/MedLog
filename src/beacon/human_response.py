"""Fig. 2g and Supplementary Fig. 3a (Bern): lactate tests around circulatory alarm onsets.

Analysis: for each novel circulatory alarm onset (rising edge of the alarm, no onset in the preceding
8 h, alarms in the admission window ignored) the time to the next and since the last arterial lactate
value is censored at 4 h and at the next or previous novel onset. Each onset gets 30 matched baseline
time points, drawn from the same patient's non-alarm records within 72 h, weighted 1/30 and censored at
4 h and at the nearest alarm onset. The analysis returns Kaplan-Meier cumulative incidence curves, a
patient-cluster bootstrap test of the difference at 4 h (2,000 resamples) and a Cox model (hazard of a
test ~ alarm + time since the last test, robust variance clustered on patient). The main analysis
ignores the first hour after admission (Fig. 2g); the sensitivity analysis ignores the first 2 h
(Supplementary Fig. 3a).

Plots: the cumulative incidence curves, each panel drawn from its source-data tables alone.

``recency_response`` (Fig. 2h) runs the same analysis with the same configuration and seed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.beacon.style import save_all, use_font

logger = logging.getLogger(__name__)

PATIENT = "patientid"
HORIZON_H = 4  # forward window (h) of the probability of a test, = max_forward_hours
MAIN_WINDOW_H = 1  # admission window of the main analysis (Fig. 2g): first-hour alarm suppression
SUPP_WINDOW_H = 2  # admission window of the sensitivity analysis (Supplementary Fig. 3)

# The alarm and its laboratory test. The lab_col value itself is not used, only its time to the next
# observation (ttn_col) and its recency (ttl_col), both in hours.
CIRC_LACTATE = {
    "alarm_col": "circ_alarm",
    "lab_col": "sample_a_Lac",
    "label": "Arterial Lactate",
    "ttn_col": "sample_a_Lac_time_to_next",
    "ttl_col": "sample_a_Lac_recency",
}

# Configuration of Fig. 2g-h and Supplementary Figs. 3-4 (the admission window is passed per run).
FIG2GH_CONFIG: dict[str, Any] = {
    "max_forward_hours": HORIZON_H,
    "max_backward_hours": 4,
    "min_hours_since_last_alarm": 8,
    "censor_at_next_alarm": True,
    "baseline_buffer_minutes": 0,
    "baseline_window_hours": 72,
    "n_bootstrap": 2000,  # patient-level cluster bootstrap (difference test)
    "n_baseline_draws": 30,  # matched baseline time points per alarm onset
    "bootstrap_seed": 42,
}

COLORS = {"alarm": "#971D2B", "baseline": "#888888", "onset": "#000000"}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def kaplan_meier(times, events, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier estimate (km_t, km_s); optional case weights (1/K for K baseline draws per onset)."""
    order = np.argsort(times)
    t = np.asarray(times)[order].astype(float)
    e = np.asarray(events)[order].astype(float)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=float)[order]
    uniq_t = np.unique(t)
    km_t, km_s = [0.0], [1.0]
    n_at_risk = w.sum()
    for ut in uniq_t:
        mask = t == ut
        d_i = (e[mask] * w[mask]).sum()
        n_i = w[mask].sum()
        if n_at_risk > 0 and d_i > 0:
            km_s.append(km_s[-1] * (1.0 - d_i / n_at_risk))
            km_t.append(ut)
        elif n_at_risk > 0:
            km_s.append(km_s[-1])
            km_t.append(ut)
        n_at_risk -= n_i
    return np.array(km_t), np.array(km_s)


def ci_at(km: tuple[np.ndarray, np.ndarray], t: float) -> float:
    """Cumulative incidence 1 - S(t) from a (km_t, km_s) Kaplan-Meier curve."""
    km_t, km_s = km
    idx = np.clip(np.searchsorted(km_t, t, side="right") - 1, 0, len(km_s) - 1)
    return 1.0 - km_s[idx]


def analyze_alarm_km(
    scores_df: pd.DataFrame,
    pair: dict[str, str],
    *,
    max_forward_hours: float,
    max_backward_hours: float,
    min_hours_since_last_alarm: float,
    ignore_first_hours: float,
    censor_at_next_alarm: bool,
    baseline_buffer_minutes: float,
    baseline_window_hours: float,
    n_bootstrap: int,
    n_baseline_draws: int,
    bootstrap_seed: int,
    patient_col: str = PATIENT,
    verbose: bool = True,
) -> dict[str, Any]:
    """Lab test timing around alarm onsets versus matched baseline time points, for one alarm and its lab.

    For each alarm onset (rising edge), the time to the next (forward) and since the last (backward)
    observation of the lab is censored at the analysis window and at the next or previous onset. The
    matched baseline draws ``n_baseline_draws`` (K) random non-alarm time points of the same patient
    within ``baseline_window_hours`` of each onset, weighted 1/K in the Kaplan-Meier curves and the Cox
    model and censored in the same way. Returns the onsets with their baseline draws (``pdf``,
    ``bl_long``), the forward and backward Kaplan-Meier curves, the patient-cluster bootstrap test of
    the difference at ``max_forward_hours`` (``ci_diff``) and the Cox model (hazard ~ is_alarm +
    time_since_last_lab, robust variance clustered on patient).

    All random draws come from one ``RandomState(bootstrap_seed)`` stream. ``verbose=False`` logs the
    diagnostics at debug level.
    """
    rng = np.random.RandomState(bootstrap_seed)
    log = logger.info if verbose else logger.debug

    scores = scores_df.copy()
    scores["datetime"] = pd.to_datetime(scores["datetime"])
    if scores["datetime"].dt.tz is not None:
        scores["datetime"] = scores["datetime"].dt.tz_convert(None)
    scores = scores[scores["rel_datetime"] >= ignore_first_hours * 3600].copy()

    result = _analyze_pair(
        scores,
        pair,
        rng,
        log,
        max_forward_hours=max_forward_hours,
        max_backward_hours=max_backward_hours,
        min_hours_since_last_alarm=min_hours_since_last_alarm,
        censor_at_next_alarm=censor_at_next_alarm,
        baseline_buffer_h=baseline_buffer_minutes / 60.0,
        baseline_window_hours=baseline_window_hours,
        n_bootstrap=n_bootstrap,
        patient_col=patient_col,
        n_baseline_draws=n_baseline_draws,
    )
    if result is None:
        raise RuntimeError(f"no {pair['alarm_col']} onset with a matched baseline time point")  # noqa: TRY003
    return result


def _analyze_pair(  # noqa: C901
    scores,
    pair,
    rng,
    log,
    *,
    max_forward_hours,
    max_backward_hours,
    min_hours_since_last_alarm,
    censor_at_next_alarm,
    baseline_buffer_h,
    baseline_window_hours,
    n_bootstrap,
    patient_col,
    n_baseline_draws,
):
    """The analysis of :func:`analyze_alarm_km` on the records after the admission window."""
    from lifelines import CoxPHFitter

    alarm_col = pair["alarm_col"]
    lab_col = pair["lab_col"]
    label = pair.get("label", lab_col)
    ttn_col = pair["ttn_col"]
    ttl_col = pair["ttl_col"]
    alarm_label = alarm_col.replace("_alarm", "").replace("_", " ").upper()

    # ── Detect alarm onsets ───────────────────────────────────────────────
    needed = [patient_col, "datetime", "rel_datetime", alarm_col, ttn_col, ttl_col]
    s = scores[needed].sort_values([patient_col, "datetime"])
    s["prev_alarm"] = s.groupby(patient_col)[alarm_col].shift(1).fillna(0)
    onset_mask = (s[alarm_col] == 1) & (s["prev_alarm"] == 0)

    # All onsets (before the minimum-gap filter), for censoring the baseline windows
    all_onsets = s.loc[onset_mask].copy()
    all_onset_times_by_pid = {pid: np.sort(grp["datetime"].values) for pid, grp in all_onsets.groupby(patient_col)}

    # ── Filter onsets by min gap ──────────────────────────────────────────
    onsets = all_onsets.copy()
    if min_hours_since_last_alarm is not None:
        onsets = onsets.sort_values([patient_col, "datetime"])
        onsets["prev_onset_t"] = onsets.groupby(patient_col)["datetime"].shift(1)
        gap_h = (onsets["datetime"] - onsets["prev_onset_t"]).dt.total_seconds() / 3600
        onsets = onsets[gap_h.isna() | (gap_h >= min_hours_since_last_alarm)]
        onsets = onsets.drop(columns=["prev_onset_t"])

    # ── Competing alarm times (for censoring) ─────────────────────────────
    if censor_at_next_alarm:
        onsets = onsets.sort_values([patient_col, "datetime"])
        onsets["next_onset_t"] = onsets.groupby(patient_col)["datetime"].shift(-1)
        onsets["time_to_next_alarm_h"] = (onsets["next_onset_t"] - onsets["datetime"]).dt.total_seconds() / 3600
        onsets["prev_onset_t2"] = onsets.groupby(patient_col)["datetime"].shift(1)
        onsets["time_since_prev_alarm_h"] = (onsets["datetime"] - onsets["prev_onset_t2"]).dt.total_seconds() / 3600

    # ── Non-alarm rows for baseline ───────────────────────────────────────
    non_alarm = s[s[alarm_col] == 0].copy()
    # not dict(groupby): dict() would call GroupBy.keys, which is an attribute here
    non_alarm_by_pid = {pid: grp for pid, grp in non_alarm.groupby(patient_col)}  # noqa: C416

    # ── Build paired records ──────────────────────────────────────────────
    rows = []
    for _, onset in onsets.iterrows():
        pid = onset[patient_col]
        t_alarm = onset["datetime"]

        # Forward
        fwd_ttn = onset[ttn_col]
        fwd_event = 1
        if np.isnan(fwd_ttn) or fwd_ttn > max_forward_hours:
            fwd_ttn = max_forward_hours
            fwd_event = 0
        if (
            censor_at_next_alarm
            and not np.isnan(onset.get("time_to_next_alarm_h", np.nan))
            and onset["time_to_next_alarm_h"] < fwd_ttn
        ):
            fwd_ttn = onset["time_to_next_alarm_h"]
            fwd_event = 0

        # Backward
        bwd_ttl = onset[ttl_col]
        bwd_event = 1
        if np.isnan(bwd_ttl) or bwd_ttl > max_backward_hours:
            bwd_ttl = max_backward_hours
            bwd_event = 0
        if (
            censor_at_next_alarm
            and not np.isnan(onset.get("time_since_prev_alarm_h", np.nan))
            and onset["time_since_prev_alarm_h"] < bwd_ttl
        ):
            bwd_ttl = onset["time_since_prev_alarm_h"]
            bwd_event = 0

        # Raw times for density (drop missing / beyond-window; do not pile at max bin)
        ttn0 = onset[ttn_col]
        ttl0 = onset[ttl_col]
        raw_fwd = np.nan if (np.isnan(ttn0) or ttn0 > max_forward_hours) else ttn0
        raw_bwd = np.nan if (np.isnan(ttl0) or ttl0 > max_backward_hours) else ttl0

        # Baseline pool
        if pid not in non_alarm_by_pid:
            continue
        cand = non_alarm_by_pid[pid]
        dt_h = (cand["datetime"] - t_alarm).dt.total_seconds() / 3600
        eligible = cand[(dt_h.abs() >= baseline_buffer_h) & (dt_h.abs() <= baseline_window_hours)]
        if len(eligible) == 0:
            continue

        rows.append({
            patient_col: pid,
            "alarm_time": t_alarm,
            "alarm_hours_since_admission": onset["rel_datetime"] / 3600,
            "fwd_time": fwd_ttn,
            "fwd_event": fwd_event,
            "bwd_time": bwd_ttl,
            "bwd_event": bwd_event,
            "raw_fwd": raw_fwd,
            "raw_bwd": raw_bwd,
            "time_since_last_lab": bwd_ttl,
            "bl_ttn_pool": eligible[ttn_col].values,
            "bl_ttl_pool": eligible[ttl_col].values,
            "bl_datetime_pool": eligible["datetime"].values,
            "bl_hours_since_admission_pool": eligible["rel_datetime"].values / 3600,
        })

    if not rows:
        logger.warning("[SKIP] No valid pairs for %s", alarm_col)
        return None

    pdf = pd.DataFrame(rows)
    log("=" * 70)
    log("%s → %s", alarm_label, label)
    log("  Alarm onsets with baseline pairs: %d", len(pdf))
    log("  Unique patients: %d", pdf[patient_col].nunique())

    # ── Helper: time to nearest alarm from arbitrary timepoint ─────────────
    def _time_to_nearest_alarm(dt, pid, direction="forward"):
        """Hours from ``dt`` to the patient's nearest alarm onset in ``direction`` (NaN if none)."""
        if pid not in all_onset_times_by_pid:
            return np.nan
        atimes = all_onset_times_by_pid[pid]
        dt64 = np.datetime64(dt, "ns") if not isinstance(dt, np.datetime64) else dt
        if direction == "forward":
            future = atimes[atimes > dt64]
            if len(future) == 0:
                return np.nan
            return (future[0] - dt64) / np.timedelta64(1, "h")
        past = atimes[atimes < dt64]
        if len(past) == 0:
            return np.nan
        return (dt64 - past[-1]) / np.timedelta64(1, "h")

    # ── Draw one baseline realization (with alarm censoring) ──────────────
    def _draw_baseline(row, rng_, max_fwd, max_bwd):
        i = rng_.randint(len(row["bl_ttn_pool"]))
        bl_ttn = row["bl_ttn_pool"][i]
        bl_ttl = row["bl_ttl_pool"][i]
        bl_dt = row["bl_datetime_pool"][i]
        bl_hsa = row["bl_hours_since_admission_pool"][i]  # reported only, not used for censoring
        pid = row[patient_col]

        # --- Forward: censor at max window AND at next alarm ----------
        raw_bl_fwd = np.nan if (np.isnan(bl_ttn) or bl_ttn > max_fwd) else bl_ttn

        bl_fwd_event = 1
        if np.isnan(bl_ttn) or bl_ttn > max_fwd:
            bl_ttn = max_fwd
            bl_fwd_event = 0

        # Censor at next alarm (symmetric with alarm arm)
        t_to_next_alarm = _time_to_nearest_alarm(bl_dt, pid, direction="forward")
        if not np.isnan(t_to_next_alarm) and t_to_next_alarm < bl_ttn:
            bl_ttn = t_to_next_alarm
            bl_fwd_event = 0

        # --- Backward: censor at max window AND at previous alarm -----
        raw_bl_bwd = np.nan if (np.isnan(bl_ttl) or bl_ttl > max_bwd) else bl_ttl

        bl_bwd_event = 1
        if np.isnan(bl_ttl) or bl_ttl > max_bwd:
            bl_ttl = max_bwd
            bl_bwd_event = 0

        # Censor at previous alarm (symmetric with alarm arm)
        t_since_prev_alarm = _time_to_nearest_alarm(bl_dt, pid, direction="backward")
        if not np.isnan(t_since_prev_alarm) and t_since_prev_alarm < bl_ttl:
            bl_ttl = t_since_prev_alarm
            bl_bwd_event = 0

        return (bl_ttn, bl_fwd_event, bl_ttl, bl_bwd_event, raw_bl_fwd, raw_bl_bwd, bl_hsa)

    bl = pdf.apply(lambda r: _draw_baseline(r, rng, max_forward_hours, max_backward_hours), axis=1)
    pdf["bl_fwd_time"] = bl.apply(lambda x: x[0])
    pdf["bl_fwd_event"] = bl.apply(lambda x: x[1])
    pdf["bl_bwd_time"] = bl.apply(lambda x: x[2])
    pdf["bl_bwd_event"] = bl.apply(lambda x: x[3])
    pdf["raw_bl_fwd"] = bl.apply(lambda x: x[4])
    pdf["raw_bl_bwd"] = bl.apply(lambda x: x[5])
    pdf["bl_hours_since_admission"] = bl.apply(lambda x: x[6])

    # ── Baseline draws: draw 0 above, draws 1..K-1 from the same RNG stream ──
    K = int(n_baseline_draws)
    bl_cols = [
        "bl_fwd_time",
        "bl_fwd_event",
        "bl_bwd_time",
        "bl_bwd_event",
        "raw_bl_fwd",
        "raw_bl_bwd",
        "bl_hours_since_admission",
    ]
    draws = [pdf[[patient_col, *bl_cols]].assign(onset_idx=np.arange(len(pdf)), draw=0)]
    for k in range(1, K):
        extra = pdf.apply(lambda r: _draw_baseline(r, rng, max_forward_hours, max_backward_hours), axis=1)
        dk = pd.DataFrame(extra.tolist(), columns=bl_cols, index=pdf.index)
        dk.insert(0, patient_col, pdf[patient_col].values)
        draws.append(dk.assign(onset_idx=np.arange(len(pdf)), draw=k))
    bl_long = pd.concat(draws, ignore_index=True)
    bl_long["w"] = 1.0 / K
    log("  Baseline time points per onset: %d (each weighted 1/%d)", K, K)

    # ── KM curves ─────────────────────────────────────────────────────────
    km_fwd_alarm = kaplan_meier(pdf["fwd_time"].values, pdf["fwd_event"].values)
    km_fwd_base = kaplan_meier(bl_long["bl_fwd_time"].values, bl_long["bl_fwd_event"].values, bl_long["w"].values)
    km_bwd_alarm = kaplan_meier(pdf["bwd_time"].values, pdf["bwd_event"].values)
    km_bwd_base = kaplan_meier(bl_long["bl_bwd_time"].values, bl_long["bl_bwd_event"].values, bl_long["w"].values)

    # ── Bootstrap of the forward curves ───────────────────────────────────
    pids = pdf[patient_col].unique()
    pid_groups = {pid: pdf[pdf[patient_col] == pid] for pid in pids}

    boot_fwd_alarm, boot_fwd_base = [], []

    # patient-level cluster bootstrap reusing each patient's K stored draws
    bl_by_pid = {pid: g for pid, g in bl_long.groupby(patient_col)}  # noqa: C416
    for _ in range(n_bootstrap):
        boot_pids = rng.choice(pids, size=len(pids), replace=True)
        A = pd.concat([pid_groups[p] for p in boot_pids])
        Bl = pd.concat([bl_by_pid[p] for p in boot_pids])
        boot_fwd_alarm.append(kaplan_meier(A["fwd_time"].values, A["fwd_event"].values))
        boot_fwd_base.append(kaplan_meier(Bl["bl_fwd_time"].values, Bl["bl_fwd_event"].values, Bl["w"].values))

    # ── Bootstrap test: alarm - baseline cumulative incidence at the horizon ──
    # Uses the patient-level cluster bootstrap above; two-sided p = 2 x smaller tail share (with +1
    # correction). Consistent with the clustered Cox model.
    h_ = max_forward_hours
    boot_diff = np.array([ci_at(a_, h_) - ci_at(b_, h_) for a_, b_ in zip(boot_fwd_alarm, boot_fwd_base)])
    n_b = len(boot_diff)
    ci_diff = {
        "horizon_h": h_,
        "diff": ci_at(km_fwd_alarm, h_) - ci_at(km_fwd_base, h_),
        "lo": np.percentile(boot_diff, 2.5) if n_b else np.nan,
        "hi": np.percentile(boot_diff, 97.5) if n_b else np.nan,
        "p_boot": min(
            1.0,
            2 * min((np.sum(boot_diff <= 0) + 1) / (n_b + 1), (np.sum(boot_diff >= 0) + 1) / (n_b + 1)),
        )
        if n_b
        else np.nan,
        "n_bootstrap": n_b,
    }
    log(
        "  Cumulative incidence at %s h, alarm - baseline: %+.1f pp (95%% CI %+.1f to %+.1f), "
        "patient-cluster bootstrap p = %.4f (B = %d)",
        h_,
        100 * ci_diff["diff"],
        100 * ci_diff["lo"],
        100 * ci_diff["hi"],
        ci_diff["p_boot"],
        n_b,
    )

    # ── Cox PH model ─────────────────────────────────────────────────────
    cox_alarm = pdf[["fwd_time", "fwd_event", "time_since_last_lab", patient_col]].copy()
    cox_alarm["is_alarm"] = 1
    cox_alarm["w"] = 1.0

    cox_base = bl_long[["bl_fwd_time", "bl_fwd_event", "bl_bwd_time", patient_col, "w"]].copy()
    cox_base = cox_base.rename(
        columns={"bl_fwd_time": "fwd_time", "bl_fwd_event": "fwd_event", "bl_bwd_time": "time_since_last_lab"}
    )
    cox_base["is_alarm"] = 0

    cox_df = pd.concat([cox_alarm, cox_base], ignore_index=True)
    cox_df = cox_df[cox_df["fwd_time"] > 0].copy()

    cox_covariates = ["is_alarm", "time_since_last_lab"]
    cox_df = cox_df.dropna(subset=cox_covariates)

    log("  === Cox PH model (forward) ===")
    log("  hazard(lab) ~ %s", " + ".join(cox_covariates))
    log("  Clustered SE on patient (n_clusters=%d, n_obs=%d)", cox_df[patient_col].nunique(), len(cox_df))

    cph = CoxPHFitter()
    try:
        cph.fit(
            cox_df[["fwd_time", "fwd_event", *cox_covariates, patient_col, "w"]],
            duration_col="fwd_time",
            event_col="fwd_event",
            cluster_col=patient_col,  # robust (sandwich) variance clustered on patient
            weights_col="w",
            robust=True,
        )
        summary_cols = ["coef", "exp(coef)", "se(coef)", "z", "p", "exp(coef) lower 95%", "exp(coef) upper 95%"]
        for line in cph.summary[summary_cols].to_string().splitlines():
            log("    %s", line)
    except Exception as e:
        logger.warning("  Cox model failed: %s", e)
        cph = None

    # ── Summary ───────────────────────────────────────────────────────────
    def _km_median(km_t, km_s):
        below = km_s <= 0.5
        return km_t[below][0] if below.any() else np.nan

    log("  KM median fwd:  alarm=%.2fh  baseline=%.2fh", _km_median(*km_fwd_alarm), _km_median(*km_fwd_base))
    log("  KM median bwd:  alarm=%.2fh  baseline=%.2fh", _km_median(*km_bwd_alarm), _km_median(*km_bwd_base))
    log(
        "  Raw median fwd: alarm=%.2fh  baseline=%.2fh",
        np.nanmedian(pdf["raw_fwd"]),
        np.nanmedian(bl_long["raw_bl_fwd"]),
    )

    return {
        "pdf": pdf,
        "cox": cph,
        "km_fwd_alarm": km_fwd_alarm,
        "km_fwd_base": km_fwd_base,
        "km_bwd_alarm": km_bwd_alarm,
        "km_bwd_base": km_bwd_base,
        "bl_long": bl_long,  # all baseline draws (K rows per onset, weight w = 1/K)
        "n_baseline_draws": K,
        "ci_diff": ci_diff,  # bootstrap test of the difference at the horizon
    }


# ---------------------------------------------------------------------------
# Source data: BEACON records -> tables
# ---------------------------------------------------------------------------


def load_records() -> pd.DataFrame:
    """The columns the analysis reads, from the age-filtered records, with the patient column named ``patientid``."""
    from src.beacon.data import load_assembled, parquet_columns

    patient_col = "patientid" if "patientid" in parquet_columns() else "patient_id"
    columns = [patient_col, "datetime", "rel_datetime", *(CIRC_LACTATE[k] for k in ("alarm_col", "ttn_col", "ttl_col"))]
    return load_assembled(columns).rename(columns={"patient_id": PATIENT})


def run_analysis(records: pd.DataFrame, window_h: int, verbose: bool = False) -> dict[str, Any]:
    """analyze_alarm_km with the configuration of Fig. 2g-h and the admission window ``window_h`` (h)."""
    return analyze_alarm_km(records, CIRC_LACTATE, ignore_first_hours=window_h, verbose=verbose, **FIG2GH_CONFIG)


def cumulative_incidence_table(r: dict[str, Any]) -> pd.DataFrame:
    """Cumulative incidence (1 - Kaplan-Meier) curves, alarm vs control, forward and backward."""
    curves = {
        ("alarm", "forward"): r["km_fwd_alarm"],
        ("control", "forward"): r["km_fwd_base"],
        ("alarm", "backward"): r["km_bwd_alarm"],
        ("control", "backward"): r["km_bwd_base"],
    }
    rows = []
    for (cond, direction), (km_t, km_s) in curves.items():
        sign = 1 if direction == "forward" else -1
        for t, surv in zip(km_t, km_s):
            rows.append({
                "alarm": "Circulatory",
                "condition": cond,
                "direction": direction,
                "hours_relative_to_alarm": sign * t,
                "cumulative_incidence": 1.0 - surv,
            })
    return pd.DataFrame(rows)


def summary_table(r: dict[str, Any], window_h: int) -> pd.DataFrame:
    """One row: onsets, probabilities of a test within 4 h, Cox hazard ratio and bootstrap test."""
    cox = r["cox"].summary.loc["is_alarm"]
    return pd.DataFrame([
        {
            "admission_window_h": window_h,
            "onsets": len(r["pdf"]),
            "patients": r["pdf"][PATIENT].nunique(),
            "baseline_draws": r["n_baseline_draws"],
            "p_lab_4h_alarm": ci_at(r["km_fwd_alarm"], HORIZON_H),
            "p_lab_4h_baseline": ci_at(r["km_fwd_base"], HORIZON_H),
            "hr": cox["exp(coef)"],
            "hr_lo": cox["exp(coef) lower 95%"],
            "hr_hi": cox["exp(coef) upper 95%"],
            "p": cox["p"],
            "diff_4h": r["ci_diff"]["diff"],
            "diff_lo": r["ci_diff"]["lo"],
            "diff_hi": r["ci_diff"]["hi"],
            "p_boot": r["ci_diff"]["p_boot"],
            "n_bootstrap": r["ci_diff"]["n_bootstrap"],
        }
    ])


def _log_summary(summary: pd.DataFrame) -> None:
    row = summary.iloc[0]
    logger.info(
        "admission window %d h: %d onsets (%d patients); P(lab within %d h) %.0f%% vs %.0f%%; "
        "HR %.2f (95%% CI %.2f-%.2f), p = %.1e; difference %+.1f pp (95%% CI %+.1f to %+.1f), bootstrap p = %.4f",
        row["admission_window_h"],
        row["onsets"],
        row["patients"],
        HORIZON_H,
        100 * row["p_lab_4h_alarm"],
        100 * row["p_lab_4h_baseline"],
        row["hr"],
        row["hr_lo"],
        row["hr_hi"],
        row["p"],
        100 * row["diff_4h"],
        100 * row["diff_lo"],
        100 * row["diff_hi"],
        row["p_boot"],
    )


def compute_source_data() -> dict[str, pd.DataFrame]:
    """Run the analysis for both admission windows and return the tables of Fig. 2g and Supplementary Fig. 3a."""
    records = load_records()
    logger.info("cohort: %s records, %d patients", f"{len(records):,}", records[PATIENT].nunique())

    main = run_analysis(records, MAIN_WINDOW_H, verbose=True)
    supp = run_analysis(records, SUPP_WINDOW_H)
    tables = {
        "fig2g_cumulative_incidence.csv": cumulative_incidence_table(main),
        "fig2g_summary.csv": summary_table(main, MAIN_WINDOW_H),
        "sfig3a_cumulative_incidence.csv": cumulative_incidence_table(supp),
        "sfig3a_summary.csv": summary_table(supp, SUPP_WINDOW_H),
    }
    _log_summary(tables["fig2g_summary.csv"])
    _log_summary(tables["sfig3a_summary.csv"])
    return tables


# ---------------------------------------------------------------------------
# Plots: source-data tables -> panels
# ---------------------------------------------------------------------------


def _curve(h: pd.DataFrame, condition: str, direction: str) -> tuple[np.ndarray, np.ndarray]:
    """(x, cumulative incidence) of one curve; x < 0 for the backward direction."""
    c = h[(h["condition"] == condition) & (h["direction"] == direction)]
    return c["hours_relative_to_alarm"].to_numpy(), c["cumulative_incidence"].to_numpy()


def _cumulative_incidence_figure(h: pd.DataFrame, stats: pd.Series, max_hours: float = 4, figsize=(4, 3)):
    """Cumulative incidence (1 - Kaplan-Meier) of alarm and baseline windows, forward and backward.

    h: a cumulative incidence table; stats: the row of the matching summary table.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Forward curves
    ax.step(
        *_curve(h, "alarm", "forward"),
        where="post",
        color=COLORS["alarm"],
        lw=2,
        label=f"Alarm (n={int(stats['onsets'])})",
    )
    ax.step(*_curve(h, "control", "forward"), where="post", color=COLORS["baseline"], lw=2, label="Baseline")

    # Backward curves (negative x)
    ax.step(*_curve(h, "alarm", "backward"), where="post", color=COLORS["alarm"], lw=2)
    ax.step(*_curve(h, "control", "backward"), where="post", color=COLORS["baseline"], lw=2)

    ax.axvline(0, color=COLORS["onset"], ls="-", lw=1.5, zorder=5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(-max_hours, max_hours)
    ax.set_ylabel("P(lab observed)")
    ax.set_xlabel("Hours relative to alarm onset")
    ax.grid(True, alpha=0.25, linestyle="--")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9)

    fig.tight_layout()

    logger.info("  Cox HR(alarm) = %.2f (%.2f-%.2f), p=%.4f", stats["hr"], stats["hr_lo"], stats["hr_hi"], stats["p"])
    logger.info("  Difference at 4 h: %+.1f pp, bootstrap p=%.4f", 100 * stats["diff_4h"], stats["p_boot"])
    return fig


def _plot_cumulative_incidence(tables: dict[str, pd.DataFrame], out_dir: Path, stem: str) -> None:
    use_font(sans_math=False)
    fig = _cumulative_incidence_figure(
        tables[f"{stem}_cumulative_incidence.csv"], tables[f"{stem}_summary.csv"].iloc[0]
    )
    save_all(fig, Path(out_dir) / f"{stem}_cumulative_incidence")
    plt.close(fig)


def plot_cumulative_incidence(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Fig. 2g: cumulative probability of a lactate test around circulatory alarm onsets (1-h admission window)."""
    _plot_cumulative_incidence(tables, out_dir, "fig2g")


def plot_cumulative_incidence_2h(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Supplementary Fig. 3a: Fig. 2g with the first 2 h after admission excluded."""
    _plot_cumulative_incidence(tables, out_dir, "sfig3a")
