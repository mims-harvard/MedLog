"""Fig. 2h, Supplementary Figs. 3b and 4 and Supplementary Table 3 (Bern): first lactate test after alarm
onset, by lactate recency.

Analysis: the analysis of Fig. 2g (``human_response.analyze_alarm_km``, same configuration and seed) is
run for the 1-h (Fig. 2h) and the 2-h admission window (Supplementary Fig. 3b). The novel circulatory
alarm onsets are split by lactate recency: a lactate test in the preceding hour ("recent") or not ("no
recent"), from the raw time since the last test. Per stratum and for the pooled baseline:

- a weighted Gaussian KDE (bandwidth factor 0.3) of the time to the first lactate test within 4 h,
  multiplied by the share of windows with such a test, so that the curve integrates to that share;
- the Kaplan-Meier probability of a test within 4 h, its patient-cluster bootstrap interval and the
  bootstrap test of the difference to the baseline (2,000 resamples, seed 42);
- the Cox model of Fig. 2g fitted on the stratum against the baseline.

The times of these first tests are also exported for each panel, with the weights of the KDE and the
rows drawn in the rug (``*_test_times.csv``; ``in_rug``: every alarm window and draw 0 of the baseline,
so one tick per onset).

Supplementary Fig. 4 splits the baseline draws by the same rule and compares each alarm stratum with the
baseline stratum of the same recency. Supplementary Table 3 repeats the split with thresholds of 0.5 to
2 h (no plot).

Plots: the rate-scaled densities, each drawn from its density, test-times and summary tables alone, with
a rug of the first tests under the curves.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
from scipy.stats import gaussian_kde

from src.beacon.human_response import HORIZON_H, PATIENT, ci_at, load_records, run_analysis
from src.beacon.style import save_all, use_font

logger = logging.getLogger(__name__)

RECENT_CUT_H = 1  # "recent lactate": a lactate test in the preceding hour
KDE_BW = 0.3  # bandwidth factor of gaussian_kde
N_BOOT, SEED = 2000, 42
RECENT_CUTS_H = [0.5, 1.0, 1.5, 2.0]  # thresholds of Supplementary Table 3
GRID_H = np.arange(401) / 100.0  # 401 points, 0 to 4 h

# Admission window (h, alarms in the first hours after ICU admission excluded) -> panel, tables and output
WINDOWS: dict[int, dict[str, str]] = {
    1: {"title": "Fig. 2h", "stem": "fig2h"},
    2: {"title": "Supplementary Fig. 3b", "stem": "sfig3b"},
}
STRATIFIED_BASELINE_STEM = "sfig4"  # Supplementary Fig. 4: Fig. 2h with the baseline split by lactate recency
THRESHOLD_TABLE = "stable3_recency_threshold_sensitivity.csv"  # Supplementary Table 3 (no plot)


def _table_names(stem: str) -> dict[str, str]:
    """Source-data tables of one panel: the curves, the test times under them and the summary per group."""
    return {
        "density": f"{stem}_test_density.csv",
        "tests": f"{stem}_test_times.csv",
        "summary": f"{stem}_summary.csv",
    }


LABELS = {
    "alarm_no_recent_lactate": "Alarm, no lactate in preceding hour",
    "alarm_recent_lactate": "Alarm, lactate in preceding hour",
    "baseline": "Baseline",
}
LABELS_SB = {
    **LABELS,
    "baseline_no_recent_lactate": "Baseline, no lactate in preceding hour",
    "baseline_recent_lactate": "Baseline, lactate in preceding hour",
}
PAIRS_SB = {"alarm_no_recent_lactate": "baseline_no_recent_lactate", "alarm_recent_lactate": "baseline_recent_lactate"}

# Plot settings
YLABEL = "P(first lactate test)"  # a probability density per hour: height x width is a probability
GROUP_ORDER = ["alarm_no_recent_lactate", "alarm_recent_lactate", "baseline"]  # drawing and legend order
COLORS = {"alarm_no_recent_lactate": "#971D2B", "alarm_recent_lactate": "#C4727D", "baseline": "#888888"}
ORDER_SB = [  # pairs of the same recency next to each other
    "alarm_no_recent_lactate",
    "baseline_no_recent_lactate",
    "alarm_recent_lactate",
    "baseline_recent_lactate",
]
COLORS_SB = {**COLORS, "baseline_no_recent_lactate": "#555555", "baseline_recent_lactate": "#AAAAAA"}

# Fig. 2h and Supplementary Fig. 3b, and the taller Supplementary Fig. 4, whose curves are as tall as those
# of Fig. 2h (1.75 in) above its four-row rug. The legend sits a fixed distance below the axes.
FIG2H_FIGSIZE = (4, 3.4)
FIG2H_LEGEND_OFFSET_IN = 0.32
SFIG4_FIGSIZE = (4, 3.73)
SFIG4_LEGEND_OFFSET_IN = 0.35
# Rug of the first tests under the curves: one row of ticks per group below y = 0
RUG_ROW = 0.07  # row height as a share of the highest curve
RUG_MS, RUG_MEW, RUG_ALPHA = 5, 0.8, 0.6  # tick marker size and edge width (pt), opacity


def _check(ok: bool | np.bool_, message: str) -> None:
    """Stop with ``message`` when a consistency check fails."""
    if not ok:
        raise RuntimeError(message)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def km_ci_at(t, e, w=None, h: float = HORIZON_H) -> float:
    """1 - S(h) of the weighted product-limit estimator (the estimator of human_response.kaplan_meier)."""
    t, e = np.asarray(t, float), np.asarray(e, float)
    if len(t) == 0:
        return np.nan
    w = np.ones(len(t)) if w is None else np.asarray(w, float)
    ut, inv = np.unique(t, return_inverse=True)
    d = np.bincount(inv, weights=e * w, minlength=len(ut))  # weighted events per time
    n = np.bincount(inv, weights=w, minlength=len(ut))
    at_risk = n[::-1].cumsum()[::-1]  # weight with time >= ut
    k = ut <= h
    return 1.0 - np.prod(np.where(at_risk[k] > 0, 1.0 - d[k] / at_risk[k], 1.0))


def cluster_bootstrap(pdf, bl_long, masks, n_boot=N_BOOT, seed=SEED, bl_masks=None) -> dict[str, np.ndarray]:
    """Patient-cluster bootstrap of the Kaplan-Meier probability of a test within HORIZON_H.

    Resamples the patients with alarm onsets with replacement and keeps each patient's onsets and
    baseline draws together, so all strata and the pooled baseline share every resample.
    masks: {group: boolean mask over the onsets}. Returns {group: (n_boot,) array} plus "baseline" (pooled).
    bl_masks: optional {group: boolean mask over the baseline draws} for baseline strata.
    """
    pid_a, pid_b = pdf[PATIENT].to_numpy(), bl_long[PATIENT].to_numpy()
    pids = np.unique(pid_a)
    idx_a = {p: np.flatnonzero(pid_a == p) for p in pids}
    idx_b = {p: np.flatnonzero(pid_b == p) for p in pids}
    ta, ea = pdf["fwd_time"].to_numpy(float), pdf["fwd_event"].to_numpy(float)
    tb, eb = bl_long["bl_fwd_time"].to_numpy(float), bl_long["bl_fwd_event"].to_numpy(float)
    wb = bl_long["w"].to_numpy(float)
    rng = np.random.default_rng(seed)
    bl_masks = bl_masks or {}
    out = {g: np.empty(n_boot) for g in [*masks, "baseline", *bl_masks]}
    for k in range(n_boot):
        bp = rng.choice(pids, len(pids), replace=True)
        sa = np.concatenate([idx_a[p] for p in bp])
        sb = np.concatenate([idx_b[p] for p in bp])
        for g, m in masks.items():
            s = sa[m[sa]]
            out[g][k] = km_ci_at(ta[s], ea[s])
        out["baseline"][k] = km_ci_at(tb[sb], eb[sb], wb[sb])
        for g, m in bl_masks.items():
            s = sb[m[sb]]
            out[g][k] = km_ci_at(tb[s], eb[s], wb[s])
    return out


def boot_p(diff: np.ndarray) -> float:
    """Two-sided bootstrap p of a difference: twice the smaller tail share (+1 correction)."""
    n = len(diff)
    return min(1.0, 2 * min((np.sum(diff <= 0) + 1) / (n + 1), (np.sum(diff >= 0) + 1) / (n + 1)))


def cox_hr(pdf, bl_long, mask_a=None, covariates=("is_alarm", "time_since_last_lab"), mask_b=None) -> dict[str, Any]:
    """Cox model of Fig. 2g on a subset of the alarm windows against all (or a subset of the) baseline windows.

    hazard(lab) ~ is_alarm + time_since_last_lab, baseline windows weighted 1/K, robust (sandwich)
    variance clustered on patient, zero-length windows dropped (as in analyze_alarm_km).
    """
    from lifelines import CoxPHFitter

    a = pdf[["fwd_time", "fwd_event", "time_since_last_lab", PATIENT]].copy()
    a["is_alarm"], a["w"] = 1, 1.0
    if mask_a is not None:
        a = a[np.asarray(mask_a, bool)]
    b = bl_long[["bl_fwd_time", "bl_fwd_event", "bl_bwd_time", PATIENT, "w"]].rename(
        columns={"bl_fwd_time": "fwd_time", "bl_fwd_event": "fwd_event", "bl_bwd_time": "time_since_last_lab"}
    )
    b["is_alarm"] = 0
    if mask_b is not None:
        b = b[np.asarray(mask_b, bool)]
    df = pd.concat([a, b], ignore_index=True)
    df = df[df["fwd_time"] > 0].dropna(subset=list(covariates))
    cph = CoxPHFitter().fit(
        df[["fwd_time", "fwd_event", *covariates, PATIENT, "w"]],
        duration_col="fwd_time",
        event_col="fwd_event",
        cluster_col=PATIENT,
        weights_col="w",
        robust=True,
    )
    s = cph.summary.loc["is_alarm"]
    return {
        "hr": s["exp(coef)"],
        "lo": s["exp(coef) lower 95%"],
        "hi": s["exp(coef) upper 95%"],
        "p": s["p"],
        "n_obs": len(df),
        "n_clusters": df[PATIENT].nunique(),
    }


def tests_within(v, w, rug=None, h: float = HORIZON_H) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The (finite) times in [0, h] with their weights: the test times under a curve of ``rate_density``.

    ``rug``: optional boolean mask of the rows drawn in the rug (default all); returned as the third array.
    """
    v, w = np.asarray(v, float), np.asarray(w, float)
    rug = np.ones(len(v), bool) if rug is None else np.asarray(rug, bool)
    fin = np.isfinite(v) & (v >= 0) & (v <= h)
    return v[fin], w[fin], rug[fin]


def rate_density(v, w, grid, bw: float = KDE_BW, h: float = HORIZON_H) -> tuple[np.ndarray, float]:
    """Weighted Gaussian KDE of the times in [0, h], multiplied by the weighted share of such times.

    The weights of a group sum to 1, so the factor (returned as ``area``) is the share of windows with a
    first test within h and equals the area under the curve (total KDE mass).
    """
    v, w, _ = tests_within(v, w, h=h)
    kde = gaussian_kde(v, bw_method=bw, weights=w)
    area = w.sum()
    return kde(grid) * area, area


def pct(x: np.ndarray) -> np.ndarray:
    """Percentile 95% interval."""
    return np.asarray(np.percentile(x, [2.5, 97.5]))


def _fp(p: float) -> str:
    return f"{p:.2f}" if p >= 0.01 else f"{p:.1e}"


def _f(c: dict[str, Any]) -> str:
    return f"HR {c['hr']:.2f} (95% CI {c['lo']:.2f}-{c['hi']:.2f}), p = {_fp(c['p'])}"


def _log_lines(text: str) -> None:
    for line in text.splitlines():
        logger.info("%s", line)


# ---------------------------------------------------------------------------
# Source data: BEACON records -> tables
# ---------------------------------------------------------------------------


def _run(data: pd.DataFrame, window_h: int) -> dict[str, Any]:
    """Run the analysis for one admission window, check its estimators and define the strata."""
    names = WINDOWS[window_h]
    res = run_analysis(data, window_h)
    pdf, bl_long = res["pdf"], res["bl_long"]
    K, n_onsets, n_pat = res["n_baseline_draws"], len(pdf), pdf[PATIENT].nunique()

    p4_alarm, p4_base = ci_at(res["km_fwd_alarm"], HORIZON_H), ci_at(res["km_fwd_base"], HORIZON_H)
    _check(
        abs(km_ci_at(pdf["fwd_time"], pdf["fwd_event"]) - p4_alarm) < 1e-12,
        f"{window_h} h: km_ci_at differs from kaplan_meier (alarm)",
    )
    _check(
        abs(km_ci_at(bl_long["bl_fwd_time"], bl_long["bl_fwd_event"], bl_long["w"]) - p4_base) < 1e-12,
        f"{window_h} h: km_ci_at differs from kaplan_meier (baseline)",
    )
    _check(
        np.isclose(bl_long["w"].sum(), n_onsets) and len(bl_long) == K * n_onsets,
        f"{window_h} h: baseline weights do not add up to the number of onsets",
    )
    cox_all = cox_hr(pdf, bl_long)
    _check(
        np.isclose(cox_all["hr"], res["cox"].summary.loc["is_alarm", "exp(coef)"]),
        f"{window_h} h: Cox refit differs from the model of Fig. 2g",
    )
    logger.info(
        "[%s, %d-h admission window] %d onsets in %d patients, P(test within %d h) alarm %.4f, "
        "baseline %.4f, Cox HR %.2f",
        names["title"],
        window_h,
        n_onsets,
        n_pat,
        HORIZON_H,
        p4_alarm,
        p4_base,
        cox_all["hr"],
    )

    # ── Strata by lactate recency at the alarm onset (raw backward time, NaN if none within 4 h) ──
    _raw_bwd = pdf["raw_bwd"].to_numpy(float)
    recent = np.isfinite(_raw_bwd) & (_raw_bwd <= RECENT_CUT_H)
    masks = {"alarm_no_recent_lactate": ~recent, "alarm_recent_lactate": recent}
    for g, m in masks.items():
        logger.info("  %s: %d onsets in %d patients", LABELS[g], int(m.sum()), pdf.loc[m, PATIENT].nunique())
    logger.info(
        "  Baseline (pooled): %s draws (%d per onset, weight 1/%d) = %.0f onset-equivalents, %d patients",
        f"{len(bl_long):,}",
        K,
        K,
        bl_long["w"].sum(),
        bl_long[PATIENT].nunique(),
    )
    return {
        "res": res,
        "pdf": pdf,
        "bl_long": bl_long,
        "K": K,
        "n_onsets": n_onsets,
        "n_patients": n_pat,
        "p4_alarm": p4_alarm,
        "p4_base": p4_base,
        "cox_all": cox_all,
        "recent": recent,
        "masks": masks,
    }


def _curves_and_statistics(r: dict[str, Any]) -> None:
    """Rate-scaled densities, probabilities, bootstrap and Cox per group, for one admission window."""
    pdf, bl_long, masks, n_onsets = r["pdf"], r["bl_long"], r["masks"], r["n_onsets"]
    _fwd = pdf["raw_fwd"].to_numpy(float)

    # ── Rate-scaled density and Kaplan-Meier probability per group ───────────────
    groups = {}
    for g, m in masks.items():
        n = int(m.sum())
        y, area = rate_density(_fwd[m], np.full(n, 1.0 / n), GRID_H)
        groups[g] = {
            "n_onsets": n,
            "n_patients": pdf.loc[m, PATIENT].nunique(),
            "n_draws": np.nan,
            "p4": km_ci_at(pdf.loc[m, "fwd_time"], pdf.loc[m, "fwd_event"]),
            "y": y,
            "area": area,
            "tests": tests_within(_fwd[m], np.full(n, 1.0 / n)),
        }
    y, area = rate_density(bl_long["raw_bl_fwd"], bl_long["w"] / n_onsets, GRID_H)
    groups["baseline"] = {
        "n_onsets": n_onsets,
        "n_patients": bl_long[PATIENT].nunique(),
        "n_draws": len(bl_long),
        "p4": r["p4_base"],
        "y": y,
        "area": area,
        # the rug shows one tick per onset: draw 0 of its baseline time points
        "tests": tests_within(bl_long["raw_bl_fwd"], bl_long["w"] / n_onsets, rug=bl_long["draw"] == 0),
    }
    _check(
        all(np.isclose(s["tests"][1].sum(), s["area"]) for s in groups.values()),
        "the weights of the test times do not add up to the curve areas",
    )

    # ── Patient-cluster bootstrap (strata, pooled alarm and pooled baseline share the resamples) ──
    boot = cluster_bootstrap(pdf, bl_long, {**masks, "alarm_pooled": np.ones(n_onsets, bool)})
    _check(all(np.isfinite(v).all() for v in boot.values()), "a resample without onsets of a stratum")
    for g, s in groups.items():
        s["p4_ci"] = pct(boot[g])
        if g != "baseline":
            d = boot[g] - boot["baseline"]
            s.update(
                diff=s["p4"] - r["p4_base"],
                diff_ci=pct(d),
                boot_p=boot_p(d),
                cox=cox_hr(pdf, bl_long, masks[g]),
                cox_unadj=cox_hr(pdf, bl_long, masks[g], covariates=("is_alarm",)),
            )
    r["groups"], r["boot"] = groups, boot


def _log_window(r: dict[str, Any], window_h: int) -> None:
    """Numbers quoted in the results and the captions, for one admission window."""
    groups, boot, masks = r["groups"], r["boot"], r["masks"]
    res, K, p4_alarm, p4_base, n_onsets = r["res"], r["K"], r["p4_alarm"], r["p4_base"], r["n_onsets"]
    _d_all = boot["alarm_pooled"] - boot["baseline"]
    lines = [
        "=" * 100,
        f"{WINDOWS[window_h]['title']} ({window_h}-h admission window): first arterial lactate test after circulatory "
        f"alarm onsets, by lactate recency (forward, {HORIZON_H} h)",
        "=" * 100,
        f"Alarm onsets: {n_onsets} in {r['n_patients']} patients",
    ]
    lines += [f"  {LABELS[g]}: {groups[g]['n_onsets']} onsets in {groups[g]['n_patients']} patients" for g in masks]
    lines += [
        f"Baseline (pooled, not split): {len(r['bl_long']):,} draws ({K} per onset, weight 1/{K}) = "
        f"{n_onsets} onset-equivalents in {groups['baseline']['n_patients']} patients",
        "",
        f"P(first lactate test within {HORIZON_H} h), Kaplan-Meier, 95% patient-cluster bootstrap CI "
        f"(B = {N_BOOT}, seed {SEED}):",
    ]
    lines += [f"  {LABELS[g]}: {s['p4']:.3f} ({s['p4_ci'][0]:.3f}-{s['p4_ci'][1]:.3f})" for g, s in groups.items()]
    _ci_all = pct(boot["alarm_pooled"])
    lines += [
        f"  Alarm, pooled (Fig. 2g): {p4_alarm:.3f} ({_ci_all[0]:.3f}-{_ci_all[1]:.3f})",
        "",
        f"Difference to the pooled baseline at {HORIZON_H} h (percentage points), bootstrap 95% CI and p:",
    ]
    lines += [
        f"  {LABELS[g]}: {100 * groups[g]['diff']:+.1f} pp ({100 * groups[g]['diff_ci'][0]:+.1f} to "
        f"{100 * groups[g]['diff_ci'][1]:+.1f}), p = {groups[g]['boot_p']:.4f}"
        for g in masks
    ]
    lines += [
        f"  Alarm, pooled (these resamples): {100 * (p4_alarm - p4_base):+.1f} pp "
        f"({100 * pct(_d_all)[0]:+.1f} to {100 * pct(_d_all)[1]:+.1f}), p = {boot_p(_d_all):.4f}; "
        f"Fig. 2g: {100 * res['ci_diff']['diff']:+.1f} pp ({100 * res['ci_diff']['lo']:+.1f} to "
        f"{100 * res['ci_diff']['hi']:+.1f}), p = {res['ci_diff']['p_boot']:.4f}",
        "",
        "Cox PH vs the pooled baseline, hazard(lab) ~ is_alarm + time_since_last_lab "
        "(weights 1/K, robust variance clustered on patient):",
    ]
    for g in masks:
        c, cu = groups[g]["cox"], groups[g]["cox_unadj"]
        lines.append(f"  {LABELS[g]}: {_f(c)} (obs {c['n_obs']}, clusters {c['n_clusters']}); unadjusted {_f(cu)}")
    lines += [
        f"  Alarm, pooled (Fig. 2g): {_f(r['cox_all'])}",
        "",
        f"Rate-scaled density (KDE bandwidth factor {KDE_BW}, {len(GRID_H)} points 0-{HORIZON_H} h):",
    ]
    lines += _density_lines(groups, LABELS)
    _log_lines("\n".join(lines))


def _density_lines(groups: dict[str, dict[str, Any]], labels: dict[str, str]) -> list[str]:
    from scipy.integrate import trapezoid

    lines = []
    for g, s in groups.items():
        i = int(np.argmax(s["y"]))
        lines.append(
            f"  {labels[g]}: area {s['area']:.3f} (drawn within 0-{HORIZON_H} h: {trapezoid(s['y'], GRID_H):.3f}), "
            f"peak {s['y'][i]:.3f} per hour at {GRID_H[i]:.2f} h"
        )
    return lines


def _density_table(groups: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """The plotted curves in long format (alarm, group, hours_after_onset, density_per_hour)."""
    return pd.DataFrame([
        {"alarm": "Circulatory", "group": g, "hours_after_onset": x, "density_per_hour": y}
        for g, s in groups.items()
        for x, y in zip(GRID_H, s["y"])
    ])


def _summary_table(
    groups: dict[str, dict[str, Any]], labels: dict[str, str], pairs: dict[str, str] | None = None
) -> pd.DataFrame:
    """One row per group: counts, probability of a test within 4 h, curve area and comparison with the baseline.

    Without ``pairs`` (Fig. 2h, Supplementary Fig. 3b) the alarm strata are compared with the pooled baseline;
    with ``pairs`` (Supplementary Fig. 4) with their baseline stratum, named in the column ``baseline_group``.
    Baseline rows leave the comparisons with themselves empty.
    """
    rows = []
    for g, s in groups.items():
        alarm_row = g in pairs if pairs is not None else g != "baseline"
        c = s.get("cox", {})
        row: dict[str, Any] = {"alarm": "Circulatory", "group": g, "label": labels[g]}
        if pairs is not None:
            row["baseline_group"] = pairs.get(g, "")
        row.update({
            "n_onsets": s["n_onsets"],
            "n_patients": s["n_patients"],
            "n_draws": s["n_draws"],
            "p_test_4h": s["p4"],
            "p_test_4h_ci_lo": s["p4_ci"][0],
            "p_test_4h_ci_hi": s["p4_ci"][1],
            "area_4h": s["area"],
            "diff_vs_baseline_pp": 100 * s["diff"] if alarm_row else np.nan,
            "diff_ci_lo": 100 * s["diff_ci"][0] if alarm_row else np.nan,
            "diff_ci_hi": 100 * s["diff_ci"][1] if alarm_row else np.nan,
            "boot_p": s["boot_p"] if alarm_row else np.nan,
            "cox_hr": c.get("hr", np.nan),
            "cox_hr_ci_lo": c.get("lo", np.nan),
            "cox_hr_ci_hi": c.get("hi", np.nan),
            "cox_p": c.get("p", np.nan),
            "n_bootstrap": N_BOOT,
        })
        rows.append(row)
    return pd.DataFrame(rows).astype({"n_draws": "Int64"})


def _tests_table(groups: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """The test times under the curves: every first lactate test within HORIZON_H after onset, per group.

    Columns alarm, group, hours_after_onset, weight, in_rug, sorted by group (in ``groups`` order) and time.
    The weights are those of ``rate_density`` (1/n per onset of an alarm stratum, the draw weight over the
    onsets for a baseline), so each curve can be recomputed from the table; the function checks that it is.
    ``in_rug`` marks the rows drawn in the rug: every alarm window and draw 0 of the baseline.
    """
    for g, s in groups.items():
        y, _ = rate_density(s["tests"][0], s["tests"][1], GRID_H)
        _check(np.allclose(y, s["y"], rtol=0, atol=1e-12), f"the test times of {g} do not give its curve")
    tests = pd.DataFrame([
        {"alarm": "Circulatory", "group": g, "hours_after_onset": x, "weight": w, "in_rug": b}
        for g, s in groups.items()
        for x, w, b in zip(*s["tests"])
    ])
    tests["group"] = pd.Categorical(tests["group"], list(groups))
    return tests.sort_values(["group", "hours_after_onset"], kind="stable")


def _stratified_baseline(r: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Supplementary Fig. 4: baseline draws split by lactate recency, each alarm stratum vs its baseline stratum."""
    pdf, bl_long, masks, n_onsets = r["pdf"], r["bl_long"], r["masks"], r["n_onsets"]
    _bl_raw_bwd = bl_long["raw_bl_bwd"].to_numpy(float)
    bl_recent = np.isfinite(_bl_raw_bwd) & (_bl_raw_bwd <= RECENT_CUT_H)
    bl_masks = {"baseline_no_recent_lactate": ~bl_recent, "baseline_recent_lactate": bl_recent}
    w = bl_long["w"].to_numpy(float)
    tb, eb = bl_long["bl_fwd_time"].to_numpy(float), bl_long["bl_fwd_event"].to_numpy(float)

    # ── Curves and Kaplan-Meier probabilities: alarm strata as in Fig. 2h, baseline per stratum ──
    groups_sb = {
        g: {k: r["groups"][g][k] for k in ("n_onsets", "n_patients", "n_draws", "p4", "p4_ci", "y", "area", "tests")}
        for g in masks
    }
    for g, m in bl_masks.items():
        y, area = rate_density(bl_long.loc[m, "raw_bl_fwd"], w[m] / w[m].sum(), GRID_H)
        groups_sb[g] = {
            "n_onsets": w[m].sum(),
            "n_patients": bl_long.loc[m, PATIENT].nunique(),
            "n_draws": int(m.sum()),
            "p4": km_ci_at(tb[m], eb[m], w[m]),
            "y": y,
            "area": area,
            "tests": tests_within(bl_long.loc[m, "raw_bl_fwd"], w[m] / w[m].sum(), rug=bl_long.loc[m, "draw"] == 0),
        }
        _check(
            bool(np.isclose(groups_sb[g]["tests"][1].sum(), area)),
            f"the weights of the test times of {g} do not add up to its curve area",
        )
    _pooled_area = sum(groups_sb[g]["n_onsets"] / n_onsets * groups_sb[g]["area"] for g in bl_masks)
    _check(
        np.isclose(_pooled_area, r["groups"]["baseline"]["area"]),
        "baseline strata do not add up to the pooled baseline",
    )

    # ── Bootstrap and Cox against the baseline stratum of the same recency ───────────
    boot_sb = cluster_bootstrap(pdf, bl_long, masks, bl_masks=bl_masks)
    _check(all(np.isfinite(v).all() for v in boot_sb.values()), "a resample without draws of a baseline stratum")
    for g in bl_masks:
        groups_sb[g]["p4_ci"] = pct(boot_sb[g])
    for ga, gb in PAIRS_SB.items():
        s, d = groups_sb[ga], boot_sb[ga] - boot_sb[gb]
        _check(np.allclose(boot_sb[ga], r["boot"][ga]), "alarm stratum resamples differ from those of Fig. 2h")
        s.update(
            diff=s["p4"] - groups_sb[gb]["p4"],
            diff_ci=pct(d),
            boot_p=boot_p(d),
            cox=cox_hr(pdf, bl_long, masks[ga], mask_b=bl_masks[gb]),
            cox_unadj=cox_hr(pdf, bl_long, masks[ga], covariates=("is_alarm",), mask_b=bl_masks[gb]),
        )

    # ── Numbers for the caption ──────────────────────────────────────────────────────
    lines = [
        "=" * 100,
        "Supplementary Fig. 4 (1-h admission window): Fig. 2h with the baseline split by lactate recency",
        "=" * 100,
    ]
    for g in bl_masks:
        s = groups_sb[g]
        lines.append(
            f"{LABELS_SB[g]}: {s['n_draws']:,} draws = {s['n_onsets']:.1f} onset-equivalents "
            f"({100 * s['n_onsets'] / n_onsets:.0f}% of the baseline weight), {s['n_patients']} patients"
        )
    lines += ["", f"P(first lactate test within {HORIZON_H} h), Kaplan-Meier, 95% patient-cluster bootstrap CI:"]
    lines += [
        f"  {LABELS_SB[g]}: {s['p4']:.3f} ({s['p4_ci'][0]:.3f}-{s['p4_ci'][1]:.3f})" for g, s in groups_sb.items()
    ]
    lines += [
        f"  Baseline, pooled (Fig. 2h): {r['p4_base']:.3f}",
        "",
        f"Alarm stratum vs the baseline stratum of the same recency at {HORIZON_H} h:",
    ]
    for ga, gb in PAIRS_SB.items():
        s = groups_sb[ga]
        lines += [
            f"  {LABELS_SB[ga]} vs {LABELS_SB[gb]}: {100 * s['diff']:+.1f} pp ({100 * s['diff_ci'][0]:+.1f} to "
            f"{100 * s['diff_ci'][1]:+.1f}), bootstrap p = {s['boot_p']:.4f}; Cox {_f(s['cox'])} "
            f"(obs {s['cox']['n_obs']}, clusters {s['cox']['n_clusters']}); unadjusted {_f(s['cox_unadj'])}",
            f"    vs the pooled baseline (Fig. 2h): {100 * r['groups'][ga]['diff']:+.1f} pp, {_f(r['groups'][ga]['cox'])}",
        ]
    lines += ["", f"Rate-scaled density (KDE bandwidth factor {KDE_BW}, {len(GRID_H)} points 0-{HORIZON_H} h):"]
    lines += _density_lines(groups_sb, LABELS_SB)
    _log_lines("\n".join(lines))

    names = _table_names(STRATIFIED_BASELINE_STEM)
    return {
        names["density"]: _density_table(groups_sb),
        names["tests"]: _tests_table(groups_sb),
        names["summary"]: _summary_table(groups_sb, LABELS_SB, pairs=PAIRS_SB),
    }


def _cut_sensitivity(r: dict[str, Any]) -> pd.DataFrame:
    """Supplementary Table 3: the split of Fig. 2h with recency thresholds of 0.5 to 2 h, vs the pooled baseline."""
    pdf, bl_long, n_onsets = r["pdf"], r["bl_long"], r["n_onsets"]
    _raw_bwd, _fwd = pdf["raw_bwd"].to_numpy(float), pdf["raw_fwd"].to_numpy(float)
    _key = lambda c, g: f"{g}@{c:g}h"
    masks_cs = {}
    for c in RECENT_CUTS_H:
        rec = np.isfinite(_raw_bwd) & (_raw_bwd <= c)
        masks_cs[_key(c, "alarm_no_recent_lactate")], masks_cs[_key(c, "alarm_recent_lactate")] = ~rec, rec
    boot_cs = cluster_bootstrap(pdf, bl_long, masks_cs)  # same resamples as for Fig. 2h
    _check(np.allclose(boot_cs["baseline"], r["boot"]["baseline"]), "baseline resamples differ from those of Fig. 2h")
    _check(all(np.isfinite(v).all() for v in boot_cs.values()), "a resample without onsets of a stratum")

    rows = []
    for c in RECENT_CUTS_H:
        for g in ("alarm_no_recent_lactate", "alarm_recent_lactate"):
            m, k = masks_cs[_key(c, g)], _key(c, g)
            n = int(m.sum())
            p4 = km_ci_at(pdf.loc[m, "fwd_time"], pdf.loc[m, "fwd_event"])
            d = boot_cs[k] - boot_cs["baseline"]
            cox = cox_hr(pdf, bl_long, m)
            _, area = rate_density(_fwd[m], np.full(n, 1.0 / n), GRID_H)
            if c == RECENT_CUT_H:  # reproduces Fig. 2h
                s3 = r["groups"][g]
                _check(
                    n == s3["n_onsets"]
                    and np.isclose(p4, s3["p4"])
                    and np.allclose(boot_cs[k], r["boot"][g])
                    and np.isclose(cox["hr"], s3["cox"]["hr"])
                    and np.isclose(area, s3["area"]),
                    f"recency threshold {RECENT_CUT_H} h does not reproduce Fig. 2h ({g})",
                )
            rows.append({
                "alarm": "Circulatory",
                "recent_cut_h": c,
                "group": g,
                "label": LABELS[g].replace("preceding hour", f"preceding {c:g} h"),
                "n_onsets": n,
                "n_patients": pdf.loc[m, PATIENT].nunique(),
                "p_test_4h": p4,
                "p_test_4h_ci_lo": pct(boot_cs[k])[0],
                "p_test_4h_ci_hi": pct(boot_cs[k])[1],
                "area_4h": area,
                "p_test_4h_baseline": r["p4_base"],
                "diff_vs_baseline_pp": 100 * (p4 - r["p4_base"]),
                "diff_ci_lo": 100 * pct(d)[0],
                "diff_ci_hi": 100 * pct(d)[1],
                "boot_p": boot_p(d),
                "cox_hr": cox["hr"],
                "cox_hr_ci_lo": cox["lo"],
                "cox_hr_ci_hi": cox["hi"],
                "cox_p": cox["p"],
                "n_bootstrap": N_BOOT,
            })
    cutsens = pd.DataFrame(rows)
    _check(cutsens.groupby("recent_cut_h")["n_onsets"].sum().eq(n_onsets).all(), "strata do not add up to the onsets")

    shown = cutsens.assign(
        stratum=cutsens["group"].str.replace("alarm_", "", regex=False),
        p_test_4h=[
            f"{a:.2f} ({b:.2f}-{c:.2f})"
            for a, b, c in zip(cutsens["p_test_4h"], cutsens["p_test_4h_ci_lo"], cutsens["p_test_4h_ci_hi"])
        ],
        diff_pp=[
            f"{a:+.1f} ({b:+.1f} to {c:+.1f}), p = {p:.3f}"
            for a, b, c, p in zip(
                cutsens["diff_vs_baseline_pp"], cutsens["diff_ci_lo"], cutsens["diff_ci_hi"], cutsens["boot_p"]
            )
        ],
        cox=[
            f"{a:.2f} ({b:.2f}-{c:.2f}), p = {_fp(p)}"
            for a, b, c, p in zip(cutsens["cox_hr"], cutsens["cox_hr_ci_lo"], cutsens["cox_hr_ci_hi"], cutsens["cox_p"])
        ],
    )[["recent_cut_h", "stratum", "n_onsets", "n_patients", "p_test_4h", "area_4h", "diff_pp", "cox"]]
    logger.info(
        "Sensitivity to the recency threshold (1-h admission window, vs the pooled baseline, "
        "baseline P(test within %d h) = %.3f):",
        HORIZON_H,
        r["p4_base"],
    )
    _log_lines(shown.round({"area_4h": 3}).to_string(index=False))
    return cutsens


def compute_source_data() -> dict[str, pd.DataFrame]:
    """Run the analysis for both admission windows and return the tables of Fig. 2h, Supplementary Figs. 3b
    and 4 and Supplementary Table 3.
    """
    data = load_records()
    logger.info("cohort: %s records, %d patients", f"{len(data):,}", data[PATIENT].nunique())
    runs = {window_h: _run(data, window_h) for window_h in WINDOWS}
    del data

    tables: dict[str, pd.DataFrame] = {}
    for window_h, r in runs.items():
        _curves_and_statistics(r)
        _log_window(r, window_h)
        names = _table_names(WINDOWS[window_h]["stem"])
        tables[names["density"]] = _density_table(r["groups"])
        tables[names["tests"]] = _tests_table(r["groups"])
        tables[names["summary"]] = _summary_table(r["groups"], LABELS)

    tables.update(_stratified_baseline(runs[1]))
    tables[THRESHOLD_TABLE] = _cut_sensitivity(runs[1])
    return tables


# ---------------------------------------------------------------------------
# Plots: source-data tables -> panels
# ---------------------------------------------------------------------------


def _draw_rug(ax, tests: pd.DataFrame, order, colors, y_max: float) -> float:
    """One row of ticks per group under y = 0, in drawing order, from the rows flagged ``in_rug``.

    Those are every alarm window and draw 0 of the baseline, so each tick is one onset's first test.
    Returns the lower y limit.
    """
    row_h = RUG_ROW * y_max
    for i, g in enumerate(order):
        t = tests[(tests["group"] == g) & tests["in_rug"]]
        ax.plot(
            t["hours_after_onset"],
            np.full(len(t), -(1 + i) * row_h),
            "|",
            color=colors[g],
            ms=RUG_MS,
            mew=RUG_MEW,
            alpha=RUG_ALPHA,
            clip_on=False,
        )
    return -(len(order) + 0.5) * row_h


def _plot_recency(
    dens, summ, stem: Path, order=GROUP_ORDER, colors=COLORS, figsize=(4, 3), tests=None, legend_offset_in=None
) -> list[str]:
    """Rate-scaled density of the first lactate test per group, saved as ``stem``.{svg,png,pdf}; returns the legend.

    With ``tests`` a rug of the first tests is drawn under the curves. ``legend_offset_in`` places the legend
    that far (in inches) below the axes instead of 0.2 axes heights, so that it keeps its place when the
    panel is drawn taller.
    """
    fig, ax = plt.subplots(figsize=figsize)
    handles, labels, y_max = [], [], 0.0
    for g in order:
        c = dens[dens["group"] == g].sort_values("hours_after_onset")
        x, y = c["hours_after_onset"].to_numpy(), c["density_per_hour"].to_numpy()
        ax.fill_between(x, 0, y, color=colors[g], alpha=0.15, lw=0)
        ax.plot(x, y, color=colors[g], lw=2, zorder=3)
        y_max = max(y_max, y.max())
        s = summ.loc[g]
        if g.startswith("baseline_"):  # baseline stratum: its baseline weight in onset units (rounded)
            label = f"{s['label']} (n = {s['n_onsets']:.0f})"
        else:
            label = f"{s['label']} (n = {int(s['n_onsets'])})"
        handles.append(Line2D([0], [0], color=colors[g], lw=2))
        labels.append(label)

    ax.set_xlim(0, 4)
    ax.set_xticks([0, 1, 2, 3, 4])
    top = 1.15 * y_max
    ax.set_ylim(0, top)
    if tests is not None:
        ax.set_ylim(_draw_rug(ax, tests, order, colors, y_max), top)
        ax.set_yticks([v for v in ax.get_yticks() if 0 <= v <= top])  # the y axis measures the curves only
        ax.spines["left"].set_bounds(0, top)
    ax.set_xlabel("Hours after alarm onset")
    ax.set_ylabel(YLABEL)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if legend_offset_in is None:
        anchor: dict[str, Any] = {"bbox_to_anchor": (0.5, -0.2)}
    else:
        shift = ScaledTranslation(0, -legend_offset_in, fig.dpi_scale_trans)
        anchor = {"bbox_to_anchor": (0.5, 0), "bbox_transform": ax.transAxes + shift}
    ax.legend(handles, labels, loc="upper center", ncol=1, frameon=False, fontsize=9, **anchor)
    fig.tight_layout()
    save_all(fig, stem)
    plt.close(fig)
    return labels


def _plot_from_tables(
    dens: pd.DataFrame,
    summ: pd.DataFrame,
    stem: Path,
    title: str,
    order=GROUP_ORDER,
    colors=COLORS,
    figsize=(4, 3),
    tests: pd.DataFrame | None = None,
    legend_offset_in: float | None = None,
) -> None:
    """Plot one panel from its density and summary tables (and rug table) and log its legend and the numbers behind it."""
    use_font(sans_math=False)
    dens = dens[dens["alarm"] == "Circulatory"]
    summ = summ[summ["alarm"] == "Circulatory"].set_index("group")
    rug_lines = []
    if tests is not None:
        tests = tests[tests["alarm"] == "Circulatory"]
        for g in order:  # the rug must come from the same run as the curves: its weights add up to each curve's area
            t = tests[tests["group"] == g]
            _check(
                bool(np.isclose(t["weight"].sum(), summ.loc[g, "area_4h"])),
                f"{title}: the rug of {g} does not match the summary table (area {summ.loc[g, 'area_4h']:.4f})",
            )
            rug_lines.append(
                f"  rug, {summ.loc[g, 'label']}: {int(t['in_rug'].sum())} ticks ({len(t)} test times under the curve)"
            )
    labels = _plot_recency(
        dens, summ, stem, order=order, colors=colors, figsize=figsize, tests=tests, legend_offset_in=legend_offset_in
    )
    stratified = any(g.startswith("baseline_") for g in order)
    lines = [f"{title}: legend"] + [f"  {label}" for label in labels] + ["Numbers behind the legend (summary table):"]
    for g in order:
        s = summ.loc[g]
        extra = f", {int(s['n_draws'])} draws" if pd.notna(s["n_draws"]) else ""
        n = f"{s['n_onsets']:.1f}" if stratified else f"{int(s['n_onsets'])}"
        lines.append(
            f"  {s['label']}: n = {n} ({int(s['n_patients'])} patients{extra}), P(test within 4 h) "
            f"{100 * s['p_test_4h']:.0f}% ({s['p_test_4h']:.3f}), curve area {s['area_4h']:.3f}"
        )
    _log_lines("\n".join(lines + rug_lines))


def _plot_panel(tables: dict[str, pd.DataFrame], out_dir: Path, stem: str, title: str, **layout: Any) -> None:
    names = _table_names(stem)
    _plot_from_tables(
        tables[names["density"]],
        tables[names["summary"]],
        Path(out_dir) / f"{stem}_test_density",
        title,
        tests=tables[names["tests"]],
        **layout,
    )


def plot_recency_density(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Fig. 2h: first lactate test after circulatory alarm onsets, by lactate recency, vs the pooled baseline."""
    _plot_panel(
        tables,
        out_dir,
        WINDOWS[1]["stem"],
        "Fig. 2h (1-h window)",
        figsize=FIG2H_FIGSIZE,
        legend_offset_in=FIG2H_LEGEND_OFFSET_IN,
    )


def plot_recency_density_2h(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Supplementary Fig. 3b: Fig. 2h with the first 2 h after admission excluded."""
    _plot_panel(
        tables,
        out_dir,
        WINDOWS[2]["stem"],
        "Supplementary Fig. 3b (2-h window)",
        figsize=FIG2H_FIGSIZE,
        legend_offset_in=FIG2H_LEGEND_OFFSET_IN,
    )


def plot_recency_density_stratified_baseline(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    """Supplementary Fig. 4: Fig. 2h with the baseline split by lactate recency."""
    _plot_panel(
        tables,
        out_dir,
        STRATIFIED_BASELINE_STEM,
        "Supplementary Fig. 4 (1-h window, stratified baseline)",
        order=ORDER_SB,
        colors=COLORS_SB,
        figsize=SFIG4_FIGSIZE,
        legend_offset_in=SFIG4_LEGEND_OFFSET_IN,
    )
