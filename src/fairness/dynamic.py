"""Fairness over time: per-subgroup metrics in rolling windows, their disparity, and its CUSUM."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from typing import Dict, List, Optional

from sklearn.metrics import roc_auc_score

from .utils import (
    _build_patient_index,
    find_threshold_for_fpr,
    _bin_continuous, _cluster_bootstrap_stat, _auc_fn, _rate_fn,
    _compute_subgroup_metric,
)


def _infer_window(datetime_series: pd.Series, n_windows: int = 6, min_days: int = 3) -> str:
    """Infer a non-overlapping rolling window string from data span."""
    n_windows = max(1, n_windows)
    span_days = (datetime_series.max() - datetime_series.min()).total_seconds() / 86400
    days = max(min_days, int(span_days / n_windows))
    return f"{days}D"


def _estimate_cusum_params(values):
    """Estimate CUSUM baseline, allowance *k*, and baseline std from first ⌊N/3⌋ steps.

    Returns ``(baseline, k, bl_std)``.  Falls back to ``(0.0, 1e-4, 1e-4)``
    if the baseline block has <2 valid observations (avoids future-data leakage).
    Uses ``ddof=1`` (Bessel-corrected) sample standard deviation.
    """
    values = np.asarray(values, dtype=float)
    valid = ~np.isnan(values)
    n_total = len(values)
    bl_end = max(3, n_total // 3)
    bl_idx = np.where(valid[:bl_end])[0]
    if len(bl_idx) >= 2:
        bl_vals = values[bl_idx]
        baseline = float(np.mean(bl_vals))
        bl_std = float(np.std(bl_vals, ddof=1))
        k = max(1e-4, bl_std * 0.5)
    else:
        baseline = 0.0
        bl_std = 1e-4
        k = 1e-4
        warnings.warn(
            f"compute_cusum: first {bl_end} time steps have <2 valid values; "
            f"using baseline=0.0 (no future data used)",
            stacklevel=2,
        )
    return baseline, k, bl_std


def compute_cusum(values, baseline=None, k=None, max_nan_gap=2):
    """One-sided upper CUSUM (Page's) for detecting increases in a disparity metric.

    Parameters
    ----------
    values : array-like
        Time series of disparity values (chronologically ordered).
    baseline : float, optional
        In-control mean (μ₀). If None, estimated from the first ⌊N_total/3⌋
        time steps (temporal block), filtering NaN within that block.
        Falls back to 0.0 if the block has <2 valid observations
        (no future-data leakage).
    k : float, optional
        Allowance (slack) parameter. If None, set to 0.5 × σ(baseline period)
        using Bessel-corrected (ddof=1) sample std, targeting detection of a
        1-σ shift. Floored at 1e-4.
    max_nan_gap : int
        Number of consecutive NaN values to carry forward (hold-last). After
        more than `max_nan_gap` consecutive NaN, CUSUM resets to 0 to avoid
        stale alarms across substantial data gaps. Default 2.

    Returns
    -------
    cusum : ndarray
        Accumulated CUSUM values.

    Notes
    -----
    Recurrence: S₀ = max(0, x₀ − μ₀ − k),  Sₙ = max(0, Sₙ₋₁ + xₙ − μ₀ − k).
    """
    values = np.asarray(values, dtype=float)
    valid = ~np.isnan(values)
    if valid.sum() < 3:
        return np.full_like(values, np.nan)

    n_total = len(values)

    # Auto-estimate baseline and allowance only when not supplied by caller.
    if baseline is None or k is None:
        est_baseline, est_k, _ = _estimate_cusum_params(values)
        if baseline is None:
            baseline = est_baseline
        if k is None:
            k = est_k

    cusum = np.zeros(n_total)
    if not np.isnan(values[0]):
        cusum[0] = max(0, values[0] - baseline - k)

    # Track consecutive NaN run; reset after max_nan_gap consecutive NaN.
    nan_run = 1 if np.isnan(values[0]) else 0
    for i in range(1, n_total):
        if np.isnan(values[i]):
            nan_run += 1
            if nan_run > max_nan_gap:
                cusum[i] = 0.0   # reset: stale alarm after sustained gap
            else:
                cusum[i] = cusum[i - 1]   # carry-forward for short gaps
        else:
            nan_run = 0
            cusum[i] = max(0, cusum[i - 1] + (values[i] - baseline - k))
    return cusum


# Reference: "Auditing Fairness by Betting", NeurIPS 2023 (Spotlight)
# arXiv:2305.17570 | https://github.com/bchugg/auditing-fairness


# ── Rolling fairness computations ────────────────────────────────────────────

def compute_fairness_over_time(
    scores_df: pd.DataFrame,
    general_df: pd.DataFrame,
    subgroup_configs: list,
    auc_pairs: Optional[list] = None,
    alarm_columns: Optional[list] = None,
    time_col: str = "datetime",
    patient_col: str = "patient_id",
    general_join_key: str = "patient_id",
    window: Optional[str] = "30D",
    min_events: int = 5,
    min_total: int = 20,
    bootstrap_ci: bool = True,
    n_bootstrap: int = 500,
    ci_alpha: float = 0.05,
    seed: int = 42,
    out_path: Optional[str] = None,
    force: bool = False,
) -> pd.DataFrame:
    """
    Compute per-subgroup AUROC and/or alarm rate over rolling time windows.

    A single RNG (seeded once) is shared across all windows and subgroups for
    bootstrap CIs.

    Returns a tidy DataFrame with columns:
      window_center, metric_type, metric_name, subgroup_config, subgroup,
      value, value_lo, value_hi, n_pos, n_total, n_patients
    """
    if not force and out_path is not None and Path(out_path).exists():
        return pd.read_parquet(out_path)

    if auc_pairs is None and alarm_columns is None:
        raise ValueError("Provide at least one of auc_pairs or alarm_columns.")
    auc_pairs     = auc_pairs or []
    alarm_columns = alarm_columns or []

    if window is None:
        window = _infer_window(scores_df[time_col])

    # 1. Merge demographics onto scores
    demo_cols = list({cfg["col"] for cfg in subgroup_configs})
    demo = general_df[[general_join_key] + demo_cols].drop_duplicates(subset=[general_join_key])
    df   = scores_df.merge(demo, left_on=patient_col, right_on=general_join_key,
                           how="left", suffixes=("", "_demo"))
    df[time_col] = pd.to_datetime(df[time_col])

    # 2. Build subgroup columns
    sg_cols = {}
    for cfg in subgroup_configs:
        col = cfg["col"]
        src = col + "_demo" if col + "_demo" in df.columns else col
        sg_col = f"_sg_{cfg['label']}"
        if cfg.get("bins") is not None:
            df[sg_col] = _bin_continuous(df[src], bins=cfg["bins"], labels=cfg.get("bin_labels"))
        elif cfg.get("map") is not None:
            df[sg_col] = df[src].map(cfg["map"])
        else:
            df[sg_col] = df[src].astype(str)
        sg_cols[cfg["label"]] = sg_col

    # 3. Non-overlapping time windows (stride = window, no autocorrelation in CUSUM)
    t_min, t_max = df[time_col].min(), df[time_col].max()
    win_td   = pd.Timedelta(window)
    half_win = win_td / 2
    centers  = pd.date_range(t_min + half_win, t_max - half_win, freq=win_td)
    rng      = np.random.default_rng(seed)

    # 4. Metric definitions
    metrics = []
    for ap in auc_pairs:
        metrics.append(("auc",        ap["score"], ap["label"], f"AUROC \u2013 {ap['name']}"))
    for ac in alarm_columns:
        metrics.append(("alarm_rate", ac,          None,        f"Alarm rate \u2013 {ac}"))

    # 5. Compute
    rows = []
    for center in centers:
        lo_t, hi_t = center - half_win, center + half_win
        w = df[(df[time_col] >= lo_t) & (df[time_col] < hi_t)]
        if w.empty:
            continue

        for mtype, col_a, col_b, mname in metrics:
            for cfg in subgroup_configs:
                sg_col = sg_cols[cfg["label"]]
                for grp_name, grp in w.groupby(sg_col, observed=True):
                    pids = grp[patient_col].values

                    if mtype == "auc":
                        y    = grp[col_b].values
                        s    = grp[col_a].values
                        mask = np.isfinite(y) & np.isfinite(s)
                        y, s, pids_m = y[mask].astype(int), s[mask], pids[mask]
                        n_pos, n_total = int(y.sum()), len(y)
                        if n_pos < min_events or (n_total - n_pos) < min_events or n_total < min_total:
                            rows.append({
                                "window_center": center, "metric_type": mtype,
                                "metric_name": mname, "subgroup_config": cfg["label"],
                                "subgroup": str(grp_name), "value": np.nan,
                                "value_lo": np.nan, "value_hi": np.nan,
                                "n_pos": n_pos, "n_total": n_total,
                                "n_patients": len(np.unique(pids)),
                            })
                            continue
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            val = roc_auc_score(y, s)
                        val_lo = val_hi = np.nan
                        if bootstrap_ci:
                            val_lo, val_hi = _cluster_bootstrap_stat(
                                s, y, pids_m, _auc_fn, n_bootstrap, ci_alpha, rng)

                    elif mtype == "alarm_rate":
                        a    = grp[col_a].values.astype(float)
                        mask = np.isfinite(a)
                        a, pids_m = a[mask], pids[mask]
                        n_total = len(a)
                        n_pos   = int(a.sum())
                        if n_total < min_total:
                            rows.append({
                                "window_center": center, "metric_type": mtype,
                                "metric_name": mname, "subgroup_config": cfg["label"],
                                "subgroup": str(grp_name), "value": np.nan,
                                "value_lo": np.nan, "value_hi": np.nan,
                                "n_pos": 0, "n_total": n_total,
                                "n_patients": len(np.unique(pids)),
                            })
                            continue
                        val = a.mean()
                        val_lo = val_hi = np.nan
                        if bootstrap_ci:
                            val_lo, val_hi = _cluster_bootstrap_stat(
                                a, None, pids_m, _rate_fn, n_bootstrap, ci_alpha, rng)

                    else:
                        continue

                    rows.append({
                        "window_center":  center,
                        "metric_type":    mtype,
                        "metric_name":    mname,
                        "subgroup_config": cfg["label"],
                        "subgroup":       str(grp_name),
                        "value":          val,
                        "value_lo":       val_lo,
                        "value_hi":       val_hi,
                        "n_pos":          n_pos,
                        "n_total":        n_total,
                        "n_patients":     len(np.unique(pids_m)),
                    })

    # Emit NaN rows for subgroups entirely absent from a window
    all_sg = {}
    for cfg in subgroup_configs:
        sg_col = sg_cols[cfg["label"]]
        all_sg[cfg["label"]] = sorted(df[sg_col].dropna().unique().astype(str))

    existing_keys = {
        (r["window_center"], r["metric_name"], r["subgroup_config"], str(r["subgroup"]))
        for r in rows
    }
    for center in centers:
        for mtype_i, col_a, col_b, mname_i in metrics:
            for cfg in subgroup_configs:
                for sg_name in all_sg[cfg["label"]]:
                    if (center, mname_i, cfg["label"], sg_name) not in existing_keys:
                        rows.append({
                            "window_center": center, "metric_type": mtype_i,
                            "metric_name": mname_i, "subgroup_config": cfg["label"],
                            "subgroup": sg_name, "value": np.nan,
                            "value_lo": np.nan, "value_hi": np.nan,
                            "n_pos": 0, "n_total": 0, "n_patients": 0,
                        })

    results_df = pd.DataFrame(rows)
    if results_df.empty:
        print("No subgroup\u2013window combinations met the minimum sample requirements.")
    if out_path is not None:
        results_df.to_parquet(out_path, index=False)
    return results_df


def compute_disparity_over_time(
    results_df: pd.DataFrame,
    raw_df: Optional[pd.DataFrame] = None,
    group_col: Optional[str] = None,
    score_label_pairs: Optional[List[Dict]] = None,
    target_fpr: float = 0.01,
    time_col: str = "datetime",
    patient_col: str = "patient_id",
    window: Optional[str] = "30D",
    bootstrap_ci: bool = False,
    n_bootstrap: int = 200,
    ci_alpha: float = 0.05,
    seed: int = 42,
    out_path: Optional[str] = None,
    force: bool = False,
) -> pd.DataFrame:
    """Compute max-min disparity per window. Optionally with paired bootstrap CIs.

    Disparity is defined as ``max(metric) - min(metric)`` across subgroups
    (range-based).  This choice is scale-preserving (units of the underlying
    metric), avoids undefined ratios when the denominator is zero, and maps
    directly to the CUSUM input for surveillance.
    """
    if not force and out_path is not None and Path(out_path).exists():
        return pd.read_parquet(out_path)

    if window is None:
        centers = sorted(results_df["window_center"].dropna().unique())
        if len(centers) >= 2:
            window = centers[1] - centers[0]
        else:
            window = "30D"

    pair_by_name = {}
    if score_label_pairs:
        pair_by_name = {p["name"]: p for p in score_label_pairs}

    # Compute global thresholds once from raw_df (consistent with point estimates)
    global_thresholds = {}
    if raw_df is not None and score_label_pairs:
        for pair in score_label_pairs:
            sc_g, lc_g, nm_g = pair["score"], pair["label"], pair["name"]
            y_all = raw_df[lc_g].astype(float).values
            s_all = raw_df[sc_g].astype(float).values
            va = np.isfinite(y_all) & np.isfinite(s_all)
            y_all, s_all = y_all[va].astype(int), s_all[va]
            if y_all.sum() >= 5 and (len(y_all) - y_all.sum()) >= 5:
                global_thresholds[nm_g] = find_threshold_for_fpr(y_all, s_all, target_fpr)

    rng = np.random.default_rng(seed)

    rows = []
    for (wc, mtype, mname, cfg_label), grp in results_df.groupby(
            ["window_center", "metric_type", "metric_name", "subgroup_config"]):
        vals = grp["value"].dropna()

        if len(vals) < 2:
            rows.append({
                "window_center": wc, "metric_type": mtype + "_disparity",
                "metric_name": mname.replace("TPR at ", "EOD at ").replace("ECE", "ECE disparity"),
                "subgroup_config": cfg_label, "subgroup": "disparity",
                "value": np.nan, "value_lo": np.nan, "value_hi": np.nan,
                "n_pos": 0, "n_total": 0, "n_patients": 0,
            })
            continue

        point_disp = vals.max() - vals.min()
        val_lo = val_hi = np.nan

        # Paired bootstrap CI
        if bootstrap_ci and raw_df is not None and group_col is not None:
            # Parse task name from metric_name (after last en-dash)
            task_name = mname.split(" \u2013 ")[-1] if " \u2013 " in mname else mname.split(" -- ")[-1]
            pair = pair_by_name.get(task_name)

            if pair is not None:
                sc, lc = pair["score"], pair["label"]
                win_td = pd.Timedelta(window)
                half_win = win_td / 2
                w = raw_df[
                    (raw_df[time_col] >= wc - half_win) & (raw_df[time_col] < wc + half_win)
                ]

                if len(w) > 0:
                    unique_pats, pat_to_idx = _build_patient_index(
                        w[patient_col].values)

                    boot_disparities = []

                    # Use global threshold for consistency with point estimates
                    g_thr = global_thresholds.get(task_name, np.nan)

                    for _ in range(n_bootstrap):
                        boot_pats = rng.choice(unique_pats, size=len(unique_pats), replace=True)
                        boot_idx = np.concatenate([pat_to_idx[p] for p in boot_pats])
                        w_boot = w.iloc[boot_idx]

                        if mtype == "tpr_at_fpr":
                            boot_thr = g_thr
                            if np.isnan(boot_thr):
                                continue
                        else:
                            boot_thr = np.nan

                        subgroup_vals = []
                        for _, sg in w_boot.groupby(group_col, observed=True):
                            yg = sg[lc].astype(float).values
                            sg_scores = sg[sc].astype(float).values
                            mask = np.isfinite(yg) & np.isfinite(sg_scores)
                            yg, sg_scores = yg[mask].astype(int), sg_scores[mask]
                            v = _compute_subgroup_metric(yg, sg_scores, mtype, boot_thr)
                            if not np.isnan(v):
                                subgroup_vals.append(v)

                        if len(subgroup_vals) >= 2:
                            boot_disparities.append(max(subgroup_vals) - min(subgroup_vals))

                    if len(boot_disparities) > 10:
                        val_lo = np.percentile(boot_disparities, 100 * ci_alpha / 2)
                        val_hi = np.percentile(boot_disparities, 100 * (1 - ci_alpha / 2))

        rows.append({
            "window_center": wc, "metric_type": mtype + "_disparity",
            "metric_name": mname.replace("TPR at ", "EOD at ").replace("ECE", "ECE disparity"),
            "subgroup_config": cfg_label, "subgroup": "disparity",
            "value": point_disp, "value_lo": val_lo, "value_hi": val_hi,
            "n_pos": 0, "n_total": 0, "n_patients": 0,
        })

    result = pd.DataFrame(rows)
    if out_path is not None:
        result.to_parquet(out_path, index=False)
    return result
