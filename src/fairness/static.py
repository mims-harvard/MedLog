"""Static fairness analysis: AUROC per subgroup over the whole evaluation period."""

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import (
    cluster_bootstrap_auc, _extract_ys_pids,
)


def compute_static_auroc(assembled, score_label_pairs, group_var,
                         n_bootstrap=1000, ci_alpha=0.05, seed=42,
                         min_events=5, verbose=False, return_samples=False):
    """Compute AUROC per subgroup for a single stratification variable.

    Returns a DataFrame with columns:
      task, subgroup, n_patients, n_pos, prevalence, auroc, auroc_lo, auroc_hi
      (+ boot_samples: list of bootstrap AUROCs when return_samples=True)
    """
    rows = []
    for pair in score_label_pairs:
        score_col, label_col, name = pair["score"], pair["label"], pair["name"]
        for grp_name, grp in assembled.groupby(group_var, observed=True):
            y, s, pids = _extract_ys_pids(grp, score_col, label_col)
            n_pos, n_patients = int(y.sum()), len(np.unique(pids))

            base = {"task": name, "subgroup": str(grp_name),
                    "n_patients": n_patients, "n_pos": n_pos,
                    "prevalence": n_pos / len(y) if len(y) > 0 else np.nan}

            if n_pos < min_events or (len(y) - n_pos) < min_events:
                rows.append({**base,
                             "auroc": np.nan, "auroc_lo": np.nan, "auroc_hi": np.nan,
                             **({"boot_samples": []} if return_samples else {})})
                if verbose:
                    print(f"  [{name} / {grp_name}] too few events ({n_pos}) \u2014 AUROC=N/A")
                continue

            result = cluster_bootstrap_auc(y, s, pids, n_bootstrap, ci_alpha, seed,
                                           return_samples=return_samples)
            if return_samples:
                auc, lo, hi, samples = result
                rows.append({**base, "auroc": auc, "auroc_lo": lo, "auroc_hi": hi,
                             "boot_samples": samples})
            else:
                auc, lo, hi = result
                rows.append({**base, "auroc": auc, "auroc_lo": lo, "auroc_hi": hi})
            if verbose:
                print(f"  [{name} / {grp_name}]  AUROC={auc:.3f} [{lo:.3f}\u2013{hi:.3f}]  "
                      f"n={n_patients} patients, {n_pos} events")

    return pd.DataFrame(rows)


def compute_results_all_df(assembled, score_label_pairs, results_by_sex_df=None,
                           n_bootstrap=1000, ci_alpha=0.05, seed=42,
                           min_events=5, out_path=None, force=False):
    """Compute unified AUROC DataFrame: overall + sex + age_group.

    If *out_path* is given and the file already exists, load and return it
    instead of recomputing.

    Returns a DataFrame with columns:
      task, group_var, subgroup, n_patients, n_pos, prevalence,
      auroc, auroc_lo, auroc_hi
    """
    if not force and out_path is not None and Path(out_path).exists():
        return pd.read_parquet(out_path)

    kw = dict(n_bootstrap=n_bootstrap, ci_alpha=ci_alpha, seed=seed, min_events=min_events)
    parts = []

    # Overall: use a synthetic constant column
    assembled_ov = assembled.copy()
    assembled_ov["_overall"] = "Overall"
    overall = compute_static_auroc(assembled_ov, score_label_pairs, "_overall", **kw)
    overall["group_var"] = "overall"
    parts.append(overall)

    # Per sex: reuse precomputed results or compute fresh
    if results_by_sex_df is not None:
        sex_df = results_by_sex_df.copy()
        sex_df["group_var"] = "sex_label"
        parts.append(sex_df[overall.columns])
    else:
        sex_df = compute_static_auroc(assembled, score_label_pairs, "sex_label", **kw)
        sex_df["group_var"] = "sex_label"
        parts.append(sex_df)

    # Per age group
    age_df = compute_static_auroc(assembled, score_label_pairs, "age_group", **kw)
    age_df["group_var"] = "age_group"
    parts.append(age_df)

    result = pd.concat(parts, ignore_index=True)
    if out_path is not None:
        result.to_parquet(out_path, index=False)
    return result
