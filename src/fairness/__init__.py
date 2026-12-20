"""Fairness analysis package: subgroup AUROC, disparity over time, and CUSUM surveillance."""

from .dynamic import compute_cusum, compute_disparity_over_time, compute_fairness_over_time  # noqa: F401
from .static import compute_results_all_df, compute_static_auroc  # noqa: F401
from .utils import cluster_bootstrap_auc  # noqa: F401
