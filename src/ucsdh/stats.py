"""Numbers quoted in the San Diego results, from ``data/ucsdh/medlog_data.csv``.

Every agreement number uses the aggregation of Figure 4c (``compute_agreement``): pairwise agreement
within each patient, question and run, averaged over the runs.
"""

from __future__ import annotations

import pandas as pd

from src.ucsdh.agreement import compute_agreement, load_medlog_data

# Agreement at or above this counts as full concordance (1.0 up to floating-point error).
FULL_AGREEMENT = 0.999


def agreement_table(df: pd.DataFrame) -> pd.DataFrame:
    """Average pairwise agreement per patient and question (one row per populated cell of Figure 4c)."""
    agreement, _, _ = compute_agreement(df)
    rows = [{"csn": csn, "question": q, "agreement": v} for csn, by_q in agreement.items() for q, v in by_q.items()]
    return pd.DataFrame(rows, columns=["csn", "question", "agreement"])


def question_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Per question: mean agreement, patients asked, and patients whose repeated answers disagreed at least once."""
    summary = cells.groupby("question").agg(
        mean_agreement=("agreement", "mean"),
        n_patients=("csn", "nunique"),
        n_discordant=("agreement", lambda a: int((a < FULL_AGREEMENT).sum())),
    )
    summary["pct_discordant"] = 100 * summary["n_discordant"] / summary["n_patients"]
    return summary.sort_values("mean_agreement")


def main_stats() -> None:
    """Print the cohort size, the records per patient and the agreement overall and per question."""
    df = load_medlog_data()
    cells = agreement_table(df)
    per_patient = df.groupby("csn").size()

    print("=" * 78)
    print("San Diego (UCSDH): LLM-based SEP-1 abstraction")
    print("=" * 78)
    print("\nCohort")
    print(f"  patients with LLM inference : {df['csn'].nunique()}")
    print(f"  SEP-1 questions             : {df['question'].nunique()}")
    print(f"  MedLog records              : {len(df):,}")
    print(f"  months                      : {', '.join(sorted(df['batch'].astype(str).unique()))}")
    print(
        f"  records per patient         : median {per_patient.median():.0f} "
        f"(IQR {per_patient.quantile(0.25):.0f}-{per_patient.quantile(0.75):.0f})"
    )

    print("\nPairwise agreement over patient-question pairs")
    print(f"  pairs                       : {len(cells)}")
    print(f"  mean                        : {cells['agreement'].mean() * 100:.1f}%")
    print(f"  fully concordant            : {(cells['agreement'] >= FULL_AGREEMENT).mean() * 100:.1f}%")

    print("\nPer question (ascending mean agreement; discordant = repeated answers disagreed at least once)")
    for question, r in question_summary(cells).iterrows():
        print(
            f"  {r['mean_agreement'] * 100:5.1f}%  patients {int(r['n_patients']):>2}  "
            f"discordant {int(r['n_discordant']):>2} ({r['pct_discordant']:4.1f}%)  {question}"
        )
