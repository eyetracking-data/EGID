"""Training-only fixed comparators for saved outer-fold evaluations."""

import numpy as np
import pandas as pd


def evaluate_fixed_baseline_by_fold(candidate_scores: pd.DataFrame) -> pd.DataFrame:
    """Return each fold's training-selected method and its held-out nRMSE.

    Rows are outer groups and columns are candidate methods. Each input score
    is the method's mean observed nRMSE within that group.
    """
    if len(candidate_scores) < 2 or candidate_scores.empty:
        raise ValueError("Fixed baseline selection requires at least two groups and one candidate.")
    if not candidate_scores.index.is_unique or not candidate_scores.columns.is_unique:
        raise ValueError("Outer groups and candidate methods must have unique labels.")
    if not np.isfinite(candidate_scores.to_numpy()).all():
        raise ValueError("Fixed baseline selection requires finite candidate scores in every group.")

    methods = [
        candidate_scores.drop(index=group).mean().idxmin()
        for group in candidate_scores.index
    ]
    return pd.DataFrame(
        {
            "method": methods,
            "nrmse": [
                candidate_scores.at[group, method]
                for group, method in zip(candidate_scores.index, methods, strict=True)
            ],
        },
        index=candidate_scores.index,
    )
