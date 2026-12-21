"""Tie-aware oracle and improvement summaries for saved evaluations."""

import pandas as pd

ORACLE_TIE_TOLERANCE = 1e-12


def oracle_gap_results(actual_nrmse: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Return each gap's lowest nRMSE and its fractional oracle credit by method."""
    oracle_nrmse = actual_nrmse.min(axis=1)
    optimal = actual_nrmse.sub(oracle_nrmse, axis=0).le(ORACLE_TIE_TOLERANCE)
    return oracle_nrmse, optimal.div(optimal.sum(axis=1), axis=0)


def improvement_potential(
    fixed_nrmse: pd.Series, selector_nrmse: pd.Series, oracle_nrmse: pd.Series,
) -> pd.DataFrame:
    """Calculate available and captured gains from aligned nRMSE summaries."""
    available = fixed_nrmse - oracle_nrmse
    captured = fixed_nrmse - selector_nrmse
    return pd.DataFrame({
        "Available gain": available,
        "Captured gain": captured,
        "Potential captured (%)": 100 * captured / available.where(available.gt(0)),
    })
