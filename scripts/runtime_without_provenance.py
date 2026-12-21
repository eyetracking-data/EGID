"""Provenance-free RF run for the runtime notebook's disabled-outlier settings."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from gap_imputation_benchmark.algorithm import missing_values as mv
from gap_imputation_benchmark.algorithm.rf_domain_imputation import (
    DOMAIN_MODELS,
    DomainImputationConfig,
    _intermediate_path,
    _validate,
    _write_frame,
)
from gap_imputation_benchmark.benchmark.gaps import ArtificialGap


def run_without_provenance(
    frame: pd.DataFrame, value_col: str, *, config: DomainImputationConfig, output_path: Path,
) -> pd.DataFrame:
    """Use the production RF operations and CSV exports without provenance records.

    This benchmark helper implements the notebook's disabled outlier detection
    and standardization settings. The model's normal feature and imputer result
    objects are used directly; their diagnostics are not collected into logs.
    """
    _validate(config, frame, value_col)
    if config.outlier_method != "none" or config.standardization_method is not None:
        raise ValueError("This runtime helper requires disabled outlier detection and standardization.")

    # Same input preparation and data_1 CSV as the regular outlier stage.
    values = pd.to_numeric(frame[value_col], errors="coerce").to_numpy(dtype=float).copy()
    valid = np.isfinite(values) if config.validity_col is None else (
        frame[config.validity_col].fillna(False).astype(bool).to_numpy() & np.isfinite(values)
    )
    values[~valid] = np.nan
    data_1 = frame.copy()
    data_1[value_col] = values.copy()
    _write_frame(data_1, _intermediate_path(output_path, "after_outlier_detection"))

    # Load and validate the same model without hashing it for provenance.
    policy = DOMAIN_MODELS[config.domain]
    artifact_path = Path(policy["artifact_dir"]) / policy["artifact_filename"]
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Validated selector artifact is missing: {artifact_path}")
    artifact = joblib.load(artifact_path)
    required = {"model", "feature_imputer", "feature_columns", "method_names"}
    if missing := required - set(artifact):
        raise ValueError(f"Selector artifact misses keys: {sorted(missing)}")

    # Same gap detection, feature extraction, prediction, ranking and fallback.
    values = pd.to_numeric(data_1[value_col], errors="coerce").to_numpy(dtype=float).copy()
    valid = np.isfinite(values) if config.validity_col is None else (
        data_1[config.validity_col].fillna(False).astype(bool).to_numpy() & np.isfinite(values)
    )
    values[~valid] = np.nan
    gaps = mv._find_gaps(values)
    normalization_reference_values = values.copy()
    timestamps_ms, sampling_rate_hz, timestamps = mv._timestamps(data_1, config)
    for start, end in gaps:
        valid = np.isfinite(values)
        candidate = mv._candidate_for_gap(
            values, valid, timestamps_ms, start, end, sampling_rate_hz,
            float(policy["min_context_valid_fraction"]),
        )
        if isinstance(candidate, tuple):
            continue
        validated_range = policy["validated_gap_duration_range_ms"]
        if (validated_range is not None
                and not validated_range[0] <= candidate.realized_gap_duration_ms <= validated_range[1]
                and not config.impute_outside_validated_gap_range):
            continue
        trained_scale_floor = artifact.get("feature_scale_floor", {}).get("value")
        scale_floor = (float(trained_scale_floor) if trained_scale_floor is not None else
                       mv._scale_floor_from_recording(normalization_reference_values,
                                                      float(policy["scale_floor_recording_iqr_fraction"])))
        if scale_floor is None:
            continue
        runtime = ArtificialGap(
            candidate=candidate, ground_truth=np.full(end - start, np.nan),
            masked_recording=mv._runtime_recording(values, valid, timestamps_ms, timestamps),
        )
        try:
            extracted = mv.extract_basic_gap_features(runtime, scale_floor)
        except (ValueError, TypeError):
            continue
        selector_features = mv._selector_features(extracted, artifact, policy)
        _, scores = mv._predict_method(artifact, selector_features)
        methods_to_try = mv._rank_candidates(scores, list(artifact["method_names"]))
        for method in methods_to_try:
            try:
                outcome = mv._apply_method(method, runtime, policy)
            except Exception:
                continue
            if not outcome.method_applicable:
                continue
            try:
                predictions = np.asarray(outcome.predictions, dtype=float)
            except (TypeError, ValueError):
                continue
            if predictions.shape == (end - start,) and np.isfinite(predictions).all():
                values[start:end] = predictions
                break

    data_2 = data_1.copy()
    data_2[value_col] = values
    _write_frame(data_2, _intermediate_path(output_path, "after_missing_value_imputation"))

    # Standardization is disabled, but its final CSV is still written.
    result = data_2.copy()
    result[value_col] = pd.to_numeric(data_2[value_col], errors="coerce").to_numpy(dtype=float).copy()
    _write_frame(result, output_path)
    return result
