#!/usr/bin/env python3
"""Compare total runtimes on 100 masked gaps from DWD station 01048.

Run with `python scripts/runtime_analysis.py` in the project environment.
Each ordering of the three variants is measured once. Loading the input,
sampling the gaps and checking the outputs happen outside the timer. Both RF
runs load the released model inside the timer. Every run writes three CSVs.
The benchmark tables supply the fixed reference and no errors are recomputed.
Temporary CSV and provenance files are discarded after the benchmark.
"""

from __future__ import annotations

from itertools import permutations
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from gap_imputation_benchmark.algorithm import DomainImputationConfig, impute_with_rf_selector
from gap_imputation_benchmark.algorithm import missing_values as mv
from gap_imputation_benchmark.algorithm.rf_domain_imputation import (
    DOMAIN_MODELS,
    _intermediate_path,
    _remove_outliers,
    _standardize_values,
    _validate,
    _write_frame,
)
from gap_imputation_benchmark.benchmark.features import extract_basic_gap_features
from gap_imputation_benchmark.benchmark.gaps import ArtificialGap
from gap_imputation_benchmark.domains.weather import load_dwd_station, load_weather_benchmark_config
from gap_imputation_benchmark.domains.weather.workflow import resolve_weather_data_dir
from gap_imputation_benchmark.imputers.registry import WEATHER_IMPUTERS
from scripts.build_weather_benchmark import sample_station_year_gaps

STATION = "01048"
VALUE = "gaze_x"
CONFIG = DomainImputationConfig(
    domain="weather", timestamp_col="timestamp", validity_col="is_valid",
    outlier_method="none", standardization_method="minmax",
)


def prepare_input() -> tuple[pd.DataFrame, list[tuple[int, int]], int]:
    weather = load_weather_benchmark_config(ROOT / "configs/weather_final.toml")
    source = (
        resolve_weather_data_dir(None) / "processed/temperature_2000_2025"
        / f"produkt_tu_stunde_19730101_20251231_{STATION}.txt"
    )
    observed = load_dwd_station(
        source, start="2002-01-01 00:00", end="2024-12-31 23:00", source_file=source.name,
    )
    if not observed["is_valid"].all():
        raise ValueError("The reference interval must be free of pre-existing missing values.")
    gaps = []
    for year in np.linspace(2002, 2024, 5, dtype=int):
        selected, skipped = sample_station_year_gaps(observed, STATION, int(year), weather)
        if skipped:
            raise ValueError(f"Incomplete gap sample for {year}.")
        gaps.extend(selected)
    if len(gaps) != 100 or any(
        left.right_context_end_idx > right.left_context_start_idx
        for left, right in zip(gaps, gaps[1:])
    ):
        raise ValueError("Expected 100 gaps with disjoint context windows.")

    intervals = [(gap.gap_start_idx, gap.gap_end_idx) for gap in gaps]
    masked = observed[["timestamp", VALUE, "is_valid"]].copy()
    missing = np.zeros(len(masked), dtype=bool)
    for start, stop in intervals:
        missing[start:stop] = True
    masked.loc[missing, [VALUE]] = np.nan
    masked.loc[missing, "is_valid"] = False
    if mv._find_gaps(masked[VALUE].to_numpy()) != intervals:
        raise ValueError("The masked gaps differ from the sampled gaps.")
    return masked, intervals, weather.random_state


def fill_gaps(frame: pd.DataFrame, fixed_method: str | None) -> np.ndarray:
    """Apply the existing RF decision and fallback rules without recording activities."""
    policy = DOMAIN_MODELS[CONFIG.domain]
    artifact = None
    if fixed_method is None:
        artifact = joblib.load(Path(policy["artifact_dir"]) / policy["artifact_filename"])
        required = {"model", "feature_imputer", "feature_columns", "method_names"}
        if missing := required - artifact.keys():
            raise ValueError(f"Selector artifact misses keys: {sorted(missing)}")

    values = pd.to_numeric(frame[VALUE], errors="coerce").to_numpy(dtype=float, copy=True)
    values[~frame["is_valid"].to_numpy(dtype=bool)] = np.nan
    gaps = mv._find_gaps(values)
    reference = values.copy()
    timestamps_ms, rate, timestamps = mv._timestamps(frame, CONFIG)
    minimum_duration, maximum_duration = policy["validated_gap_duration_range_ms"]
    for start, stop in gaps:
        valid = np.isfinite(values)
        candidate = mv._candidate_for_gap(
            values, valid, timestamps_ms, start, stop, rate, policy["min_context_valid_fraction"],
        )
        if isinstance(candidate, tuple):
            continue
        if not minimum_duration <= candidate.realized_gap_duration_ms <= maximum_duration:
            continue
        runtime = ArtificialGap(
            candidate, np.full(stop - start, np.nan),
            mv._runtime_recording(values, valid, timestamps_ms, timestamps),
        )
        if artifact is None:
            methods = [fixed_method]
        else:
            scale_floor = artifact.get("feature_scale_floor", {}).get("value")
            if scale_floor is None:
                scale_floor = mv._scale_floor_from_recording(reference, policy["scale_floor_recording_iqr_fraction"])
            if scale_floor is None:
                continue
            try:
                features = extract_basic_gap_features(runtime, float(scale_floor))
            except (ValueError, TypeError):
                continue
            _, scores = mv._predict_method(artifact, mv._selector_features(features, artifact, policy))
            methods = mv._rank_candidates(scores, list(artifact["method_names"]))

        for method in methods:
            try:
                outcome = (WEATHER_IMPUTERS[method](runtime) if artifact is None
                           else mv._apply_method(method, runtime, policy))
            except Exception:
                if artifact is None:
                    raise
                continue
            if not outcome.method_applicable:
                continue
            try:
                predictions = np.asarray(outcome.predictions, dtype=float)
            except (ValueError, TypeError):
                continue
            if predictions.shape == (stop - start,) and np.isfinite(predictions).all():
                values[start:stop] = predictions
                break
    return values


def run_without_provenance(
    frame: pd.DataFrame, output: Path, fixed_method: str | None = None,
) -> pd.DataFrame:
    """Use the pipeline's numerical operations and CSV writes without run or gap records."""
    _validate(CONFIG, frame, VALUE)
    observed = pd.to_numeric(frame[VALUE], errors="coerce").to_numpy(dtype=float, copy=True)
    observed[~frame["is_valid"].to_numpy(dtype=bool)] = np.nan
    after_outliers = frame.copy()
    after_outliers[VALUE], _ = _remove_outliers(observed, CONFIG.outlier_method, CONFIG.outlier_threshold)
    _write_frame(after_outliers, _intermediate_path(output, "after_outlier_detection"))

    imputed = after_outliers.copy()
    imputed[VALUE] = fill_gaps(after_outliers, fixed_method)
    _write_frame(imputed, _intermediate_path(output, "after_missing_value_imputation"))

    result = imputed.copy()
    result[VALUE], _ = _standardize_values(imputed[VALUE].to_numpy(dtype=float), CONFIG.standardization_method)
    _write_frame(result, output)
    return result


def main() -> None:
    masked, gaps, seed = prepare_input()
    report = json.loads((ROOT / "results/weather/lodo/metadata.json").read_text(encoding="utf-8"))
    fixed_method = report["comparison_baselines"]["general_oracle_method"]
    labels = (f"{fixed_method} (fixed reference)", "RF without provenance", "RF with provenance")
    timings = {label: [] for label in labels}
    successes = {}
    print(f"DWD {STATION} · 2002–2024 · {len(masked):,} hourly rows · seed {seed}", flush=True)
    print(f"{platform.system()} {platform.machine()} · {os.cpu_count()} logical CPUs · Python {platform.python_version()}", flush=True)

    with TemporaryDirectory(prefix="egid-runtime-") as directory:
        run_dir = Path(directory)
        input_csv = run_dir / "masked_input.csv"
        _write_frame(masked, input_csv)
        for round_number, order in enumerate(permutations(labels), start=1):
            rf_results = {}
            for label in order:
                frame = masked.copy()
                output = run_dir / str(round_number) / label / "imputed.csv"
                if label == labels[2]:
                    provenance_path = output.with_name("provenance.json")
                    start = perf_counter()
                    result, _ = impute_with_rf_selector(
                        frame, VALUE, config=CONFIG, input_path=input_csv,
                        output_path=output, provenance_path=provenance_path,
                    )
                    elapsed = perf_counter() - start
                    if {path.name for path in output.parent.rglob("*.json")} != {
                        "provenance.json", "outlier_metadata.json", "missing_value_metadata.json",
                        "standardization_metadata.json",
                    }:
                        raise RuntimeError("The RF run did not write all four provenance JSON files.")
                else:
                    method = fixed_method if label == labels[0] else None
                    start = perf_counter()
                    result = run_without_provenance(frame, output, fixed_method=method)
                    elapsed = perf_counter() - start
                timings[label].append(elapsed)
                filled = np.isfinite(result[VALUE].to_numpy())
                count = sum(bool(filled[first:last].all()) for first, last in gaps)
                if successes.setdefault(label, count) != count:
                    raise RuntimeError(f"Gap coverage changed between repetitions for {label}.")
                if label != labels[0]:
                    rf_results[label] = result
            pd.testing.assert_frame_equal(rf_results[labels[1]], rf_results[labels[2]], check_exact=True)

    table = pd.DataFrame({
        "Method": labels,
        "Number of Gaps": len(gaps),
        "Successfully Imputed Gaps": [successes[label] for label in labels],
        "Median Total Runtime (s)": [median(timings[label]) for label in labels],
    })
    print("\nMedian of six runs per variant, one for each order.")
    print(table.to_string(index=False, float_format=lambda seconds: f"{seconds:.3f}"))


if __name__ == "__main__":
    main()
