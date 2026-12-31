"""Train the final Eye Tracking selector using saved inner LODO scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from gap_imputation_benchmark.benchmark.fold_local_scaling import fold_local_feature_frame, learn_feature_scale_floor
from gap_imputation_benchmark.benchmark.output_contract import (
    SELECTOR_ARTIFACT_OUTPUTS,
    validate_output_contract,
)
from gap_imputation_benchmark.domains.eyetracking import EYE_TRACKING_DOMAIN
from gap_imputation_benchmark.paths import project_relative_path_or_label
from gap_imputation_benchmark.selection.native import (
    HYPERPARAMETER_CANDIDATES,
    RANDOM_STATE,
    load_learnable_gaps,
    target_columns as selector_target_columns,
)


DOMAIN = "eye_tracking"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--lodo-results-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def target_columns() -> list[str]:
    return selector_target_columns(EYE_TRACKING_DOMAIN)


def load_gaps(benchmark_dir: Path) -> pd.DataFrame:
    return load_learnable_gaps(benchmark_dir, EYE_TRACKING_DOMAIN)


def select_final_parameters(
    tuning_path: Path, datasets: set[str]
) -> tuple[dict[str, object], dict[str, object]]:
    """Give each outer fold equal weight when comparing inner validation scores."""
    tuning = pd.read_csv(tuning_path)
    score = "inner_lodo_macro_mean_selected_nrmse"
    keys = ["candidate_index", "outer_target_dataset"]
    expected = pd.MultiIndex.from_product(
        [range(1, len(HYPERPARAMETER_CANDIDATES) + 1), sorted(datasets)], names=keys
    )
    tuning = tuning.set_index(keys, verify_integrity=True).sort_index()
    if not tuning.index.equals(expected):
        raise ValueError("Expected one tuning result per candidate and outer dataset.")
    if not np.isfinite(tuning[score]).all():
        raise ValueError("Inner LODO scores must be finite.")

    # Candidate indices refer to the grid used during nested evaluation.
    for index, parameters in enumerate(HYPERPARAMETER_CANDIDATES, start=1):
        rows = tuning.loc[index]
        for name, value in parameters.items():
            column = rows[name]
            if isinstance(value, (int, float)):
                column = pd.to_numeric(column, errors="coerce")
            matches = column.isna() if value is None else column.eq(value)
            if not matches.fillna(False).all():
                raise ValueError(f"Candidate {index} differs from the tuning table for {name}.")

    means = tuning.groupby(level="candidate_index")[score].mean()
    winner = int(means.idxmin())
    return dict(HYPERPARAMETER_CANDIDATES[winner - 1]), {
        "selection_source": "mean inner-LODO nRMSE across completed outer LODO folds",
        "selected_candidate_index": winner,
        "mean_inner_lodo_selected_nrmse": float(means.loc[winner]),
    }


def main() -> None:
    args = parse_args()
    benchmark_dir, artifact_dir = args.benchmark_dir.resolve(), args.artifact_dir.resolve()
    if artifact_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Artifact directory already exists: {artifact_dir}")
    gaps = load_gaps(benchmark_dir)
    if gaps["dataset_id"].nunique() < 2:
        raise ValueError("Global LODO requires at least two datasets.")

    parameters, selection = select_final_parameters(
        args.lodo_results_dir / "lodo_hyperparameter_tuning.csv", set(gaps["dataset_id"])
    )

    feature_scale_floor = learn_feature_scale_floor(gaps)
    imputer = SimpleImputer(strategy="median")
    x_all = imputer.fit_transform(fold_local_feature_frame(
        gaps,
        feature_scale_floor,
        feature_columns=EYE_TRACKING_DOMAIN.feature_columns,
        scale_dependent_feature_numerators=dict(EYE_TRACKING_DOMAIN.scale_dependent_feature_numerators),
    ))
    model = RandomForestRegressor(**parameters, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(x_all, gaps.loc[:, target_columns()])

    artifact = {
        # Keep this metadata beside the model so loading code can reject a
        # feature, method, or domain mismatch before any inference happens.
        "artifact_type": "selector_artifact",
        "domain": DOMAIN,
        "model": model,
        "feature_imputer": imputer,
        "feature_columns": list(EYE_TRACKING_DOMAIN.feature_columns),
        "method_names": list(EYE_TRACKING_DOMAIN.methods),
        "hyperparameters": parameters,
        "hyperparameter_selection": selection,
        "random_state": RANDOM_STATE,
        "training_rows": len(gaps), "training_datasets": sorted(gaps["dataset_id"].unique()),
        "target_definition": "absolute seven-method per-gap locally normalised nRMSE",
        "selection_rule": "method with smallest predicted absolute nRMSE",
        "model_type": "native shared multi-output RandomForestRegressor",
        "feature_scale_floor": {
            "value": feature_scale_floor,
            "source": "first percentile of positive local-context IQRs across final training gaps",
            "test_data_contribute_to_floor": False,
        },
    }
    metadata = {key: value for key, value in artifact.items() if key not in {"model", "feature_imputer"}}
    artifact_dir.mkdir(parents=True, exist_ok=args.overwrite)
    with TemporaryDirectory(dir=artifact_dir) as tmp:
        staged = Path(tmp)
        joblib.dump(artifact, staged / "selector.joblib")
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        validate_output_contract(staged, SELECTOR_ARTIFACT_OUTPUTS)
        for name in SELECTOR_ARTIFACT_OUTPUTS:
            (staged / name).replace(artifact_dir / name)
    print(f"Selected candidate {selection['selected_candidate_index']}: {parameters}")
    output_location = project_relative_path_or_label(
        artifact_dir,
        fallback_label="configured artifact directory",
    )
    print(f"\nSaved final native seven-method selector to: {output_location}")


if __name__ == "__main__":
    main()
