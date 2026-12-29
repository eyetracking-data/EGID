# Context-Aware and Traceable Missing Value Imputation for Time-Series

This repository provides the reproducible implementation of context-aware and traceable missing-value imputation for time-series data. It includes benchmarks and domain-specific method selectors for Eye Tracking, Weather, and Traffic, a pipeline for applying the selectors to real missing segments, and a provenance framework that links workflow-level lineage with gap-specific context, recommendations, execution attempts, applied methods, and outcomes.

## Gap Imputation Benchmark

The Gap Imputation Benchmark evaluates Eye Tracking, Weather, and Traffic using a shared architecture and one domain-specific selector per domain. For each artificial gap, the selector predicts the normalized errors of established reconstruction methods from observable context features and ranks the candidates for gap-specific imputation.

The repository contains no raw study data. Raw inputs stay in user-controlled external directories; only code, configuration, documentation, derived benchmark tables, evaluation outputs, and artifact metadata are included in the repository.

The complete benchmark protocol, including artificial-gap sampling, candidate
methods, normalization, and grouped evaluation, is specified in
[docs/methods.md](docs/methods.md). The 16 observable selector features are
defined in [docs/selector_features.md](docs/selector_features.md), and
[REPRODUCE.md](REPRODUCE.md) describes the domain workflows from external
source data. The provenance-aware preprocessing pipeline for real missing
segments is documented in [docs/algorithm_usage.md](docs/algorithm_usage.md).

### Scope and Interpretation

The benchmark compares method-specific normalized reconstruction errors on
artificial gaps drawn only from originally observed samples. A domain-specific
multi-output Random Forest predicts one normalized error per candidate method
from observable context around a gap; the method with the lowest predicted
error is selected. The selector does not reconstruct values itself and does not
use hidden gap values, oracle labels, or group identifiers as input features.

The nested group-wise evaluations provide the confirmatory performance
estimates. Final selector artifacts are fitted after that evaluation on all
eligible gaps in their domain; they are deployment artifacts, not an additional
unbiased performance estimate. See [docs/methods.md](docs/methods.md) for the
complete protocol and limitations.

### Repository Layout

```text
src/gap_imputation_benchmark/  Installable package
  benchmark/                   Shared gaps, metrics, features, splits, and output contracts
  domains/                     Eye-Tracking, Weather, and Traffic adapters and workflows
  imputers/                    Candidate-method registries
  selection/                   Selector training, evaluation, and inference
  algorithm/                   Provenance-aware preprocessing pipeline
scripts/                       Command-line scripts for benchmark construction, evaluation, training, runtime analysis, and artifact download
notebooks/                     Domain-specific workflows, extended evaluation, and algorithm examples
configs/                       Strict, versioned TOML protocol configurations
tests/                         Automated tests
data/                          External-data documentation only; raw data is ignored
benchmarks/                    Published derived benchmark tables and metadata
results/                       Published nested-evaluation outputs, rule-based selection results, and metadata
artifacts/                     Selector metadata; selector binaries are GitHub Release assets
docs/                          Methods, feature definitions, and algorithm usage
```

Each domain builder produces the same required set of benchmark-output files.
The required files and their purposes are defined in
[docs/methods.md](docs/methods.md#8-exclusions-and-output-artifacts) and
implemented in
[`src/gap_imputation_benchmark/benchmark/output_contract.py`](src/gap_imputation_benchmark/benchmark/output_contract.py).

### Installation and Verification

The tested interpreter version is recorded in [runtime.txt](runtime.txt).
Create an isolated environment, install the pinned dependencies, then install
the package itself:

On macOS, install the tested interpreter with Homebrew first if
`python3.12 --version` is unavailable:

```bash
brew install python@3.12
```

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock.txt
python -m pip install -e . --no-deps
python -m pytest
```

The tests cover deterministic sampling, leakage controls, feature extraction,
method applicability, artifact compatibility, and the three domain workflows.
They do not require external raw data or selector binaries and do not download
anything from the network.

### Selector Artifacts

Selector binaries are intentionally distributed as GitHub Release assets rather
than committed to Git. Downloading is always explicit; importing the library or
running the algorithm never contacts the network.

```bash
python scripts/download_artifact.py --all
```

To download one selector, use `--domain eye_tracking`, `--domain weather`, or
`--domain traffic`. The command checks the asset size, SHA-256 digest, and
artifact compatibility before placing it at
its configured destination (for example,
`artifacts/eyetracking/selector.joblib` for `--domain eye_tracking`). The
release mapping, expected checksums, and destinations are in
[artifacts/manifest.json](artifacts/manifest.json).
Use `--force` only when intentionally replacing an existing local binary.

### External Data and Local Configuration

Raw inputs must remain outside the clone. Configure only the domain you intend
to run, either as environment variables or in a local `.env` file (ignored by
Git):

```dotenv
BENCHMARK_DATA_DIR="/absolute/path/to/eyetracking-data"
WEATHER_DATA_DIR="/absolute/path/to/weather-data"
TRAFFIC_DATA_DIR="/absolute/path/to/traffic-data"
```

The matching data guide specifies the required layout, source terms, and
citations: [Eye Tracking](data/eye_tracking.md), [Weather](data/weather.md),
and [Traffic](data/traffic.md). The full reproduction guide documents the
optional output-directory variables as well.

Each data-directory variable must name the directory that contains its `raw/`
subdirectory, not the `raw/` directory itself.

For shell commands that should use a local `.env` file, load it explicitly:

```bash
set -a
source .env
set +a
```

Never point a new full reproduction at the versioned `benchmarks/`,
`results/`, or `artifacts/` directories. Use fresh output directories so the
published reference outputs remain unchanged.

### Reproduction Workflows

The canonical notebook sequence and command-line instructions are in
[REPRODUCE.md](REPRODUCE.md). The main implementations are also exposed through
the scripts in `scripts/`. The
frozen paper-workflow settings are [Eye Tracking](configs/eye_tracking_final.toml),
[Weather](configs/weather_final.toml), and
[Traffic](configs/traffic_final.toml). Their loaders reject missing and unknown
keys so protocol changes remain explicit.

### Extended Evaluation

The following notebooks examine how well the adaptive selector generalizes
across Eye Tracking, Weather, and Traffic, which features inform its choices,
and how robust the observed improvements are. The runtime analysis uses
Weather data only.

| Notebook | Purpose |
|---|---|
| [`compare_imputation_methods.ipynb`](notebooks/compare_imputation_methods.ipynb) | Compares the selector with individual methods and measures how often it selects a method that outperforms the best fixed method. |
| [`statistical_significance.ipynb`](notebooks/statistical_significance.ipynb) | Uses regression and bootstrap analyses to assess the significance and robustness of differences in normalized reconstruction error. |
| [`train_test_generalization.ipynb`](notebooks/train_test_generalization.ipynb) | Compares how much of the available improvement over the best fixed method the selector captures on training and held-out gaps. |
| [`feature_importance.ipynb`](notebooks/feature_importance.ipynb) | Measures how shuffling each context feature affects the fitted selector’s performance on held-out groups. |
| [`feature_ablation.ipynb`](notebooks/feature_ablation.ipynb) | Retrains the selector with different feature subsets and compares their performance. |
| [`feature_predictability.ipynb`](notebooks/feature_predictability.ipynb) | Tests whether gaps with similar context features yield better method recommendations than randomly chosen gaps. |
| [`rule_based_selection.ipynb`](notebooks/rule_based_selection.ipynb) | Compares the Random Forest selector with a shallow decision tree that predicts the best method directly. |
| [`runtime_analysis.ipynb`](notebooks/runtime_analysis.ipynb) | Compares the runtime of eight fixed methods and three configurations of the adaptive selector on hourly temperature data. |

Run `train_test_generalization.ipynb` before `feature_importance.ipynb` and
`feature_ablation.ipynb`. Both analyses rely on the fold-specific outputs stored in
`scratch/selector_generalization/`.

The [detailed Eye Tracking analysis](notebooks/eyetracking/05_detailed_selector_analysis.ipynb)
examines how often the selector chooses each method and how much of the
available improvement over PCHIP it captures across the four datasets.
It also compares predicted and observed reconstruction errors by gap length.

### Using the Preprocessing Algorithm

`gap_imputation_benchmark.algorithm` implements a three-stage, provenance-aware
pipeline: optional outlier detection, selector-based missing-value imputation,
and optional standardization. It applies a downloaded selector artifact to real
gaps; it neither creates artificial gaps nor retrains the selector.

Use the self-contained synthetic example at
`notebooks/algorithm/synthetic_example/01_example_pipeline_call.ipynb` or the
complete input, configuration, and provenance guide in
[docs/algorithm_usage.md](docs/algorithm_usage.md). Generated algorithm-example
outputs are committed as reference results; additional local runs remain ignored by Git.

## Provenance-Aware Preprocessing

Provenance-aware preprocessing documents each adaptive decision, including its observable context, recommendation, execution attempts, applied method, and outcome. ProvCards combine this gap-indexed metadata with workflow-level lineage and can be grouped into ProvDecks, transformed into ProvGraphs, serialized as PROV-JSON, or stored in the Neo4j-based Artifact Database.

The folder `prov` contains all the code related to Provenance. ProvCards can be stored in and extracted from a Neo4j database using the methods in `prov/artifact_db.py`.
The `prov/prov_manager.py` file offers methods to convert between ProvCards, ProvDecks, and ProvJSON.
To generate a ProvGraph, use `prov/visualizer.py`.

There is a code example in `prov/time_series_prov_extractor.py`. The script uses a logfile generated by the preprocessing algorithm and located in the `prov/time_series_example` folder and saves all the provenance information contained in the logfile to the artifact database. Then, it creates a ProvDeck, a ProvJSON file, as well as a visual graph representation of the ProvCards stored in the database. It also prints the time needed for every step.

In the notebook `prov/questions.ipynb` are answers to 7 provenance questions, evaluated on the time series example. The answers are prerendered as SVG, but can also be obtained by running the given Cypher queries in the Neo4j Browser interface.

### Requirements

Install prov related requirements using ```pip install -r requirements_provenance.txt```.

### Artifact Database

To use the artifact database create a .env file containing

````
NEO4J_URI=neo4j://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=provenance
````

and run ``docker compose up -d``. If you want to change the password you have to change it in the docker compose file as well. The standard password is *provenance*.

## Licence and Attribution

The source code is licensed under the [MIT License](LICENSE). Derived tables,
results, and model artifacts remain subject to the licenses and attribution
requirements of their external data sources. Consult the relevant guide under
[data/](data/) before reusing or redistributing a derived output.

# Authors

* Tanja Auge [tanja.auge\@ur.de](mailto:tanja.auge\@ur.de)
* Marinus Holitschke [marinus.holitschke\@stud.uni-regensburg.de](mailto:marinus.holitschke\@stud.uni-regensburg.de)
* Jennifer Landes [jennifer.landes\@ur.de](mailto:jennifer.landes\@ur.de)
* Oliver Ring [oliver.ring\@stud.uni-regensburg.de](mailto:oliver.ring\@stud.uni-regensburg.de)
