# Multi-Scale Wildfire Risk Prediction in Electric Power Systems

This repository is the public companion code release for the paper:

**Multi-Scale Wildfire Risk Prediction in Electric Power Systems: Graph vs Non-Graph Pipelines**

It packages the paper-facing workflow for:

- external context-layer pulls and feature construction,
- graph corpus construction and coarse regional views,
- Stage A regional screening for failure and ignition,
- Stage B local refinement for both tasks,
- final evaluation, figures, tables, and maps.

This repository does **not** include PG&E data, proprietary derived feature tables, trained checkpoints, or generated private outputs.

## What This Release Can Reproduce

With authorized private inputs placed under `data/private/`, this release is intended to reproduce the paper workflow for:

- `failure`: precision-oriented regional screening followed by local node refinement,
- `ignition`: recall-oriented regional screening followed by local K150 refinement,
- the final graph-vs-baseline comparisons reported in the paper.

Without those private inputs, the repository still documents the full implementation structure, wrapper commands, and output layout, but it cannot rerun the reported experiments end to end.

## Public Entry Points

Use the thin wrappers under `scripts/` as the public interface:

- `scripts/data.py`
  External data pulls and context-layer construction.
- `scripts/build.py`
  Core graph corpus construction, coarsening, dataset materialization, and Stage B dataset builders.
- `scripts/train.py`
  Stage A regional screeners and Stage B local refiners.
- `scripts/evaluate.py`
  Failure pipeline, ignition pipeline, and final graph-vs-baseline comparison.
- `scripts/analysis.py`
  Core paper figures, tables, and maps.

Optional paper-reported ablation studies are separated from the core reproduction surface:

- `scripts/ablation.py`
  Hourly augmentation, feature-engineering, and compact ablation workflows reported in the paper.

Implementation modules live under `src/pge_wildfire_risk/`. The `internal/` package is retained only as implementation support for inherited helpers that are still required by the released workflows.

## Environment Setup

Recommended setup uses the included Conda environment:

```bash
conda env create -f environment.yml
conda activate pge-wildfire-risk
```

If you prefer an existing environment, the pip requirements are also listed in `requirements.txt`:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Required Private Inputs

Place authorized private inputs under `data/private/`.

The minimum expected private tables are described in [data/README.md](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/data/README.md). At minimum, the released workflows expect files such as:

- `clean_structure.csv`
- `clean_span.csv`
- `Tx_ignitions_outage_clean.csv`

## Default Output Layout

The wrappers write generated outputs under `artifacts/` by default:

- `artifacts/feature_store/`
  External context features and daily/static intermediate products.
- `artifacts/graph_corpora/failure_benchmark/`
  Failure daily-anchor graph corpus and horizon views.
- `artifacts/graph_corpora/ignition_benchmark/`
  Ignition daily-anchor graph corpus and horizon views.
- `artifacts/coarse_datasets/`
  Shared coarse graph partitions such as `coarse_line_etl_k010`, `coarse_line_etl_k050`, and `coarse_line_etl_k150`.
- `artifacts/workspaces/failure_regional/`
  Failure Stage A coarse datasets and screener runs.
- `artifacts/workspaces/ignition_regional/`
  Ignition Stage A coarse datasets and screener runs.
- `artifacts/workspaces/failure_pipeline/`
  Failure Stage B datasets, runs, and evaluation outputs.
- `artifacts/workspaces/ignition_pipeline/`
  Ignition Stage B candidate tables, runs, and evaluation outputs.
- `artifacts/analysis_output/`
  Paper-facing summaries, figures, tables, maps, and final comparison bundles.

Everything under `artifacts/` is ignored by Git and is not part of the public release.

## Wrapper Help

Review the wrapper-level command surface before running anything:

```bash
python scripts/data.py --help
python scripts/build.py --help
python scripts/train.py --help
python scripts/evaluate.py --help
python scripts/analysis.py --help
python scripts/ablation.py --help
```

You can also smoke-test the public wrapper surface with:

```bash
python -m unittest discover -s tests -v
```

## Reproduction Guide

The public release is organized around the paper workflow rather than old experiment-version names. The typical order is:

1. Build external context layers.
2. Build task-specific graph corpora.
3. Coarsen the network at K=10, K=50, and K=150.
4. Materialize Stage A regional datasets.
5. Train Stage A screeners.
6. Build Stage B local datasets or candidate tables.
7. Train Stage B local refiners.
8. Evaluate the end-to-end pipelines.
9. Generate final comparison summaries, figures, and tables.

### 1. External Context Layers

Only rerun the pulls you actually need:

```bash
python scripts/data.py pull-weather --start 2019-01-01 --end 2019-12-31
python scripts/data.py pull-lightning
python scripts/data.py pull-drought
python scripts/data.py pull-terrain
python scripts/data.py pull-land-cover
python scripts/data.py pull-fire-fuel
python scripts/data.py pull-riparian
python scripts/data.py pull-bird-context
python scripts/data.py pull-census-context
```

### 2. Failure Workflow

Build the failure benchmark corpus:

```bash
python scripts/build.py build-failure-benchmark-corpus prepare --start-date 2019-01-01 --end-date 2019-12-31
python scripts/build.py build-failure-benchmark-corpus run-many --shards all --workers 4
python scripts/build.py build-failure-benchmark-corpus materialize-views
```

Build the failure coarse regions:

```bash
python scripts/build.py coarsen-failure --k 10
python scripts/build.py coarsen-failure --k 50
python scripts/build.py coarsen-failure --k 150
```

Materialize failure Stage A datasets:

```bash
python scripts/build.py materialize-failure-coarse-views
```

Train failure Stage A screeners:

```bash
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/failure_regional/coarse_datasets/horizon_30d/coarse_k010 --model-kind mgnn --tag failure_graph_k010
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/failure_regional/coarse_datasets/horizon_30d/coarse_k050 --model-kind mgnn --tag failure_graph_k050
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/failure_regional/coarse_datasets/horizon_30d/coarse_k010 --model-kind balanced_rf --tag failure_baseline_k010
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/failure_regional/coarse_datasets/horizon_30d/coarse_k050 --model-kind balanced_rf --tag failure_baseline_k050
```

Build and train the failure Stage B pipeline:

```bash
python scripts/build.py build-failure-local-datasets --tag failure_release --pipeline-kind graph
python scripts/build.py build-failure-local-datasets --tag failure_release --pipeline-kind baseline
python scripts/train.py train-failure-local-refiner --source-tag failure_release --tag failure_release --pipeline-kind graph
python scripts/train.py train-failure-local-refiner --source-tag failure_release --tag failure_release --pipeline-kind baseline
python scripts/evaluate.py evaluate-failure-pipeline --tag failure_release
```

### 3. Ignition Workflow

Build the ignition benchmark corpus:

```bash
python scripts/build.py build-ignition-benchmark-corpus prepare --start-date 2019-01-01 --end-date 2019-12-31
python scripts/build.py build-ignition-benchmark-corpus run-many --shards all --workers 4
python scripts/build.py build-ignition-benchmark-corpus materialize-views
```

Build the ignition coarse regions:

```bash
python scripts/build.py coarsen-ignition --k 10
python scripts/build.py coarsen-ignition --k 50
python scripts/build.py coarsen-ignition --k 150
```

Materialize ignition Stage A datasets:

```bash
python scripts/build.py materialize-ignition-coarse-views
```

Train ignition Stage A screeners:

```bash
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/ignition_regional/coarse_datasets/horizon_30d/coarse_k050 --model-kind mgnn --tag ignition_graph_k050
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/ignition_regional/coarse_datasets/horizon_30d/coarse_k050 --model-kind cnn --tag ignition_baseline_k050
```

Build and train the ignition Stage B pipeline:

```bash
python scripts/build.py build-ignition-local-tables --tag ignition_release --pipeline-kind graph
python scripts/build.py build-ignition-local-tables --tag ignition_release --pipeline-kind baseline
python scripts/train.py train-ignition-local-refiner --source-tag ignition_release --tag ignition_release --pipeline-kind graph
python scripts/train.py train-ignition-local-refiner --source-tag ignition_release --tag ignition_release --pipeline-kind baseline
python scripts/evaluate.py evaluate-ignition-pipeline --tag ignition_release
```

### 4. Final Comparison and Paper Outputs

Build the final graph-vs-baseline comparison bundle:

```bash
python scripts/evaluate.py evaluate-final-pipelines --tag release_compare --ignition-tag ignition_release --failure-tag failure_release
```

Generate the paper-facing figures and tables:

```bash
python scripts/analysis.py generate-benchmark-figures
python scripts/analysis.py generate-benchmark-tables
python scripts/analysis.py generate-system-map
python scripts/analysis.py generate-partition-maps
python scripts/analysis.py generate-event-maps
```

### 5. Optional Paper Ablations

The paper-reported hourly and feature-engineering studies are intentionally separated from the core reproduction path. Use the dedicated ablation wrapper when you need those results:

```bash
python scripts/ablation.py --help
```

## Recommended Reading Order

1. [scripts/build.py](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/scripts/build.py), [scripts/train.py](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/scripts/train.py), [scripts/evaluate.py](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/scripts/evaluate.py), and [scripts/analysis.py](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/scripts/analysis.py)
2. [docs/paper_to_code_map.md](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/docs/paper_to_code_map.md)
3. [docs/reproduction_workflow.md](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/docs/reproduction_workflow.md)
4. [docs/repository_structure.md](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/docs/repository_structure.md)
5. [scripts/ablation.py](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/scripts/ablation.py) and [src/pge_wildfire_risk/ablation/README.md](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/src/pge_wildfire_risk/ablation/README.md)
6. [src/pge_wildfire_risk/internal/README.md](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/src/pge_wildfire_risk/internal/README.md)

## Additional Notes

- This release is code-only. See [docs/data_availability.md](/C:/Users/bmb2tn/OneDrive%20-%20University%20of%20Virginia/Ph.D.%20Projects/PGE/multi-scale-wildfire-risk-prediction/docs/data_availability.md) for the data-sharing boundary.
- The `internal/` package is intentionally documented as support-only. Public users should not start there.
- Repo-local defaults now keep all generated outputs inside `artifacts/` unless you explicitly override them with environment variables.
