# Reproduction Workflow

This document gives the shortest wrapper-level path through the public release.

## 1. Prepare The Environment

```bash
conda env create -f environment.yml
conda activate pge-wildfire-risk
```

## 2. Place Authorized Private Inputs

Put proprietary inputs under `data/private/`.

At minimum, the released workflow expects private network and event tables such as:

- `clean_structure.csv`
- `clean_span.csv`
- `Tx_ignitions_outage_clean.csv`

## 3. Build Context Layers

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

## 4. Build Failure Graph Corpora And Coarse Views

```bash
python scripts/build.py build-failure-benchmark-corpus prepare
python scripts/build.py build-failure-benchmark-corpus run-many --shards all --workers 4
python scripts/build.py build-failure-benchmark-corpus materialize-views
python scripts/build.py coarsen-failure --k 10
python scripts/build.py coarsen-failure --k 50
python scripts/build.py coarsen-failure --k 150
python scripts/build.py materialize-failure-coarse-views
```

## 5. Train And Evaluate The Failure Pipeline

Stage A:

```bash
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/failure_regional/coarse_datasets/horizon_07d/coarse_k050 --model-kind mgnn --tag failure_graph_k050
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/failure_regional/coarse_datasets/horizon_07d/coarse_k050 --model-kind balanced_rf --tag failure_baseline_k050
```

Stage B:

```bash
python scripts/build.py build-failure-local-datasets --tag failure_release --pipeline-kind graph
python scripts/build.py build-failure-local-datasets --tag failure_release --pipeline-kind baseline
python scripts/train.py train-failure-local-refiner --source-tag failure_release --tag failure_release --pipeline-kind graph
python scripts/train.py train-failure-local-refiner --source-tag failure_release --tag failure_release --pipeline-kind baseline
python scripts/evaluate.py evaluate-failure-pipeline --tag failure_release
```

## 6. Build Ignition Graph Corpora And Coarse Views

```bash
python scripts/build.py build-ignition-benchmark-corpus prepare
python scripts/build.py build-ignition-benchmark-corpus run-many --shards all --workers 4
python scripts/build.py build-ignition-benchmark-corpus materialize-views
python scripts/build.py coarsen-ignition --k 10
python scripts/build.py coarsen-ignition --k 50
python scripts/build.py coarsen-ignition --k 150
python scripts/build.py materialize-ignition-coarse-views
```

## 7. Train And Evaluate The Ignition Pipeline

Stage A:

```bash
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/ignition_regional/coarse_datasets/horizon_07d/coarse_k050 --model-kind mgnn --tag ignition_graph_k050
python scripts/train.py train-regional-screeners --dataset-dir artifacts/workspaces/ignition_regional/coarse_datasets/horizon_07d/coarse_k050 --model-kind cnn --tag ignition_baseline_k050
```

Stage B:

```bash
python scripts/build.py build-ignition-local-tables --tag ignition_release --pipeline-kind graph
python scripts/build.py build-ignition-local-tables --tag ignition_release --pipeline-kind baseline
python scripts/train.py train-ignition-local-refiner --source-tag ignition_release --tag ignition_release --pipeline-kind graph
python scripts/train.py train-ignition-local-refiner --source-tag ignition_release --tag ignition_release --pipeline-kind baseline
python scripts/evaluate.py evaluate-ignition-pipeline --tag ignition_release
```

## 8. Build The Final Graph-Vs-Baseline Comparison

```bash
python scripts/evaluate.py evaluate-final-pipelines --tag release_compare --ignition-tag ignition_release --failure-tag failure_release
```

## 9. Generate The Paper Outputs

```bash
python scripts/analysis.py generate-benchmark-figures
python scripts/analysis.py generate-benchmark-tables
python scripts/analysis.py generate-system-map
python scripts/analysis.py generate-partition-maps
python scripts/analysis.py generate-event-maps
```

## Optional Paper Ablations

Hourly augmentation, feature-engineering, and compact ablation studies are intentionally separated from the shortest core reproduction path.

Use:

```bash
python scripts/ablation.py --help
```

## Optional Validation

Smoke-test the public wrapper layer with:

```bash
python -m unittest discover -s tests -v
```

## Practical Note

Because the reported datasets are proprietary, a full public rerun is only possible for users with authorized access to the private inputs. This repository is intended to make the complete published workflow legible and auditable without publishing sensitive data.
