# Paper To Code Map

This release is organized around the paper workflow rather than legacy experiment-version names.

## Section 2: Study System, Data, And Feature Construction

- `scripts/data.py`
  Public wrapper for external context-layer pulls.
- `src/pge_wildfire_risk/data_sources/`
  Weather, lightning, drought, terrain, land cover, fuels, riparian, bird, and census pull scripts.
- `src/pge_wildfire_risk/utilities/`
  Daily/static alignment helpers such as `build_network_static.py`, `build_failures_daily.py`, `build_ebird_daily.py`, and `build_usdm_daily.py`.

## Section 2.4: Graph Construction And Regional Views

- `scripts/build.py`
  Public wrapper for graph corpus construction, coarsening, and Stage A dataset materialization.
- `src/pge_wildfire_risk/pipelines/build_temporal_event_graph_corpus.py`
  Shared temporal graph corpus used across tasks.
- `src/pge_wildfire_risk/pipelines/build_failure_benchmark_corpus.py`
  Failure daily-anchor graph corpus.
- `src/pge_wildfire_risk/pipelines/build_ignition_benchmark_corpus.py`
  Ignition daily-anchor graph corpus.
- `src/pge_wildfire_risk/pipelines/coarsen_failure_regions.py`
  Failure-side regional coarsening.
- `src/pge_wildfire_risk/pipelines/coarsen_ignition_regions.py`
  Ignition-side regional coarsening.
- `src/pge_wildfire_risk/pipelines/materialize_regional_screening_datasets.py`
  Horizon- and K-specific Stage A regional datasets.

## Section 3: Regional Screening And Local Refinement

Stage A:

- `scripts/train.py`
  Public wrapper for Stage A and Stage B training.
- `src/pge_wildfire_risk/pipelines/train_regional_screeners.py`
  Regional graph and non-graph screening models.

Failure Stage B:

- `src/pge_wildfire_risk/pipelines/build_failure_local_refinement_datasets.py`
  Converts Stage A regional shortlists into local node candidate datasets.
- `src/pge_wildfire_risk/pipelines/train_failure_local_refiner.py`
  Failure local node refinement.
- `src/pge_wildfire_risk/pipelines/evaluate_failure_pipeline.py`
  End-to-end failure pipeline evaluation.

Ignition Stage B:

- `src/pge_wildfire_risk/pipelines/build_ignition_local_refinement_tables.py`
  Converts Stage A outputs into local K150 candidate tables.
- `src/pge_wildfire_risk/pipelines/train_ignition_local_refiner.py`
  Ignition local K150 refinement.
- `src/pge_wildfire_risk/pipelines/evaluate_ignition_pipeline.py`
  End-to-end ignition pipeline evaluation.

## Section 4: Reported Comparisons, Figures, And Tables

- `scripts/evaluate.py`
  Public wrapper for pipeline evaluation and final comparison assembly.
- `src/pge_wildfire_risk/pipelines/compare_graph_and_baseline_pipelines.py`
  Final graph-vs-baseline comparison bundle.
- `scripts/analysis.py`
  Public wrapper for core figure, table, and map generation.
- `src/pge_wildfire_risk/figures/`
  System map, partition maps, event maps, paper figures, and paper tables.

## Paper-Reported Ablations

- `scripts/ablation.py`
  Public wrapper for optional hourly and feature-engineering studies reported in the paper.
- `src/pge_wildfire_risk/ablation/`
  Dataset builders, workspace helpers, and summary scripts for those paper-reported ablations.

## Support-Only Modules

- `src/pge_wildfire_risk/common/`
  Shared path and workspace helpers.
- `src/pge_wildfire_risk/graph_builder/`
  Lower-level graph-builder support modules.
- `src/pge_wildfire_risk/internal/`
  Inherited implementation-support modules retained because the released workflows still depend on them.
