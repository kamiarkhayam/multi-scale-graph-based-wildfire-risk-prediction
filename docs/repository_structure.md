# Repository Structure

The public release is intentionally split between a small runnable surface and a larger implementation layer.

## Top-Level Layout

```text
multi-scale-wildfire-risk-prediction/
├── data/
├── docs/
├── scripts/
├── src/
│   └── pge_wildfire_risk/
├── tools/
├── tests/
├── environment.yml
├── requirements.txt
├── README.md
└── paths.env.example
```

## What Each Directory Is For

- `data/`
  Placeholder for authorized private inputs. Public data are not shipped in this repository.
- `docs/`
  Paper-to-code map, reproduction guide, repository structure, and data availability notes.
- `scripts/`
  Public entry points. External users should start here, with `scripts/ablation.py` reserved for optional paper-reported studies.
- `src/pge_wildfire_risk/ablation/`
  Paper-reported ablation and auxiliary analysis workflows kept outside the core reproduction path.
- `src/pge_wildfire_risk/data_sources/`
  External context-layer pull scripts.
- `src/pge_wildfire_risk/utilities/`
  Daily/static feature alignment helpers.
- `src/pge_wildfire_risk/pipelines/`
  Core paper-facing build, train, and evaluate workflows.
- `src/pge_wildfire_risk/figures/`
  Figure, table, and map generation code.
- `src/pge_wildfire_risk/common/`
  Shared path and workspace helpers.
- `src/pge_wildfire_risk/graph_builder/`
  Lower-level graph-builder support modules.
- `src/pge_wildfire_risk/internal/`
  Implementation-support modules retained for compatibility with the released workflows.
- `tests/`
  Small real smoke tests for the public wrapper surface.
- `tools/`
  Wrapper dispatch helpers used by the public scripts.

## Public Reading Order

1. `README.md`
2. `scripts/`
3. `docs/paper_to_code_map.md`
4. `src/pge_wildfire_risk/pipelines/`
5. `src/pge_wildfire_risk/ablation/`
6. `src/pge_wildfire_risk/common/`
7. `src/pge_wildfire_risk/internal/`

## Output Layout

Generated outputs belong under `artifacts/`, which is created automatically by the wrappers. The important subdirectories are:

- `artifacts/feature_store/`
- `artifacts/graph_corpora/failure_benchmark/`
- `artifacts/graph_corpora/ignition_benchmark/`
- `artifacts/coarse_datasets/`
- `artifacts/workspaces/failure_regional/`
- `artifacts/workspaces/ignition_regional/`
- `artifacts/workspaces/failure_pipeline/`
- `artifacts/workspaces/ignition_pipeline/`
- `artifacts/analysis_output/`
