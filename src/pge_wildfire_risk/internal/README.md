This package contains inherited implementation-support modules that are still required by the released paper workflows.

Public users should treat `internal/` as compatibility glue, not as the starting point for understanding the repository.

Recommended reading order:

1. `scripts/`
   Public task wrappers and command names.
2. `src/pge_wildfire_risk/pipelines/`
   Paper-aligned build, train, evaluate, and analysis workflows.
3. `src/pge_wildfire_risk/common/`
   Shared path and workspace helpers.
4. `src/pge_wildfire_risk/internal/`
   Lower-level support modules retained because the published workflows still depend on them.

Main families that remain here:

- graph-builder inheritance and benchmark helpers,
- Stage A coarse screener model implementations,
- Stage B local-refinement model helpers,
- hierarchical and adapter utilities shared by the retained workflows.
