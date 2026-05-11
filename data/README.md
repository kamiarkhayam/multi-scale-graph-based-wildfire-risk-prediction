This directory is intentionally empty in the public release.

The repository does not ship PG&E data, derived private feature tables, checkpoints, or generated outputs.

If you have authorized access, place proprietary inputs under `data/private/`. The paper-facing workflows expect private tables such as:

- `clean_structure.csv`
- `clean_span.csv`
- `Tx_ignitions_outage_clean.csv`

Those inputs are used by the graph-construction, labeling, and mapping code paths. Public users without access to those files can still inspect the full workflow, but they cannot rerun the reported experiments end to end.

All generated intermediates, models, figures, and analysis outputs should be written under `artifacts/`, not under `data/`.
