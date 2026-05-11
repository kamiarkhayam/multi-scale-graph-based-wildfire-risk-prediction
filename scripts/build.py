from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from workflow_runner import artifacts_root, coarse_dir, dispatch_task_group  # noqa: E402


def _materialize_failure_defaults() -> list[tuple[str, str | None]]:
    return [
        ("--daily-root", str(artifacts_root() / "graph_corpora" / "failure_benchmark")),
        ("--coarse-dirs", f"k010={coarse_dir(10)}"),
        ("--coarse-dirs", f"k050={coarse_dir(50)}"),
        ("--coarse-dirs", f"k150={coarse_dir(150)}"),
        ("--modeling-root", str(artifacts_root() / "workspaces" / "failure_regional")),
    ]


def _materialize_ignition_defaults() -> list[tuple[str, str | None]]:
    return [
        ("--daily-root", str(artifacts_root() / "graph_corpora" / "ignition_benchmark")),
        ("--coarse-dirs", f"k010={coarse_dir(10)}"),
        ("--coarse-dirs", f"k050={coarse_dir(50)}"),
        ("--coarse-dirs", f"k150={coarse_dir(150)}"),
        ("--modeling-root", str(artifacts_root() / "workspaces" / "ignition_regional")),
    ]


TASKS = {
    "build-temporal-corpus": {
        "script": "pipelines/build_temporal_event_graph_corpus.py",
        "description": "Create the shared temporal event graph corpus.",
    },
    "build-failure-benchmark-corpus": {
        "script": "pipelines/build_failure_benchmark_corpus.py",
        "description": "Create daily-anchor failure benchmark graph snapshots.",
    },
    "build-ignition-benchmark-corpus": {
        "script": "pipelines/build_ignition_benchmark_corpus.py",
        "description": "Create daily-anchor ignition benchmark graph snapshots.",
    },
    "coarsen-failure": {
        "script": "pipelines/coarsen_failure_regions.py",
        "description": "Build line-aware coarse partitions for failure benchmarks.",
    },
    "coarsen-ignition": {
        "script": "pipelines/coarsen_ignition_regions.py",
        "description": "Build line-aware coarse partitions for ignition benchmarks.",
    },
    "materialize-failure-coarse-views": {
        "script": "pipelines/materialize_regional_screening_datasets.py",
        "description": "Materialize failure Stage A coarse datasets into the public failure workspace.",
        "defaults": _materialize_failure_defaults,
    },
    "materialize-ignition-coarse-views": {
        "script": "pipelines/materialize_regional_screening_datasets.py",
        "description": "Materialize ignition Stage A coarse datasets into the public ignition workspace.",
        "defaults": _materialize_ignition_defaults,
    },
    "build-network-static": {
        "script": "utilities/build_network_static.py",
        "description": "Build static graph-derived node features.",
    },
    "build-failure-daily": {
        "script": "utilities/build_failures_daily.py",
        "description": "Build daily-aligned failure labels and features.",
    },
    "build-ebird-daily": {
        "script": "utilities/build_ebird_daily.py",
        "description": "Convert weekly eBird inputs to daily feature views.",
    },
    "build-usdm-daily": {
        "script": "utilities/build_usdm_daily.py",
        "description": "Convert weekly USDM drought inputs to daily feature views.",
    },
    "build-failure-local-datasets": {
        "script": "pipelines/build_failure_local_refinement_datasets.py",
        "description": "Build failure Stage B predicted-fine local datasets.",
    },
    "build-ignition-local-tables": {
        "script": "pipelines/build_ignition_local_refinement_tables.py",
        "description": "Build ignition Stage B local K150 candidate tables.",
    },
}


if __name__ == "__main__":
    dispatch_task_group("Build", TASKS)
