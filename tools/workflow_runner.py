"""Shared wrapper utilities for the public release command surface."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = ROOT / "src" / "pge_wildfire_risk"
SCRIPT_SEARCH_ROOTS = [
    CODE_ROOT,
    CODE_ROOT / "ablation",
    CODE_ROOT / "common",
    CODE_ROOT / "data_sources",
    CODE_ROOT / "figures",
    CODE_ROOT / "graph_builder",
    CODE_ROOT / "internal",
    CODE_ROOT / "pipelines",
    CODE_ROOT / "utilities",
]


def repo_root() -> Path:
    return ROOT


def private_data_root() -> Path:
    path = Path(os.environ.get("PGE_PUBLIC_DATA_ROOT", ROOT / "data" / "private")).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifacts_root() -> Path:
    path = Path(os.environ.get("PGE_PUBLIC_ARTIFACT_ROOT", ROOT / "artifacts")).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def analysis_root() -> Path:
    path = artifacts_root() / "analysis_output"
    path.mkdir(parents=True, exist_ok=True)
    return path


def workspace_root(name: str) -> Path:
    path = artifacts_root() / "workspaces" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def coarse_dir(k_value: int) -> Path:
    path = artifacts_root() / "coarse_datasets" / f"coarse_line_etl_k{int(k_value):03d}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_repo_layout() -> None:
    private_data_root()
    analysis_root()
    (artifacts_root() / "feature_store").mkdir(parents=True, exist_ok=True)
    (artifacts_root() / "graph_corpora" / "temporal").mkdir(parents=True, exist_ok=True)
    (artifacts_root() / "graph_corpora" / "failure_benchmark").mkdir(parents=True, exist_ok=True)
    (artifacts_root() / "graph_corpora" / "ignition_benchmark").mkdir(parents=True, exist_ok=True)
    for k_value in (10, 50, 150):
        coarse_dir(k_value)
    for name in (
        "failure_regional",
        "ignition_regional",
        "failure_pipeline",
        "ignition_pipeline",
        "failure_hourly",
        "failure_feature_engineering",
        "failure_feature_profiles",
        "failure_local",
        "failure_local_v14_legacy",
        "failure_local_v18",
        "failure_local_v19",
        "ignition_hourly",
        "ignition_graph_hierarchy",
        "ignition_graph_recall",
        "ignition_graph_ensemble",
        "ignition_restricted",
        "ignition_rank_v14_legacy",
        "ignition_rank_v17_legacy",
    ):
        workspace_root(name)


def default_env() -> dict[str, str]:
    ensure_repo_layout()
    env = os.environ.copy()
    feature_root = artifacts_root() / "feature_store"
    graph_root = artifacts_root() / "graph_corpora"

    env.update(
        {
            "PGE_PUBLIC_DATA_ROOT": str(private_data_root()),
            "PGE_PUBLIC_ARTIFACT_ROOT": str(artifacts_root()),
            "PGE_DATA_DIR": str(private_data_root()),
            "PGE_DATA_PROCESSING_ROOT": str(artifacts_root()),
            "PGE_FEATURE_ROOT": str(feature_root),
            "PGE_SCRATCH_ROOT": str(artifacts_root() / "scratch"),
            "PGE_COARSE_DIR_K010": str(coarse_dir(10)),
            "PGE_COARSE_DIR_K050": str(coarse_dir(50)),
            "PGE_COARSE_DIR_K150": str(coarse_dir(150)),
            "PGE_V4_TEMPORAL_OUTPUT_ROOT": str(graph_root / "temporal"),
            "PGE_V5_DAILY_OUTPUT_ROOT": str(graph_root / "failure_benchmark"),
            "PGE_IGNITION_DAILY_OUTPUT_ROOT": str(graph_root / "ignition_benchmark"),
            "PGE_FAILURE_PUB_DAILY_ROOT": str(graph_root / "failure_benchmark"),
            "PGE_FAILURE_PUBLICATION_PIPELINE_ROOT": str(workspace_root("failure_pipeline")),
            "PGE_PUBLICATION_PIPELINE_FINAL_ROOT": str(analysis_root() / "publication_pipeline_final"),
            "PGE_FAILURE_PUBLICATION_HOURLY_ROOT": str(workspace_root("failure_hourly")),
            "PGE_FAILURE_PUBLICATION_FEATURE_ENGINEERED_ROOT": str(workspace_root("failure_feature_engineering")),
            "PGE_FAILURE_FEATURE_PROFILE_OUT_ROOT": str(workspace_root("failure_feature_profiles") / "coarse_datasets"),
            "PGE_TEMPORAL_TEACHER_V12_ROOT": str(workspace_root("failure_local")),
            "PGE_TEMPORAL_TEACHER_V12_SOURCE_ROOT": str(workspace_root("failure_regional")),
            "PGE_TEMPORAL_SHORTGROUP_V18_ROOT": str(workspace_root("failure_local_v18")),
            "PGE_TEMPORAL_SHORTGROUP_V18_V10_ROOT": str(workspace_root("failure_regional")),
            "PGE_TEMPORAL_SHORTGROUP_V18_V12_ROOT": str(workspace_root("failure_local")),
            "PGE_TEMPORAL_SHORTGROUP_V18_V14_ROOT": str(workspace_root("failure_local_v14_legacy")),
            "PGE_TEMPORAL_PRECISION_V19_ROOT": str(workspace_root("failure_local_v19")),
            "PGE_TEMPORAL_PRECISION_V19_V18_ROOT": str(workspace_root("failure_local_v18")),
            "PGE_IGNITION_SOURCE_V10_ROOT": str(workspace_root("ignition_regional")),
            "PGE_IGNITION_RESTRICTED_ROOT": str(workspace_root("ignition_restricted")),
            "PGE_IGNITION_GRAPH_RECALL_V3_ROOT": str(workspace_root("ignition_graph_recall")),
            "PGE_IGNITION_ENSEMBLE_V4_ROOT": str(workspace_root("ignition_graph_ensemble")),
            "PGE_IGNITION_GRAPH_MULTITASK_V6_ROOT": str(workspace_root("ignition_graph_hierarchy")),
            "PGE_IGNITION_PUBLICATION_PIPELINE_ROOT": str(workspace_root("ignition_pipeline")),
            "PGE_IGNITION_PUBLICATION_HOURLY_BASE_ROOT": str(workspace_root("ignition_hourly")),
            "PGE_TEMPORAL_RANK_V17_ROOT": str(workspace_root("ignition_rank_v17_legacy")),
            "PGE_TEMPORAL_RANK_V17_V14_ROOT": str(workspace_root("ignition_rank_v14_legacy")),
        }
    )

    python_paths = [str(path) for path in SCRIPT_SEARCH_ROOTS]
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        python_paths.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    return env


def _flag_present(argv: list[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(part == flag or part.startswith(prefix) for part in argv)


def build_argv(defaults: list[tuple[str, str | None]], user_argv: list[str]) -> list[str]:
    combined = list(user_argv)
    for flag, value in defaults:
        if _flag_present(combined, flag):
            continue
        combined.append(flag)
        if value is not None:
            combined.append(value)
    return combined


def run_release_script(script_relpath: str, user_argv: list[str]) -> None:
    script_path = CODE_ROOT / script_relpath
    if not script_path.exists():
        raise FileNotFoundError(f"Release script not found: {script_path}")
    subprocess.run(
        [sys.executable, str(script_path), *user_argv],
        cwd=ROOT,
        env=default_env(),
        check=True,
    )


def _print_group_help(group_name: str, tasks: dict[str, dict]) -> None:
    print(f"{group_name} tasks")
    print("")
    print("Usage:")
    print(f"  python scripts/{group_name.lower()}.py <task> [task arguments]")
    print("")
    print("Tasks:")
    for task_name in sorted(tasks):
        description = tasks[task_name].get("description", "")
        print(f"  {task_name:<36} {description}")


def dispatch_task_group(group_name: str, tasks: dict[str, dict]) -> None:
    if len(sys.argv) == 1 or sys.argv[1] in {"-h", "--help", "help"}:
        _print_group_help(group_name, tasks)
        return

    task_name = sys.argv[1]
    task_spec = tasks.get(task_name)
    if task_spec is None:
        available = ", ".join(sorted(tasks))
        raise SystemExit(f"Unknown {group_name.lower()} task '{task_name}'. Available tasks: {available}")

    defaults = task_spec.get("defaults", [])
    if callable(defaults):
        defaults = defaults()
    user_argv = build_argv(defaults, sys.argv[2:])
    run_release_script(task_spec["script"], user_argv)


__all__ = [
    "analysis_root",
    "artifacts_root",
    "coarse_dir",
    "default_env",
    "dispatch_task_group",
    "private_data_root",
    "repo_root",
    "workspace_root",
]
