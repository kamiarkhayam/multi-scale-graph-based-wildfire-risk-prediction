"""Ignition-pipeline path conventions for the public release."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from ignition_common import (
    ARTIFACTS_ROOT,
    DEFAULT_IGNITION_SOURCE_ROOT,
    SCRATCH_ROOT,
    ensure_dir,
    parse_horizon_csv,
)
from ignition_graph_multitask_v6_utils import DEFAULT_IGNITION_GRAPH_MULTITASK_V6_ROOT


DEFAULT_IGNITION_PUBLICATION_PIPELINE_ROOT = Path(
    os.environ.get(
        "PGE_IGNITION_PUBLICATION_PIPELINE_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "ignition_pipeline"),
    )
)
DEFAULT_IG_PUB_SOURCE_ROOT = DEFAULT_IGNITION_SOURCE_ROOT
DEFAULT_IG_PUB_V6_ROOT = DEFAULT_IGNITION_GRAPH_MULTITASK_V6_ROOT
DEFAULT_IG_PUB_HORIZONS = (30, 14, 7, 3)
DEFAULT_IG_PUB_GRAPH_MODEL = "mgnn_hier"
DEFAULT_IG_PUB_BASELINE_MODEL = "cnn"


@dataclass(frozen=True)
class IgnitionPublicationPipelineLayout:
    modeling_root: Path
    candidate_tables_root: Path
    runs_root: Path
    evals_root: Path
    summaries_root: Path
    slurm_logs_root: Path


def default_ignition_publication_pipeline_layout(
    root: Path | None = None,
) -> IgnitionPublicationPipelineLayout:
    modeling_root = Path(root or DEFAULT_IGNITION_PUBLICATION_PIPELINE_ROOT)
    return IgnitionPublicationPipelineLayout(
        modeling_root=modeling_root,
        candidate_tables_root=modeling_root / "candidate_tables",
        runs_root=modeling_root / "runs",
        evals_root=modeling_root / "evals",
        summaries_root=modeling_root / "summaries",
        slurm_logs_root=modeling_root / "slurm_logs",
    )


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False, default=str)


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def horizon_dirname(horizon_days: int) -> str:
    return f"horizon_{int(horizon_days):02d}d"


def pipeline_name_slug(pipeline_kind: str) -> str:
    pipeline_kind = str(pipeline_kind).strip().lower()
    if pipeline_kind not in {"graph", "baseline"}:
        raise ValueError(f"Unsupported pipeline kind: {pipeline_kind}")
    return pipeline_kind


def candidate_table_dir(
    layout: IgnitionPublicationPipelineLayout,
    *,
    tag: str,
    pipeline_kind: str,
    horizon_days: int,
    kind: str,
) -> Path:
    return (
        layout.candidate_tables_root
        / str(tag)
        / pipeline_name_slug(pipeline_kind)
        / f"{horizon_dirname(horizon_days)}__local_k150_{kind}"
    )


def candidate_table_path(table_dir: Path) -> Path:
    return Path(table_dir) / "local_k150_table.npz"


def stage_run_dir(
    layout: IgnitionPublicationPipelineLayout,
    *,
    stage_name: str,
    tag: str,
    pipeline_kind: str,
) -> Path:
    return layout.runs_root / str(stage_name) / pipeline_name_slug(pipeline_kind) / str(tag)


def stage_eval_dir(
    layout: IgnitionPublicationPipelineLayout,
    *,
    eval_stage_name: str,
    tag: str,
) -> Path:
    return layout.evals_root / str(eval_stage_name) / str(tag)


def stage_horizon_dir(run_dir: Path, horizon_days: int) -> Path:
    return Path(run_dir) / horizon_dirname(horizon_days)


def scorer_description(pipeline_kind: str, baseline_model: str, graph_model: str = DEFAULT_IG_PUB_GRAPH_MODEL) -> str:
    if pipeline_name_slug(pipeline_kind) == "graph":
        if str(graph_model).strip().lower() == "ig_v6":
            return (
                "Publication graph pipeline: Stage A uses ig_v6 K50 regional screening, "
                "and Stage B reranks K150 cells only inside shortlisted K50 parents."
            )
        return (
            "Publication graph pipeline: Stage A uses the frozen hierarchy-aware K50 graph screener "
            f"({graph_model}), and Stage B reranks K150 cells only inside shortlisted K50 parents."
        )
    return (
        "Publication baseline pipeline: Stage A uses the selected non-graph K50 screener "
        f"({baseline_model}), and Stage B reranks K150 cells only inside shortlisted K50 parents."
    )


def parent_shortlist_limit(horizon_days: int) -> int:
    horizon = int(horizon_days)
    if horizon <= 3:
        return 8
    if horizon <= 7:
        return 6
    if horizon <= 14:
        return 5
    return 4


def child_hard_keep_limit(horizon_days: int) -> int:
    horizon = int(horizon_days)
    if horizon <= 3:
        return 28
    if horizon <= 7:
        return 20
    if horizon <= 14:
        return 16
    return 12


def shortlist_rank_bucket(rank: int) -> float:
    if rank < 2:
        return 4.0
    if rank < 4:
        return 3.0
    if rank < 8:
        return 2.0
    return 1.0


__all__ = [
    "DEFAULT_IGNITION_PUBLICATION_PIPELINE_ROOT",
    "DEFAULT_IG_PUB_BASELINE_MODEL",
    "DEFAULT_IG_PUB_GRAPH_MODEL",
    "DEFAULT_IG_PUB_HORIZONS",
    "DEFAULT_IG_PUB_SOURCE_ROOT",
    "DEFAULT_IG_PUB_V6_ROOT",
    "IgnitionPublicationPipelineLayout",
    "candidate_table_dir",
    "candidate_table_path",
    "child_hard_keep_limit",
    "default_ignition_publication_pipeline_layout",
    "ensure_dir",
    "horizon_dirname",
    "load_json",
    "parent_shortlist_limit",
    "parse_horizon_csv",
    "pipeline_name_slug",
    "scorer_description",
    "shortlist_rank_bucket",
    "stage_eval_dir",
    "stage_horizon_dir",
    "stage_run_dir",
    "write_json",
]
