"""Failure hourly-baseline workspace helpers for the public release."""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

from repo_paths import artifacts_root, scratch_root

ARTIFACTS_ROOT = artifacts_root()
SCRATCH_ROOT = Path(os.environ.get("PGE_SCRATCH_ROOT", str(scratch_root())))

DEFAULT_FAILURE_PUBLICATION_HOURLY_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_PUBLICATION_HOURLY_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_hourly"),
    )
)
DEFAULT_FAILURE_PUBLICATION_HOURLY_SOURCE_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_PUBLICATION_HOURLY_SOURCE_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_regional"),
    )
)
DEFAULT_FAILURE_PUBLICATION_HOURLY_DAILY_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_PUBLICATION_HOURLY_DAILY_ROOT",
        str(ARTIFACTS_ROOT / "graph_corpora" / "failure_benchmark"),
    )
)
DEFAULT_FAILURE_PUBLICATION_HOURLY_SIDECAR_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_PUBLICATION_HOURLY_SIDECAR_ROOT",
        str(ARTIFACTS_ROOT / "feature_store" / "hourly_failure_sidecars"),
    )
)
DEFAULT_FAILURE_PUBLICATION_HOURLY_HORIZONS = (30, 14, 7, 3, 1)
DEFAULT_FAILURE_PUBLICATION_HOURLY_K_VALUES = (10, 50)
DEFAULT_FAILURE_PUBLICATION_HOURLY_GRAPH_K10_MODEL = "mgnn"
DEFAULT_FAILURE_PUBLICATION_HOURLY_GRAPH_K50_MODEL = "mgnn"
DEFAULT_FAILURE_PUBLICATION_HOURLY_BASELINE_K10_MODEL = "balanced_rf"
DEFAULT_FAILURE_PUBLICATION_HOURLY_BASELINE_K50_MODEL = "balanced_rf"
DEFAULT_FAILURE_PUBLICATION_HOURLY_TOPK10 = 5
DEFAULT_FAILURE_PUBLICATION_HOURLY_TOPK50 = 8


class FailurePublicationHourlyPipelineLayout(NamedTuple):
    modeling_root: Path
    compare_workspace_root: Path
    stagea_original_root: Path
    stagea_augmented_root: Path
    eval_original_root: Path
    eval_augmented_root: Path
    summaries_root: Path
    generated_root: Path
    slurm_logs_root: Path


def default_failure_publication_hourly_pipeline_layout(
    root: Path | None = None,
) -> FailurePublicationHourlyPipelineLayout:
    modeling_root = Path(root or DEFAULT_FAILURE_PUBLICATION_HOURLY_ROOT)
    return FailurePublicationHourlyPipelineLayout(
        modeling_root=modeling_root,
        compare_workspace_root=modeling_root / "_compare_workspace",
        stagea_original_root=modeling_root / "stagea_original",
        stagea_augmented_root=modeling_root / "stagea_augmented",
        eval_original_root=modeling_root / "eval_original",
        eval_augmented_root=modeling_root / "eval_augmented",
        summaries_root=modeling_root / "summaries",
        generated_root=modeling_root / "_generated",
        slurm_logs_root=modeling_root / "slurm_logs",
    )


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def variant_stagea_root(
    layout: FailurePublicationHourlyPipelineLayout,
    variant: str,
) -> Path:
    normalized = str(variant).strip().lower()
    if normalized == "original":
        return layout.stagea_original_root
    if normalized == "augmented":
        return layout.stagea_augmented_root
    raise ValueError(f"Unsupported stage-A variant: {variant}")


def variant_eval_root(
    layout: FailurePublicationHourlyPipelineLayout,
    variant: str,
) -> Path:
    normalized = str(variant).strip().lower()
    if normalized == "original":
        return layout.eval_original_root
    if normalized == "augmented":
        return layout.eval_augmented_root
    raise ValueError(f"Unsupported eval variant: {variant}")


__all__ = [
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_BASELINE_K10_MODEL",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_BASELINE_K50_MODEL",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_DAILY_ROOT",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_GRAPH_K10_MODEL",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_GRAPH_K50_MODEL",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_HORIZONS",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_K_VALUES",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_ROOT",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_SIDECAR_ROOT",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_SOURCE_ROOT",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_TOPK10",
    "DEFAULT_FAILURE_PUBLICATION_HOURLY_TOPK50",
    "FailurePublicationHourlyPipelineLayout",
    "default_failure_publication_hourly_pipeline_layout",
    "ensure_dir",
    "variant_eval_root",
    "variant_stagea_root",
]
