"""Ignition hourly-baseline workspace helpers for the public release."""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

from ignition_common import ARTIFACTS_ROOT, DEFAULT_IGNITION_SOURCE_ROOT, SCRATCH_ROOT


USER_NAME = os.environ.get("USER", "user")

DEFAULT_IGNITION_PUBLICATION_HOURLY_BASE_ROOT = Path(
    os.environ.get(
        "PGE_IGNITION_PUBLICATION_HOURLY_BASE_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "ignition_hourly"),
    )
)
DEFAULT_IGNITION_PUBLICATION_HOURLY_SOURCE_ROOT = DEFAULT_IGNITION_SOURCE_ROOT
DEFAULT_IGNITION_PUBLICATION_HOURLY_DAILY_ROOT = Path(
    os.environ.get(
        "PGE_IGNITION_PUBLICATION_HOURLY_DAILY_ROOT",
        str(ARTIFACTS_ROOT / "graph_corpora" / "ignition_benchmark"),
    )
)
DEFAULT_IGNITION_PUBLICATION_HOURLY_HORIZONS = (30, 14, 7, 3)
DEFAULT_IGNITION_PUBLICATION_HOURLY_K_VALUES = (10, 50, 150)
DEFAULT_IGNITION_PUBLICATION_HOURLY_GRAPH_MODEL = "mgnn_hier"
DEFAULT_IGNITION_PUBLICATION_HOURLY_BASELINE_MODEL = "cnn"


class IgnitionPublicationHourlyPipelineLayout(NamedTuple):
    modeling_root: Path
    sidecars_root: Path
    compare_workspace_root: Path
    source_original_root: Path
    source_augmented_root: Path
    pipeline_original_root: Path
    pipeline_augmented_root: Path
    summaries_root: Path
    generated_root: Path
    slurm_logs_root: Path


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def default_ignition_publication_hourly_pipeline_layout(
    root: Path | None = None,
) -> IgnitionPublicationHourlyPipelineLayout:
    modeling_root = Path(root or DEFAULT_IGNITION_PUBLICATION_HOURLY_BASE_ROOT)
    return IgnitionPublicationHourlyPipelineLayout(
        modeling_root=modeling_root,
        sidecars_root=modeling_root / "hourly_sidecars",
        compare_workspace_root=modeling_root / "_compare_workspace",
        source_original_root=modeling_root / "source_original",
        source_augmented_root=modeling_root / "source_augmented",
        pipeline_original_root=modeling_root / "pipeline_original",
        pipeline_augmented_root=modeling_root / "pipeline_augmented",
        summaries_root=modeling_root / "summaries",
        generated_root=modeling_root / "_generated",
        slurm_logs_root=modeling_root / "slurm_logs",
    )


def variant_source_root(layout: IgnitionPublicationHourlyPipelineLayout, variant: str) -> Path:
    normalized = str(variant).strip().lower()
    if normalized == "original":
        return layout.source_original_root
    if normalized == "augmented":
        return layout.source_augmented_root
    raise ValueError(f"Unsupported source variant: {variant}")


def variant_pipeline_root(layout: IgnitionPublicationHourlyPipelineLayout, variant: str) -> Path:
    normalized = str(variant).strip().lower()
    if normalized == "original":
        return layout.pipeline_original_root
    if normalized == "augmented":
        return layout.pipeline_augmented_root
    raise ValueError(f"Unsupported pipeline variant: {variant}")


__all__ = [
    "DEFAULT_IGNITION_PUBLICATION_HOURLY_BASE_ROOT",
    "DEFAULT_IGNITION_PUBLICATION_HOURLY_BASELINE_MODEL",
    "DEFAULT_IGNITION_PUBLICATION_HOURLY_DAILY_ROOT",
    "DEFAULT_IGNITION_PUBLICATION_HOURLY_GRAPH_MODEL",
    "DEFAULT_IGNITION_PUBLICATION_HOURLY_HORIZONS",
    "DEFAULT_IGNITION_PUBLICATION_HOURLY_K_VALUES",
    "DEFAULT_IGNITION_PUBLICATION_HOURLY_SOURCE_ROOT",
    "IgnitionPublicationHourlyPipelineLayout",
    "default_ignition_publication_hourly_pipeline_layout",
    "ensure_dir",
    "variant_pipeline_root",
    "variant_source_root",
]
