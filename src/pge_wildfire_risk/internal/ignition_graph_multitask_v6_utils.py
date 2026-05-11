from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ignition_common import (
    ARTIFACTS_ROOT,
    DEFAULT_IGNITION_SOURCE_ROOT,
    coarse_key,
    ensure_dir,
    horizon_dirname,
    load_json,
    parse_horizon_csv,
    parse_k_csv,
    write_json,
)


@dataclass(frozen=True)
class IgnitionGraphMultitaskV6Layout:
    modeling_root: Path
    runs_root: Path
    evals_root: Path
    generated_root: Path
    slurm_logs_root: Path


DEFAULT_IGNITION_GRAPH_MULTITASK_V6_ROOT = Path(
    os.environ.get(
        "PGE_IGNITION_GRAPH_MULTITASK_V6_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "ignition_graph_hierarchy"),
    )
)


def default_ignition_graph_multitask_v6_layout(root: Path | None = None) -> IgnitionGraphMultitaskV6Layout:
    modeling_root = Path(root or DEFAULT_IGNITION_GRAPH_MULTITASK_V6_ROOT)
    return IgnitionGraphMultitaskV6Layout(
        modeling_root=modeling_root,
        runs_root=modeling_root / "runs",
        evals_root=modeling_root / "evals",
        generated_root=modeling_root / "_generated",
        slurm_logs_root=modeling_root / "slurm_logs",
    )


def stage_run_dir(
    layout: IgnitionGraphMultitaskV6Layout,
    *,
    stage_name: str,
    tag: str,
    horizon_days: int,
    k_value: int,
) -> Path:
    return (
        layout.runs_root
        / stage_name
        / horizon_dirname(horizon_days)
        / f"coarse_{coarse_key(k_value)}"
        / tag
)


DEFAULT_IG_V6_HORIZONS = (30, 14, 7, 3)
DEFAULT_IG_V6_K_VALUES = (10, 50)
DEFAULT_IG_V6_SOURCE_ROOT = DEFAULT_IGNITION_SOURCE_ROOT


__all__ = [
    "DEFAULT_IG_V6_HORIZONS",
    "DEFAULT_IG_V6_K_VALUES",
    "DEFAULT_IG_V6_SOURCE_ROOT",
    "DEFAULT_IGNITION_GRAPH_MULTITASK_V6_ROOT",
    "IgnitionGraphMultitaskV6Layout",
    "coarse_key",
    "default_ignition_graph_multitask_v6_layout",
    "ensure_dir",
    "horizon_dirname",
    "load_json",
    "parse_horizon_csv",
    "parse_k_csv",
    "stage_run_dir",
    "write_json",
]
