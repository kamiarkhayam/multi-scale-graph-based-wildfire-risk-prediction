from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from repo_paths import artifacts_root


ARTIFACTS_ROOT = artifacts_root()

DEFAULT_TEMPORAL_SHORTGROUP_V18_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_SHORTGROUP_V18_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_local_v18"),
    )
)
DEFAULT_TEMPORAL_SHORTGROUP_V18_V10_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_SHORTGROUP_V18_V10_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_regional"),
    )
)
DEFAULT_TEMPORAL_SHORTGROUP_V18_V12_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_SHORTGROUP_V18_V12_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_local"),
    )
)
DEFAULT_TEMPORAL_SHORTGROUP_V18_V14_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_SHORTGROUP_V18_V14_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_local_v14_legacy"),
    )
)
DEFAULT_V18_HORIZONS = (30, 14, 7, 3, 1)
DEFAULT_V18_SPECIALIST_HORIZONS = (3, 1)


@dataclass(frozen=True)
class TemporalShortGroupV18Layout:
    modeling_root: Path
    shared_root: Path
    group_datasets_root: Path
    node_datasets_root: Path
    candidate_tables_root: Path
    runs_root: Path
    slurm_logs_root: Path


def default_temporal_shortgroup_v18_layout(root: Path | None = None) -> TemporalShortGroupV18Layout:
    modeling_root = Path(root or DEFAULT_TEMPORAL_SHORTGROUP_V18_ROOT)
    return TemporalShortGroupV18Layout(
        modeling_root=modeling_root,
        shared_root=modeling_root / "shared",
        group_datasets_root=modeling_root / "group_datasets",
        node_datasets_root=modeling_root / "node_datasets",
        candidate_tables_root=modeling_root / "candidate_tables",
        runs_root=modeling_root / "runs",
        slurm_logs_root=modeling_root / "slurm_logs",
    )


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False, default=str)


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_horizon_csv(text: str) -> list[int]:
    chunks = [part.strip() for part in str(text).replace("|", ",").replace(";", ",").split(",")]
    return [int(part) for part in chunks if part]


def horizon_dirname(horizon_days: int) -> str:
    return f"horizon_{int(horizon_days):02d}d"


def specialist_budget(horizon_days: int) -> dict[str, int]:
    horizon = int(horizon_days)
    if horizon <= 1:
        return {"top_groups": 8, "fallback_nodes": 256}
    if horizon <= 3:
        return {"top_groups": 6, "fallback_nodes": 192}
    return {"top_groups": 3, "fallback_nodes": 64}


def group_dataset_dir(layout: TemporalShortGroupV18Layout, tag: str, horizon_days: int, kind: str) -> Path:
    return layout.group_datasets_root / tag / f"{horizon_dirname(horizon_days)}__linegroup_{kind}"


def node_dataset_dir(layout: TemporalShortGroupV18Layout, tag: str, horizon_days: int, kind: str) -> Path:
    return layout.node_datasets_root / tag / f"{horizon_dirname(horizon_days)}__softpool_node_{kind}"


def candidate_table_dir(layout: TemporalShortGroupV18Layout, tag: str, horizon_days: int, kind: str) -> Path:
    return layout.candidate_tables_root / tag / f"{horizon_dirname(horizon_days)}__candidate_table_{kind}"


def node_table_path(table_dir: Path) -> Path:
    return Path(table_dir) / "node_table.npz"


def group_table_path(table_dir: Path) -> Path:
    return Path(table_dir) / "group_table.npz"


def stage_run_dir(layout: TemporalShortGroupV18Layout, stage_name: str, tag: str) -> Path:
    return layout.runs_root / "temporal_shortgroup_v18" / stage_name / tag


def stage_horizon_dir(run_dir: Path, horizon_days: int) -> Path:
    return Path(run_dir) / horizon_dirname(horizon_days)


def stage_checkpoint_path(run_dir: Path, horizon_days: int) -> Path:
    return stage_horizon_dir(run_dir, horizon_days) / "model_checkpoint.pt"


def scorer_description() -> str:
    return "Short-horizon group specialist + CatBoost binary scorer on mixed v14/v18 candidate tables"
