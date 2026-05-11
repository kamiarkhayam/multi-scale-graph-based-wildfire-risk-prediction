from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from repo_paths import artifacts_root


ARTIFACTS_ROOT = artifacts_root()

DEFAULT_TEMPORAL_PRECISION_V19_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_PRECISION_V19_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_local_v19"),
    )
)
DEFAULT_TEMPORAL_PRECISION_V19_V18_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_PRECISION_V19_V18_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_local_v18"),
    )
)
DEFAULT_V19_HORIZONS = (30, 14, 7, 3, 1)
DEFAULT_V19_SPECIALIST_HORIZONS = (3, 1)


@dataclass(frozen=True)
class TemporalPrecisionV19Layout:
    modeling_root: Path
    precision_tables_root: Path
    runs_root: Path
    slurm_logs_root: Path


def default_temporal_precision_v19_layout(root: Path | None = None) -> TemporalPrecisionV19Layout:
    modeling_root = Path(root or DEFAULT_TEMPORAL_PRECISION_V19_ROOT)
    return TemporalPrecisionV19Layout(
        modeling_root=modeling_root,
        precision_tables_root=modeling_root / "precision_tables",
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


def precision_table_dir(layout: TemporalPrecisionV19Layout, tag: str, horizon_days: int, kind: str) -> Path:
    return layout.precision_tables_root / tag / f"{horizon_dirname(horizon_days)}__precision_table_{kind}"


def precision_table_path(table_dir: Path) -> Path:
    return Path(table_dir) / "precision_table.npz"


def stage_run_dir(layout: TemporalPrecisionV19Layout, variant: str, stage_name: str, tag: str) -> Path:
    return layout.runs_root / "temporal_precision_v19" / variant / stage_name / tag


def stage_horizon_dir(run_dir: Path, horizon_days: int) -> Path:
    return Path(run_dir) / horizon_dirname(horizon_days)


def variant_description(variant: str) -> str:
    return {
        "v19a": "Short-horizon hard-negative CatBoost precision reranker on top of v18 candidate sets",
        "v19b": "Precision-biased short-horizon reranker with calibrated abstention on top of v18 candidate sets",
    }[variant]


def hard_negative_keep_limit(horizon_days: int) -> int:
    horizon = int(horizon_days)
    if horizon <= 1:
        return 80
    if horizon <= 3:
        return 96
    return 48


def abstention_floor(horizon_days: int) -> float:
    horizon = int(horizon_days)
    if horizon <= 1:
        return 0.10
    if horizon <= 3:
        return 0.20
    return 0.25
