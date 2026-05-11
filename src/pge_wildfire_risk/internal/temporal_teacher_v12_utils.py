from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from repo_paths import artifacts_root


ARTIFACTS_ROOT = artifacts_root()

DEFAULT_TEMPORAL_TEACHER_V12_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_TEACHER_V12_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_local"),
    )
)

DEFAULT_TEMPORAL_TEACHER_V12_SOURCE_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_TEACHER_V12_SOURCE_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_regional"),
    )
)

DEFAULT_TEACHER_HORIZONS = (30, 14, 7, 3, 1)


@dataclass(frozen=True)
class TemporalTeacherV12Layout:
    modeling_root: Path
    runs_root: Path
    fine_datasets_root: Path
    evals_root: Path
    slurm_logs_root: Path


def default_temporal_teacher_v12_layout(root: Path | None = None) -> TemporalTeacherV12Layout:
    modeling_root = Path(root or DEFAULT_TEMPORAL_TEACHER_V12_ROOT)
    return TemporalTeacherV12Layout(
        modeling_root=modeling_root,
        runs_root=modeling_root / "runs",
        fine_datasets_root=modeling_root / "fine_datasets",
        evals_root=modeling_root / "evals",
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


def parse_horizon_csv(text: str) -> list[int]:
    chunks = [part.strip() for part in str(text).replace("|", ",").replace(";", ",").split(",")]
    return [int(part) for part in chunks if part]


def horizon_dirname(horizon_days: int) -> str:
    return f"horizon_{int(horizon_days):02d}d"


def coarse_dirname(k_value: int) -> str:
    return f"coarse_k{int(k_value):03d}"


def stage_run_dir(layout: TemporalTeacherV12Layout, stage_name: str, tag: str) -> Path:
    return layout.runs_root / "temporal_teacher_v12" / stage_name / tag


def stage_horizon_dir(run_dir: Path, horizon_days: int) -> Path:
    return Path(run_dir) / horizon_dirname(horizon_days)


def stage_checkpoint_path(run_dir: Path, horizon_days: int) -> Path:
    return stage_horizon_dir(run_dir, horizon_days) / "model_checkpoint.pt"


def source_coarse_dataset_dir(source_root: Path, horizon_days: int, k_value: int) -> Path:
    return Path(source_root) / "coarse_datasets" / horizon_dirname(horizon_days) / coarse_dirname(k_value)


def source_oracle_fine_dataset_dir(source_root: Path, horizon_days: int) -> Path:
    return Path(source_root) / "fine_datasets" / f"{horizon_dirname(horizon_days)}__k050_oracle_fine"


def predicted_fine_dataset_dir(layout: TemporalTeacherV12Layout, tag: str, horizon_days: int) -> Path:
    return layout.fine_datasets_root / tag / f"{horizon_dirname(horizon_days)}__k050_predicted_fine"


def teacher_mix_rate(
    epoch: int,
    total_epochs: int,
    *,
    warmup_epochs: int,
    max_predicted_rate: float,
) -> float:
    if total_epochs <= 0:
        return 0.0
    if epoch <= warmup_epochs:
        return 0.0
    if total_epochs <= warmup_epochs:
        return float(max_predicted_rate)
    progress = float(epoch - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
    progress = min(max(progress, 0.0), 1.0)
    return float(max_predicted_rate) * progress
