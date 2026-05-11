"""Failure-pipeline path conventions for the public release."""

import json
import os
import re
from pathlib import Path
from typing import NamedTuple, Optional

from repo_paths import artifacts_root, scratch_root
from temporal_teacher_v12_utils import DEFAULT_TEMPORAL_TEACHER_V12_SOURCE_ROOT


ARTIFACTS_ROOT = artifacts_root()
SCRATCH_ROOT = Path(os.environ.get("PGE_SCRATCH_ROOT", str(scratch_root())))

DEFAULT_FAILURE_PUBLICATION_PIPELINE_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_PUBLICATION_PIPELINE_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_pipeline"),
    )
)
DEFAULT_FAILURE_PUB_DAILY_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_PUB_DAILY_ROOT",
        str(ARTIFACTS_ROOT / "graph_corpora" / "failure_benchmark"),
    )
)
DEFAULT_FAILURE_PUB_SOURCE_ROOT = DEFAULT_TEMPORAL_TEACHER_V12_SOURCE_ROOT
DEFAULT_FAILURE_PUB_HORIZONS = (30, 14, 7, 3, 1)
DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL = "mgnn"
DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL = "mgnn"
DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL = "balanced_rf"
DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL = "balanced_rf"
DEFAULT_FAILURE_PUB_STAGEB_V18_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_PUB_STAGEB_V18_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_local_v18"),
    )
)
DEFAULT_FAILURE_PUB_STAGEB_V18_TAG = os.environ.get(
    "PGE_FAILURE_PUB_STAGEB_V18_TAG",
    "full_20260323_r1",
)
DEFAULT_FAILURE_PUB_STAGEB_V19_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_PUB_STAGEB_V19_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_local_v19"),
    )
)
DEFAULT_FAILURE_PUB_STAGEB_V19_TAG = os.environ.get(
    "PGE_FAILURE_PUB_STAGEB_V19_TAG",
    "full_20260324_r1",
)
DEFAULT_FAILURE_PUB_STAGEB_V19_VARIANT = os.environ.get(
    "PGE_FAILURE_PUB_STAGEB_V19_VARIANT",
    "v19a",
)


class FailurePublicationPipelineLayout(NamedTuple):
    modeling_root: Path
    predicted_fine_root: Path
    runs_root: Path
    evals_root: Path
    summaries_root: Path
    slurm_logs_root: Path


def default_failure_publication_pipeline_layout(
    root: Optional[Path] = None,
) -> FailurePublicationPipelineLayout:
    modeling_root = Path(root or DEFAULT_FAILURE_PUBLICATION_PIPELINE_ROOT)
    return FailurePublicationPipelineLayout(
        modeling_root=modeling_root,
        predicted_fine_root=modeling_root / "predicted_fine_datasets",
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


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def parse_horizon_csv(text: str | None) -> list[int]:
    if not text:
        return list(DEFAULT_FAILURE_PUB_HORIZONS)
    chunks = [part.strip() for part in re.split(r"[\s,|:;]+", str(text)) if part.strip()]
    return [int(part) for part in chunks]


def horizon_dirname(horizon_days: int) -> str:
    return f"horizon_{int(horizon_days):02d}d"


def pipeline_name_slug(pipeline_kind: str) -> str:
    pipeline_kind = str(pipeline_kind).strip().lower()
    if pipeline_kind not in {"graph", "baseline"}:
        raise ValueError(f"Unsupported pipeline kind: {pipeline_kind}")
    return pipeline_kind


def predicted_fine_dir(
    layout: FailurePublicationPipelineLayout,
    *,
    tag: str,
    pipeline_kind: str,
    horizon_days: int,
) -> Path:
    return (
        layout.predicted_fine_root
        / str(tag)
        / pipeline_name_slug(pipeline_kind)
        / f"{horizon_dirname(horizon_days)}__k050_predicted_fine"
    )


def stage_run_dir(
    layout: FailurePublicationPipelineLayout,
    *,
    stage_name: str,
    tag: str,
    pipeline_kind: str,
) -> Path:
    return layout.runs_root / str(stage_name) / pipeline_name_slug(pipeline_kind) / str(tag)


def stage_eval_dir(
    layout: FailurePublicationPipelineLayout,
    *,
    eval_stage_name: str,
    tag: str,
) -> Path:
    return layout.evals_root / str(eval_stage_name) / str(tag)


def stage_horizon_dir(run_dir: Path, horizon_days: int) -> Path:
    return Path(run_dir) / horizon_dirname(horizon_days)


def graph_stage_description(k10_model: str, k50_model: str) -> str:
    return (
        "Publication graph pipeline: Stage A uses frozen coarse graph screeners "
        f"(K10={k10_model}, K50={k50_model}) to shortlist candidate K50 parents, "
        "and Stage B applies the proven CatBoost node-localization branch only inside the shortlisted K50 regions."
    )


def baseline_stage_description(k10_model: str, k50_model: str) -> str:
    return (
        "Publication baseline pipeline: Stage A uses frozen non-graph coarse screeners "
        f"(K10={k10_model}, K50={k50_model}) to shortlist candidate K50 parents, "
        "and Stage B applies the same frozen node-localization branch inside the shortlisted K50 regions."
    )


__all__ = [
    "DEFAULT_FAILURE_PUBLICATION_PIPELINE_ROOT",
    "DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL",
    "DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL",
    "DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL",
    "DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL",
    "DEFAULT_FAILURE_PUB_HORIZONS",
    "DEFAULT_FAILURE_PUB_SOURCE_ROOT",
    "DEFAULT_FAILURE_PUB_STAGEB_V18_ROOT",
    "DEFAULT_FAILURE_PUB_STAGEB_V18_TAG",
    "DEFAULT_FAILURE_PUB_STAGEB_V19_ROOT",
    "DEFAULT_FAILURE_PUB_STAGEB_V19_TAG",
    "DEFAULT_FAILURE_PUB_STAGEB_V19_VARIANT",
    "FailurePublicationPipelineLayout",
    "baseline_stage_description",
    "default_failure_publication_pipeline_layout",
    "ensure_dir",
    "graph_stage_description",
    "horizon_dirname",
    "load_json",
    "parse_horizon_csv",
    "pipeline_name_slug",
    "predicted_fine_dir",
    "stage_eval_dir",
    "stage_horizon_dir",
    "stage_run_dir",
    "write_json",
]
