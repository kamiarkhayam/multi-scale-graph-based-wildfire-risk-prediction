"""Shared ignition benchmark helpers used across the public release."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Iterable

from repo_paths import artifacts_root, scratch_root

ARTIFACTS_ROOT = artifacts_root()
SCRATCH_ROOT = Path(os.environ.get("PGE_SCRATCH_ROOT", str(scratch_root())))
DATA_PROCESSING_ROOT = Path(__file__).resolve().parent

DEFAULT_IGNITION_SOURCE_ROOT = Path(
    os.environ.get(
        "PGE_IGNITION_SOURCE_V10_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "ignition_regional"),
    )
)
DEFAULT_IGNITION_RESTRICTED_ROOT = Path(
    os.environ.get(
        "PGE_IGNITION_RESTRICTED_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "ignition_restricted"),
    )
)
DEFAULT_IGNITION_GRAPH_RECALL_V3_ROOT = Path(
    os.environ.get(
        "PGE_IGNITION_GRAPH_RECALL_V3_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "ignition_graph_recall"),
    )
)
DEFAULT_IGNITION_ENSEMBLE_V4_ROOT = Path(
    os.environ.get(
        "PGE_IGNITION_ENSEMBLE_V4_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "ignition_graph_ensemble"),
    )
)

DEFAULT_IGNITION_HORIZONS = (7, 14, 30)
DEFAULT_IGNITION_K_VALUES = (10, 50)
DEFAULT_IGNITION_BASE_MODELS = ("catboost", "xgboost", "ngboost", "balanced_rf", "mgnn")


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


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str))
            handle.write("\n")


def load_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _split_int_tokens(text: str) -> list[str]:
    return [chunk.strip() for chunk in re.split(r"[\s,|:;]+", str(text)) if chunk.strip()]


def parse_horizon_csv(text: str | None) -> list[int]:
    if not text:
        return list(DEFAULT_IGNITION_HORIZONS)
    return [int(chunk) for chunk in _split_int_tokens(text)]


def parse_k_csv(text: str | None) -> list[int]:
    if not text:
        return list(DEFAULT_IGNITION_K_VALUES)
    return [int(chunk) for chunk in _split_int_tokens(text)]


def parse_model_csv(text: str | None) -> list[str]:
    if not text:
        return list(DEFAULT_IGNITION_BASE_MODELS)
    return [chunk.strip() for chunk in _split_int_tokens(text)]


def horizon_dirname(horizon_days: int) -> str:
    return f"horizon_{int(horizon_days):02d}d"


def horizon_tag(horizon_days: int) -> str:
    return f"h{int(horizon_days):02d}d"


def coarse_key(k_value: int) -> str:
    return f"k{int(k_value):03d}"


def coarse_dataset_dir(source_root: Path, horizon_days: int, k_value: int) -> Path:
    return Path(source_root) / "coarse_datasets" / horizon_dirname(horizon_days) / f"coarse_{coarse_key(k_value)}"


def coarse_runs_dir(source_root: Path, horizon_days: int, k_value: int) -> Path:
    return (
        Path(source_root)
        / "runs"
        / "temporal_benchmark_v10"
        / horizon_dirname(horizon_days)
        / f"coarse_{coarse_key(k_value)}"
    )


def _metric_from_summary(summary: dict, section: str, metric_name: str) -> float:
    metrics = summary.get(section) or {}
    value = metrics.get(metric_name)
    if value is None:
        return -float("inf")
    try:
        value = float(value)
    except Exception:
        return -float("inf")
    return value if not math.isnan(value) else -float("inf")


def select_best_run(
    runs_dir: Path,
    *,
    model_kind: str,
    selection_metric: str = "recall@5",
) -> dict | None:
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return None

    best_payload: dict | None = None
    best_score = -float("inf")
    for metrics_path in runs_dir.glob("*/metrics_summary.json"):
        try:
            summary = load_json(metrics_path)
        except Exception:
            continue
        if str(summary.get("model_kind")) != str(model_kind):
            continue
        score = _metric_from_summary(summary, "val_metrics", selection_metric)
        if score == -float("inf"):
            score = _metric_from_summary(summary, "test_metrics", selection_metric)
        if score > best_score:
            best_score = score
            best_payload = {
                "run_dir": str(metrics_path.parent),
                "metrics_path": str(metrics_path),
                "model_kind": str(model_kind),
                "selection_metric": str(selection_metric),
                "selection_score": float(score),
                "summary": summary,
            }
    return best_payload
