from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from workspace_utils import DATA_PROCESSING_ROOT, ensure_dir, timestamp_tag, write_json


DEFAULT_MODELING_V4_ROOT = Path(
    os.environ.get(
        "PGE_MODELING_V4_ROOT",
        str(DATA_PROCESSING_ROOT / "modeling_v4"),
    )
)


@dataclass(frozen=True)
class HierarchicalLayout:
    modeling_root: Path
    datasets_root: Path
    runs_root: Path
    suites_root: Path
    generated_root: Path


def default_hierarchical_layout(root: Path | None = None) -> HierarchicalLayout:
    modeling_root = Path(root or DEFAULT_MODELING_V4_ROOT)
    return HierarchicalLayout(
        modeling_root=modeling_root,
        datasets_root=modeling_root / "datasets",
        runs_root=modeling_root / "runs",
        suites_root=modeling_root / "suites",
        generated_root=modeling_root / "_generated",
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_event_timestamp(value: str | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(np.datetime64(text).astype("datetime64[ns]").astype(np.int64))
    except Exception:
        return None


def time_sorted_split(
    rows: list[dict],
    *,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    rng = np.random.default_rng(seed)
    indexed = list(enumerate(rows))
    with_ts = [(idx, row, parse_event_timestamp(row.get("failure_timestamp"))) for idx, row in indexed]
    valid = [(idx, row, ts) for idx, row, ts in with_ts if ts is not None]
    missing = [idx for idx, _, ts in with_ts if ts is None]

    if valid:
        valid.sort(key=lambda item: item[2])
        ordered = [idx for idx, _, _ in valid]
        if missing:
            rng.shuffle(missing)
            ordered.extend(missing)
    else:
        ordered = [idx for idx, _ in indexed]
        rng.shuffle(ordered)

    n_total = len(ordered)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    train_idx = ordered[:n_train]
    val_idx = ordered[n_train : n_train + n_val]
    test_idx = ordered[n_train + n_val :]
    return train_idx, val_idx, test_idx


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def prepare_run_dir(
    layout: HierarchicalLayout,
    suite_name: str,
    dataset_name: str,
    model_name: str,
    tag: str | None = None,
) -> Path:
    parts = [timestamp_tag(), model_name]
    if tag:
        parts.append(tag)
    run_dir = layout.runs_root / suite_name / dataset_name / "__".join(parts)
    ensure_dir(run_dir)
    return run_dir


def checkpoint_payload(
    *,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: object | None,
    best_metric: float,
    extra: dict | None = None,
) -> dict:
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_metric": float(best_metric),
    }
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if extra:
        payload.update(extra)
    return payload


def topk_hit(scores: torch.Tensor, target: int, k: int) -> float:
    k = min(int(k), int(scores.numel()))
    topk = scores.topk(k).indices
    return float((topk == int(target)).any().item())


def rank_of_target(scores: torch.Tensor, target: int) -> int:
    target_score = scores[int(target)]
    return int((scores > target_score).sum().item()) + 1


def maybe_write_manifest(path: Path, payload: dict) -> None:
    write_json(path, payload)
