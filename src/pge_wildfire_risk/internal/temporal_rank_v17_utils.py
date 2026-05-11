from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, ndcg_score, precision_recall_curve, roc_auc_score

from repo_paths import artifacts_root


ARTIFACTS_ROOT = artifacts_root()

DEFAULT_TEMPORAL_RANK_V17_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_RANK_V17_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "ignition_rank_v17_legacy"),
    )
)
DEFAULT_TEMPORAL_RANK_V17_V14_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_RANK_V17_V14_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "ignition_rank_v14_legacy"),
    )
)
DEFAULT_V17_HORIZONS = (30, 14, 7, 3, 1)


@dataclass(frozen=True)
class TemporalRankV17Layout:
    modeling_root: Path
    shared_root: Path
    candidate_tables_root: Path
    runs_root: Path
    slurm_logs_root: Path


def default_temporal_rank_v17_layout(root: Path | None = None) -> TemporalRankV17Layout:
    modeling_root = Path(root or DEFAULT_TEMPORAL_RANK_V17_ROOT)
    return TemporalRankV17Layout(
        modeling_root=modeling_root,
        shared_root=modeling_root / "shared",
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


def candidate_table_dir(layout: TemporalRankV17Layout, tag: str, horizon_days: int, kind: str) -> Path:
    return layout.candidate_tables_root / tag / f"{horizon_dirname(horizon_days)}__candidate_table_{kind}"


def node_table_path(table_dir: Path) -> Path:
    return Path(table_dir) / "node_table.npz"


def group_table_path(table_dir: Path) -> Path:
    return Path(table_dir) / "group_table.npz"


def stage_run_dir(layout: TemporalRankV17Layout, variant: str, stage_name: str, tag: str) -> Path:
    return layout.runs_root / "temporal_rank_v17" / variant / stage_name / tag


def stage_horizon_dir(run_dir: Path, horizon_days: int) -> Path:
    return Path(run_dir) / horizon_dirname(horizon_days)


def subset_rows_with_split_manifest(event_index: list[dict], split_manifest: dict, max_events: int | None) -> tuple[list[dict], dict]:
    dataset_size = len(event_index)
    train_idx = [int(idx) for idx in split_manifest["train_indices"] if int(idx) < dataset_size]
    val_idx = [int(idx) for idx in split_manifest["val_indices"] if int(idx) < dataset_size]
    test_idx = [int(idx) for idx in split_manifest["test_indices"] if int(idx) < dataset_size]
    if max_events is not None:
        per_split_limit = max(1, int(max_events))
        train_idx = train_idx[: min(per_split_limit, len(train_idx))]
        val_idx = val_idx[: min(per_split_limit, len(val_idx))]
        test_idx = test_idx[: min(per_split_limit, len(test_idx))]

    selected_indices = train_idx + val_idx + test_idx
    new_index_by_old = {old_idx: new_idx for new_idx, old_idx in enumerate(selected_indices)}
    rows = []
    for idx in selected_indices:
        row = dict(event_index[idx])
        row["source_dataset_index"] = int(idx)
        rows.append(row)
    new_split = {
        "seed": int(split_manifest.get("seed", 42)),
        "train_indices": [new_index_by_old[idx] for idx in train_idx],
        "val_indices": [new_index_by_old[idx] for idx in val_idx],
        "test_indices": [new_index_by_old[idx] for idx in test_idx],
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": len(test_idx),
    }
    return rows, new_split


def split_code_array(num_rows: int, split_manifest: dict) -> np.ndarray:
    out = np.full(int(num_rows), -1, dtype=np.int8)
    out[np.asarray(split_manifest["train_indices"], dtype=np.int64)] = 0
    out[np.asarray(split_manifest["val_indices"], dtype=np.int64)] = 1
    out[np.asarray(split_manifest["test_indices"], dtype=np.int64)] = 2
    return out


def load_table_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def build_query_ids(event_ids: np.ndarray, source_codes: np.ndarray) -> np.ndarray:
    return event_ids.astype(np.int64) * 2 + source_codes.astype(np.int64)


def fit_threshold_by_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return 0.5
    f1 = 2.0 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    best_idx = int(np.nanargmax(np.nan_to_num(f1, nan=-1.0)))
    return float(thresholds[best_idx])


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    preds = scores >= float(threshold)
    tp = float(np.sum((preds == 1) & (y_true == 1)))
    fp = float(np.sum((preds == 1) & (y_true == 0)))
    fn = float(np.sum((preds == 0) & (y_true == 1)))
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    try:
        roc_auc = float(roc_auc_score(y_true, scores)) if np.unique(y_true).size > 1 else 0.0
    except ValueError:
        roc_auc = 0.0
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, scores)
    pr_auc = float(auc(recall_curve, precision_curve)) if precision_curve.size > 1 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "threshold": float(threshold),
    }


def rank_metrics_from_queries(
    *,
    query_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    topk: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    query_ids = np.asarray(query_ids, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float64)
    unique_queries = np.unique(query_ids)
    if unique_queries.size == 0:
        out = {"query_count": 0.0, "candidate_coverage": 0.0, "mrr": 0.0, "mean_best_rank": 0.0}
        for k in topk:
            out[f"hit@{k}"] = 0.0
            out[f"recall@{k}"] = 0.0
            out[f"ndcg@{k}"] = 0.0
        return out

    candidate_coverage = 0.0
    reciprocal_rank = 0.0
    mean_best_rank = 0.0
    hit_acc = {k: 0.0 for k in topk}
    recall_acc = {k: 0.0 for k in topk}
    ndcg_acc = {k: 0.0 for k in topk}
    for qid in unique_queries:
        mask = query_ids == qid
        y = labels[mask]
        s = scores[mask]
        if np.sum(y > 0.5) > 0:
            candidate_coverage += 1.0
        order = np.argsort(-s, kind="stable")
        y_ordered = y[order]
        positive_positions = np.flatnonzero(y_ordered > 0.5)
        if positive_positions.size > 0:
            best_rank = int(positive_positions[0]) + 1
            reciprocal_rank += 1.0 / float(best_rank)
            mean_best_rank += float(best_rank)
        else:
            mean_best_rank += float(y_ordered.size + 1)
        for k in topk:
            top_idx = order[: min(int(k), int(order.size))]
            tp = float(np.sum(y[top_idx] > 0.5))
            hit_acc[k] += float(tp > 0.0)
            recall_acc[k] += tp / max(float(np.sum(y > 0.5)), 1.0)
            try:
                ndcg_acc[k] += float(ndcg_score(y.reshape(1, -1), s.reshape(1, -1), k=int(k)))
            except ValueError:
                ndcg_acc[k] += 0.0

    denom = float(unique_queries.size)
    out = {
        "query_count": float(unique_queries.size),
        "candidate_coverage": float(candidate_coverage / denom),
        "mrr": float(reciprocal_rank / denom),
        "mean_best_rank": float(mean_best_rank / denom),
    }
    for k in topk:
        out[f"hit@{k}"] = float(hit_acc[k] / denom)
        out[f"recall@{k}"] = float(recall_acc[k] / denom)
        out[f"ndcg@{k}"] = float(ndcg_acc[k] / denom)
    return out


def variant_description(variant: str) -> str:
    return {
        "v17a": "Auxiliary group classifier + CatBoost ranker on candidate nodes",
        "v17b": "Auxiliary group classifier + CatBoost binary scorer on candidate nodes",
    }[variant]
