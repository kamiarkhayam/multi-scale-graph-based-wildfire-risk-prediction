"""Shared regional-screening dataset helpers used across the public release."""

from __future__ import annotations

import json
import math
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch_geometric.data import Data

from coarsen_failure_regions import (
    aggregate_dynamic_features,
    aggregate_partition_indices,
    aggregate_static_features,
    is_dynamic,
)
from hierarchical_v4_utils import time_sorted_split
from prepare_hierarchical_dataset_v4 import load_coarse_graph
from workspace_utils import DATA_PROCESSING_ROOT


DEFAULT_TEMPORAL_BENCHMARK_V10_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_BENCHMARK_V10_ROOT",
        str(DATA_PROCESSING_ROOT / "modeling_v10_temporal_benchmark"),
    )
)

DEFAULT_TEMPORAL_DAILY_ROOT = Path(
    os.environ.get(
        "PGE_TEMPORAL_DAILY_ROOT",
        str(DATA_PROCESSING_ROOT / "graph_data_v5_temporal_daily_benchmark_sharded"),
    )
)

DEFAULT_HORIZONS = (1, 3, 7, 14, 30)
DEFAULT_K_VALUES = (10, 50, 150)


@dataclass(frozen=True)
class TemporalBenchmarkV10Layout:
    modeling_root: Path
    coarse_datasets_root: Path
    fine_datasets_root: Path
    runs_root: Path
    evals_root: Path
    suites_root: Path
    generated_root: Path
    slurm_logs_root: Path


def default_temporal_benchmark_v10_layout(root: Path | None = None) -> TemporalBenchmarkV10Layout:
    modeling_root = Path(root or DEFAULT_TEMPORAL_BENCHMARK_V10_ROOT)
    return TemporalBenchmarkV10Layout(
        modeling_root=modeling_root,
        coarse_datasets_root=modeling_root / "coarse_datasets",
        fine_datasets_root=modeling_root / "fine_datasets",
        runs_root=modeling_root / "runs",
        evals_root=modeling_root / "evals",
        suites_root=modeling_root / "suites",
        generated_root=modeling_root / "_generated",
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
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def maybe_write_manifest(path: Path, payload: dict) -> None:
    write_json(path, payload)


def horizon_tag(horizon_days: int) -> str:
    return f"h{int(horizon_days):02d}d"


def horizon_dirname(horizon_days: int) -> str:
    return f"horizon_{int(horizon_days):02d}d"


def coarse_key(k_value: int) -> str:
    return f"k{int(k_value):03d}"


def _split_int_tokens(text: str) -> list[str]:
    return [chunk.strip() for chunk in re.split(r"[\s,|:;]+", str(text)) if chunk.strip()]


def parse_horizon_csv(text: str) -> list[int]:
    return [int(chunk) for chunk in _split_int_tokens(text)]


def parse_k_csv(text: str) -> list[int]:
    return [int(chunk) for chunk in _split_int_tokens(text)]


def load_daily_anchor_rows(daily_root: Path) -> list[dict]:
    return load_jsonl(Path(daily_root) / "anchor_index_all.jsonl")


def load_view_rows(daily_root: Path, *, horizon_days: int, k_value: int) -> list[dict]:
    view_path = (
        Path(daily_root)
        / "views"
        / horizon_dirname(horizon_days)
        / f"coarse_{coarse_key(k_value)}"
        / "index.jsonl"
    )
    return load_jsonl(view_path)


def build_anchor_splits(view_rows: list[dict], *, seed: int = 42) -> dict:
    rows = [
        {
            "failure_timestamp": f"{row['anchor_date']} 00:00:00",
            "anchor_date": row["anchor_date"],
        }
        for row in view_rows
    ]
    train_idx, val_idx, test_idx = time_sorted_split(rows, seed=seed)
    return {
        "seed": int(seed),
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "train_anchor_dates": [view_rows[idx]["anchor_date"] for idx in train_idx],
        "val_anchor_dates": [view_rows[idx]["anchor_date"] for idx in val_idx],
        "test_anchor_dates": [view_rows[idx]["anchor_date"] for idx in test_idx],
    }


def load_daily_feature_names(daily_root: Path) -> list[str]:
    shared_dir = Path(daily_root) / "shared"
    baseline_names: list[str] = []
    runtime_state_path = shared_dir / "shared_runtime_state.pkl"
    if runtime_state_path.exists():
        try:
            runtime_state = pickle.load(open(runtime_state_path, "rb"))
            baseline_names = list(runtime_state.get("feature_names") or [])
        except Exception:
            baseline_names = []
    if not baseline_names:
        baseline_names = [
            "latitude",
            "longitude",
            "host_ratedkv",
            "fia_encoded",
            "snow_load",
            "age_years",
            "structure_type_encoded",
            "frame_type_encoded",
            "material_flag_encoded",
            "pole_tower_flag_encoded",
            "hftd_encoded",
            "landslide_hazard_encoded",
            "corrosion_zone_encoded",
            "multi_pole_flag_binary",
            "insulator_count",
            "polymer_fraction",
            "insulator_rating_mean",
            "insulator_rating_max",
            "oldest_insulator_age",
            "has_replacements",
            "is_simultaneous",
        ]
    temporal_manifest = load_json(shared_dir / "temporal_multirange_manifest.json")
    temporal_names = list(temporal_manifest.get("derived_columns") or [])

    source_snapshot_names: list[str] = []
    for source in temporal_manifest.get("sources", []):
        prefix = str(source.get("prefix", ""))
        for column in source.get("columns", []):
            source_snapshot_names.append(f"{prefix}{column}")

    current_extra_names = [
        "ltg_count_10km",
        "usdm_usdm_severity",
        "month_sin",
        "month_cos",
        "eb_bird_presence",
    ]
    candidate_names = baseline_names + source_snapshot_names + current_extra_names + temporal_names

    anchor_rows = load_daily_anchor_rows(daily_root)
    if not anchor_rows:
        return candidate_names
    sample_graph = np.load(anchor_rows[0]["graph_file"], allow_pickle=True).item()
    num_features = int(sample_graph["num_features"])
    if len(candidate_names) < num_features:
        candidate_names.extend(
            f"node_feat_{idx:03d}"
            for idx in range(len(candidate_names), num_features)
        )
    return candidate_names[:num_features]


def load_coarse_components(coarse_dir: Path) -> dict:
    coarse_dir = Path(coarse_dir)
    node_to_part, connected_edge_index, num_parts = load_coarse_graph(coarse_dir)
    edge_index = torch.as_tensor(connected_edge_index, dtype=torch.long)
    edge_attr = None
    edge_index_source = "edge_index_connected.pt"

    coarse_edge_index_path = coarse_dir / "edge_index_coarse.pt"
    coarse_edge_index = None
    if coarse_edge_index_path.exists():
        coarse_edge_index = safe_torch_load(coarse_edge_index_path)
        if isinstance(coarse_edge_index, torch.Tensor):
            coarse_edge_index = coarse_edge_index.cpu().long()
        else:
            coarse_edge_index = torch.as_tensor(coarse_edge_index, dtype=torch.long)

    edge_attr_path = coarse_dir / "edge_attr_coarse.pt"
    if edge_attr_path.exists():
        candidate_edge_attr = torch.load(edge_attr_path, map_location="cpu", weights_only=False)
        if isinstance(candidate_edge_attr, torch.Tensor):
            candidate_edge_attr = candidate_edge_attr.cpu().float()
        else:
            candidate_edge_attr = torch.as_tensor(candidate_edge_attr, dtype=torch.float32)

        if coarse_edge_index is not None and candidate_edge_attr.shape[0] == coarse_edge_index.shape[1]:
            edge_index = coarse_edge_index
            edge_attr = candidate_edge_attr
            edge_index_source = "edge_index_coarse.pt"
        elif candidate_edge_attr.shape[0] == edge_index.shape[1]:
            edge_attr = candidate_edge_attr
        else:
            edge_attr = None
    groups = aggregate_partition_indices(node_to_part, num_parts)
    metadata = pickle.load(open(coarse_dir / "coarsen_metadata.pkl", "rb"))
    return {
        "coarse_dir": str(coarse_dir),
        "node_to_part": node_to_part,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "num_parts": int(num_parts),
        "groups": groups,
        "metadata": metadata,
        "edge_index_source": edge_index_source,
    }


def aggregate_anchor_to_coarse(
    node_features: np.ndarray,
    feature_names: list[str],
    groups: list[list[int]],
) -> np.ndarray:
    x = np.asarray(node_features, dtype=np.float32)
    x_static = aggregate_static_features(x, feature_names, groups)
    x_dynamic = aggregate_dynamic_features(x, feature_names, groups)
    dyn_mask = np.asarray([is_dynamic(name) for name in feature_names], dtype=bool)
    x_coarse = np.asarray(x_static, dtype=np.float32).copy()
    x_coarse[:, dyn_mask] = x_dynamic[:, dyn_mask]
    return np.nan_to_num(x_coarse, nan=0.0, posinf=0.0, neginf=0.0)


def build_multi_hot(part_ids: np.ndarray | list[int], num_parts: int) -> np.ndarray:
    target = np.zeros(int(num_parts), dtype=np.float32)
    if len(part_ids) == 0:
        return target
    idx = np.asarray(part_ids, dtype=np.int64)
    idx = idx[(idx >= 0) & (idx < int(num_parts))]
    if idx.size:
        target[np.unique(idx)] = 1.0
    return target


def build_temporal_coarse_data(
    *,
    x_coarse: np.ndarray,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None,
    y_multi: np.ndarray,
    anchor_date: str,
    event_id: int,
    positive_part_ids: np.ndarray,
    positive_node_count: int,
    graph_file: str,
    label_file: str,
    meta_file: str,
) -> Data:
    data = Data(
        x=torch.tensor(np.asarray(x_coarse), dtype=torch.float32),
        edge_index=edge_index.clone(),
        y=torch.tensor(np.asarray(y_multi), dtype=torch.float32),
    )
    if edge_attr is not None:
        data.edge_attr = edge_attr.clone()
    data.anchor_date = str(anchor_date)
    data.event_id = int(event_id)
    data.positive_part_ids = torch.as_tensor(np.asarray(positive_part_ids, dtype=np.int64))
    data.positive_node_count = int(positive_node_count)
    data.source_graph = str(graph_file)
    data.source_label = str(label_file)
    data.source_meta = str(meta_file)
    return data


def safe_torch_load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


class TemporalCoarseDataset:
    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.event_paths = sorted((self.dataset_dir / "events").glob("graph_*.pt"))
        if not self.event_paths:
            raise RuntimeError(f"No event graphs found in {self.dataset_dir / 'events'}")
        self.data_list = [safe_torch_load(path) for path in self.event_paths]
        probe = self.data_list[0]
        self.num_parts = int(probe.x.shape[0])
        self.num_features = int(probe.x.shape[1])
        self.edge_dim = int(probe.edge_attr.shape[1]) if getattr(probe, "edge_attr", None) is not None else 0
        self.event_ids = [int(path.stem.split("_")[-1]) for path in self.event_paths]
        self.event_index = load_jsonl(self.dataset_dir / "event_index.jsonl")
        self.event_row_by_id = {int(row["event_id"]): row for row in self.event_index}
        self.split_manifest = load_json(self.dataset_dir / "split_manifest.json")

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, index: int) -> Data:
        return self.data_list[index]


def compute_feature_cleanup_manifest(
    x: np.ndarray,
    feature_names: list[str],
    *,
    variance_threshold: float,
    corr_threshold: float,
) -> dict:
    from hierarchical_v5_utils import compute_feature_cleanup_manifest as _base_cleanup

    return _base_cleanup(
        x,
        feature_names,
        variance_threshold=variance_threshold,
        corr_threshold=corr_threshold,
    )


def apply_feature_cleanup_tensor(x: torch.Tensor, keep_indices: list[int]) -> torch.Tensor:
    from hierarchical_v5_utils import apply_feature_cleanup_tensor as _apply

    return _apply(x, keep_indices)


def compute_feature_scaler(data_list: list[Data], keep_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.cat([apply_feature_cleanup_tensor(data.x, keep_indices) for data in data_list], dim=0)
    mean = x.mean(dim=0)
    std = x.std(dim=0).clamp_min(1e-6)
    return mean, std


def apply_feature_cleanup_and_scale(
    data_list: list[Data],
    keep_indices: list[int],
    mean: torch.Tensor,
    std: torch.Tensor,
) -> list[Data]:
    scaled = []
    for data in data_list:
        cloned = data.clone()
        cleaned = apply_feature_cleanup_tensor(cloned.x, keep_indices)
        cloned.x = torch.nan_to_num((cleaned - mean) / std)
        scaled.append(cloned)
    return scaled


def flatten_part_rows(data_list: list[Data]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_rows = []
    y_rows = []
    event_ids = []
    for event_pos, data in enumerate(data_list):
        x_np = data.x.cpu().numpy().astype(np.float32)
        y_np = data.y.cpu().numpy().astype(np.float32)
        x_rows.append(x_np)
        y_rows.append(y_np)
        event_ids.append(np.full(x_np.shape[0], event_pos, dtype=np.int64))
    return (
        np.concatenate(x_rows, axis=0),
        np.concatenate(y_rows, axis=0),
        np.concatenate(event_ids, axis=0),
    )


def compute_flat_binary_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float32)
    preds = (probs >= threshold).astype(np.int64)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
    roc_auc = math.nan
    pr_auc = math.nan
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        if np.unique(labels).size > 1:
            roc_auc = float(roc_auc_score(labels, probs))
            pr_auc = float(average_precision_score(labels, probs))
    except Exception:
        pass
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "threshold": float(threshold),
    }


def fbeta_score_from_metrics(metrics: dict[str, float], beta: float) -> float:
    precision = float(metrics["precision"])
    recall = float(metrics["recall"])
    beta_sq = float(beta) ** 2
    return (1 + beta_sq) * precision * recall / max(beta_sq * precision + recall, 1e-8)


def select_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    strategy: str,
    fixed_threshold: float,
) -> float:
    if strategy == "fixed" or labels.size == 0 or np.unique(labels).size <= 1:
        return float(fixed_threshold)

    best_threshold = float(fixed_threshold)
    best_score = -float("inf")
    for threshold in np.linspace(0.05, 0.95, 37):
        metrics = compute_flat_binary_metrics(labels, probs, float(threshold))
        if strategy == "val_f05":
            score = fbeta_score_from_metrics(metrics, beta=0.5)
        elif strategy == "val_pr_auc":
            score = metrics["pr_auc"] if not math.isnan(metrics["pr_auc"]) else -1.0
        else:
            score = metrics["f1"]
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold


def summarize_prob_matrix(
    probs_matrix: np.ndarray,
    labels_matrix: np.ndarray,
    *,
    threshold: float,
    topk_list: list[int],
) -> dict[str, float]:
    probs_matrix = np.asarray(probs_matrix, dtype=np.float32)
    labels_matrix = np.asarray(labels_matrix, dtype=np.float32)
    flat_metrics = compute_flat_binary_metrics(labels_matrix.reshape(-1), probs_matrix.reshape(-1), threshold)

    metrics = dict(flat_metrics)
    for k in topk_list:
        metrics[f"hit@{k}"] = 0.0
        metrics[f"recall@{k}"] = 0.0
        metrics[f"precision@{k}"] = 0.0

    mean_best_rank = 0.0
    num_events = max(int(probs_matrix.shape[0]), 1)
    for row_probs, row_labels in zip(probs_matrix, labels_matrix):
        positive_idx = np.flatnonzero(row_labels > 0.5)
        if positive_idx.size == 0:
            mean_best_rank += float(row_probs.size + 1)
            continue
        order = np.argsort(-row_probs, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, order.size + 1)
        mean_best_rank += float(ranks[positive_idx].min())
        for k in topk_list:
            top_idx = order[: min(int(k), order.size)]
            tp = float(row_labels[top_idx].sum())
            metrics[f"hit@{k}"] += float(tp > 0)
            metrics[f"recall@{k}"] += tp / max(float(row_labels.sum()), 1.0)
            metrics[f"precision@{k}"] += tp / max(float(len(top_idx)), 1.0)

    metrics["mean_best_rank"] = mean_best_rank / num_events
    for k in topk_list:
        metrics[f"hit@{k}"] /= num_events
        metrics[f"recall@{k}"] /= num_events
        metrics[f"precision@{k}"] /= num_events
    return metrics


def predict_child_to_parent(child_dataset_dir: Path, parent_dataset_dir: Path) -> tuple[np.ndarray, dict]:
    child_manifest = load_json(Path(child_dataset_dir) / "dataset_manifest.json")
    parent_manifest = load_json(Path(parent_dataset_dir) / "dataset_manifest.json")
    child_source = Path(child_manifest["coarse_source_dir"])
    parent_source = Path(parent_manifest["coarse_source_dir"])

    child_node_to_part, _, child_num_parts = load_coarse_graph(child_source)
    parent_node_to_part, _, parent_num_parts = load_coarse_graph(parent_source)
    if child_node_to_part.shape != parent_node_to_part.shape:
        raise ValueError("Child and parent node_to_part arrays have different shapes")

    child_to_parent = np.full(child_num_parts, -1, dtype=np.int64)
    purity = np.zeros(child_num_parts, dtype=np.float32)
    for child_part in range(child_num_parts):
        mask = child_node_to_part == child_part
        parent_ids, counts = np.unique(parent_node_to_part[mask], return_counts=True)
        best_idx = int(np.argmax(counts))
        child_to_parent[child_part] = int(parent_ids[best_idx])
        purity[child_part] = float(counts[best_idx] / counts.sum())
    return child_to_parent, {
        "child_num_parts": int(child_num_parts),
        "parent_num_parts": int(parent_num_parts),
        "mean_parent_purity": float(np.mean(purity)),
        "min_parent_purity": float(np.min(purity)),
        "max_parent_purity": float(np.max(purity)),
    }
