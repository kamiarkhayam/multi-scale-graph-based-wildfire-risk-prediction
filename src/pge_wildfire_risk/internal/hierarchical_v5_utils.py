from __future__ import annotations

import math
import os
import pickle
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from hierarchical_v4_utils import (
    checkpoint_payload,
    load_jsonl,
    maybe_write_manifest,
    parse_event_timestamp,
    prepare_run_dir,
    rank_of_target,
    set_seed,
    time_sorted_split,
    topk_hit,
    write_jsonl,
)
from workspace_utils import DATA_PROCESSING_ROOT, ensure_dir


DEFAULT_MODELING_V5_ROOT = Path(
    os.environ.get(
        "PGE_MODELING_V5_ROOT",
        str(DATA_PROCESSING_ROOT / "modeling_v5"),
    )
)

FEATURE_CATEGORICAL_HINTS = (
    "_encoded",
    "_flag",
    "_binary",
    "lf_fuel_code_13",
    "nlcd_landcover",
    "pole_tower_flag_encoded",
    "line_type",
)
PROTECTED_FEATURES = {
    "latitude",
    "longitude",
    "bearing_sin",
    "bearing_cos",
    "month_sin",
    "month_cos",
}


@dataclass(frozen=True)
class HierarchicalV5Layout:
    modeling_root: Path
    datasets_root: Path
    runs_root: Path
    suites_root: Path
    generated_root: Path


def default_hierarchical_layout_v5(root: Path | None = None) -> HierarchicalV5Layout:
    modeling_root = Path(root or DEFAULT_MODELING_V5_ROOT)
    return HierarchicalV5Layout(
        modeling_root=modeling_root,
        datasets_root=modeling_root / "datasets",
        runs_root=modeling_root / "runs",
        suites_root=modeling_root / "suites",
        generated_root=modeling_root / "_generated",
    )


def load_coarse_feature_names(coarse_dir: Path, fallback_dim: int | None = None) -> list[str]:
    metadata_path = Path(coarse_dir) / "coarsen_metadata.pkl"
    if metadata_path.exists():
        with open(metadata_path, "rb") as handle:
            metadata = pickle.load(handle)
        names = metadata.get("node_feature_names")
        if isinstance(names, list) and names:
            if fallback_dim is not None and len(names) < fallback_dim:
                names = list(names) + [f"node_feat_{idx}" for idx in range(len(names), fallback_dim)]
            return list(names[:fallback_dim]) if fallback_dim is not None else list(names)
    if fallback_dim is None:
        return []
    return [f"node_feat_{idx}" for idx in range(fallback_dim)]


def is_categorical_feature(name: str) -> bool:
    return any(token in name for token in FEATURE_CATEGORICAL_HINTS)


def _fill_nonfinite(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D feature array, got shape {arr.shape}")
    out = arr.copy()
    for idx in range(out.shape[1]):
        col = out[:, idx]
        finite = np.isfinite(col)
        if finite.any():
            fill_value = float(np.mean(col[finite]))
        else:
            fill_value = 0.0
        col[~finite] = fill_value
        out[:, idx] = col
    return out


def _column_signature(column: np.ndarray, decimals: int) -> bytes:
    rounded = np.round(column.astype(np.float32), decimals=decimals)
    return rounded.tobytes()


def compute_feature_cleanup_manifest(
    x: np.ndarray,
    feature_names: list[str],
    *,
    variance_threshold: float = 1e-8,
    corr_threshold: float = 0.95,
    duplicate_decimals: int = 6,
) -> dict:
    x = _fill_nonfinite(x)
    num_features = x.shape[1]
    if len(feature_names) < num_features:
        feature_names = list(feature_names) + [f"node_feat_{idx}" for idx in range(len(feature_names), num_features)]
    feature_names = feature_names[:num_features]

    keep_mask = np.ones(num_features, dtype=bool)
    drop_reasons: dict[int, str] = {}
    signatures: dict[bytes, int] = {}

    for feat_idx in range(num_features):
        name = feature_names[feat_idx]
        col = x[:, feat_idx]
        if not np.isfinite(col).any():
            keep_mask[feat_idx] = False
            drop_reasons[feat_idx] = "all_nonfinite"
            continue
        if name not in PROTECTED_FEATURES:
            variance = float(np.var(col))
            if variance <= variance_threshold:
                keep_mask[feat_idx] = False
                drop_reasons[feat_idx] = f"low_variance<={variance_threshold:g}"
                continue
        signature = _column_signature(col, duplicate_decimals)
        prev_idx = signatures.get(signature)
        if prev_idx is not None and name not in PROTECTED_FEATURES:
            keep_mask[feat_idx] = False
            drop_reasons[feat_idx] = f"duplicate_of:{feature_names[prev_idx]}"
            continue
        signatures[signature] = feat_idx

    candidate_indices = [idx for idx in range(num_features) if keep_mask[idx]]
    continuous_indices = [
        idx
        for idx in candidate_indices
        if feature_names[idx] not in PROTECTED_FEATURES and not is_categorical_feature(feature_names[idx])
    ]
    if len(continuous_indices) >= 2:
        corr = np.corrcoef(x[:, continuous_indices], rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        for local_i, feat_i in enumerate(continuous_indices):
            if not keep_mask[feat_i]:
                continue
            for local_j in range(local_i):
                feat_j = continuous_indices[local_j]
                if not keep_mask[feat_j]:
                    continue
                if abs(float(corr[local_i, local_j])) > corr_threshold:
                    keep_mask[feat_i] = False
                    drop_reasons[feat_i] = f"high_corr>{corr_threshold:g}:{feature_names[feat_j]}"
                    break

    keep_indices = [idx for idx in range(num_features) if keep_mask[idx]]
    drop_indices = [idx for idx in range(num_features) if not keep_mask[idx]]
    return {
        "num_input_features": int(num_features),
        "num_output_features": int(len(keep_indices)),
        "keep_indices": keep_indices,
        "keep_names": [feature_names[idx] for idx in keep_indices],
        "drop_indices": drop_indices,
        "drop_reasons": {feature_names[idx]: drop_reasons[idx] for idx in drop_indices},
        "variance_threshold": float(variance_threshold),
        "corr_threshold": float(corr_threshold),
        "duplicate_decimals": int(duplicate_decimals),
    }


def apply_feature_cleanup_tensor(x: torch.Tensor, keep_indices: list[int]) -> torch.Tensor:
    if x.numel() == 0:
        return x
    index = torch.as_tensor(keep_indices, dtype=torch.long, device=x.device)
    return x.index_select(-1, index)


def apply_feature_cleanup_array(x: np.ndarray, keep_indices: list[int]) -> np.ndarray:
    return np.asarray(x)[:, np.asarray(keep_indices, dtype=np.int64)]


def load_event_rows_from_adapter(adapter_root: Path) -> list[dict]:
    manifest_path = Path(adapter_root) / "adapter_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing adapter manifest: {manifest_path}")
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for row in manifest.get("graph_links", []):
        graph_idx = int(row["global_index"])
        graph_path = Path(adapter_root) / "graphs" / f"graph_{graph_idx:04d}.npy"
        payload = np.load(graph_path, allow_pickle=True).item()
        rows.append(
            {
                "graph_idx": graph_idx,
                "failure_timestamp": str(payload.get("failure_timestamp", "")),
                "failure_reason": int(payload.get("failure_reason", 0)),
                "failed_node_id": int(payload.get("failed_node_id", -1)),
            }
        )
    return rows


def build_part_adjacency(edge_index: np.ndarray, num_parts: int) -> list[set[int]]:
    adjacency = [set() for _ in range(num_parts)]
    if edge_index.size == 0:
        return adjacency
    src = np.asarray(edge_index[0], dtype=np.int64)
    dst = np.asarray(edge_index[1], dtype=np.int64)
    for src_i, dst_i in zip(src.tolist(), dst.tolist()):
        if src_i == dst_i:
            continue
        if src_i < 0 or src_i >= num_parts or dst_i < 0 or dst_i >= num_parts:
            continue
        adjacency[src_i].add(dst_i)
        adjacency[dst_i].add(src_i)
    return adjacency


def build_part_distance_matrix(edge_index: np.ndarray, num_parts: int) -> np.ndarray:
    adjacency = build_part_adjacency(edge_index, num_parts)
    dist = np.full((num_parts, num_parts), np.inf, dtype=np.float32)
    for start in range(num_parts):
        dist[start, start] = 0.0
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for nbr in adjacency[current]:
                if not np.isfinite(dist[start, nbr]):
                    dist[start, nbr] = dist[start, current] + 1.0
                    queue.append(nbr)
    finite = dist[np.isfinite(dist)]
    max_dist = float(finite.max()) if finite.size else 1.0
    dist[~np.isfinite(dist)] = max_dist + 1.0
    return dist


def nearest_parts(dist_matrix: np.ndarray, center_part: int, k: int) -> list[int]:
    center_part = int(center_part)
    order = np.argsort(dist_matrix[center_part], kind="stable")
    selected = []
    for part in order.tolist():
        if part not in selected:
            selected.append(int(part))
        if len(selected) >= int(k):
            break
    return selected


def expand_candidate_parts(adjacency: list[set[int]], seed_parts: list[int], hops: int) -> tuple[int, ...]:
    visited = {int(part) for part in seed_parts}
    frontier = deque((int(part), 0) for part in seed_parts)
    while frontier:
        current, depth = frontier.popleft()
        if depth >= hops:
            continue
        for nbr in adjacency[current]:
            if nbr in visited:
                continue
            visited.add(int(nbr))
            frontier.append((int(nbr), depth + 1))
    return tuple(sorted(visited))


__all__ = [
    "DEFAULT_MODELING_V5_ROOT",
    "HierarchicalV5Layout",
    "apply_feature_cleanup_array",
    "apply_feature_cleanup_tensor",
    "build_part_adjacency",
    "build_part_distance_matrix",
    "checkpoint_payload",
    "compute_feature_cleanup_manifest",
    "default_hierarchical_layout_v5",
    "ensure_dir",
    "expand_candidate_parts",
    "is_categorical_feature",
    "load_coarse_feature_names",
    "load_event_rows_from_adapter",
    "load_jsonl",
    "maybe_write_manifest",
    "nearest_parts",
    "parse_event_timestamp",
    "prepare_run_dir",
    "rank_of_target",
    "set_seed",
    "time_sorted_split",
    "topk_hit",
    "write_jsonl",
]
