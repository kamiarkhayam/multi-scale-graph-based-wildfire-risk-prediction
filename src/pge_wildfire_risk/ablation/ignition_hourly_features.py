"""Ignition hourly feature transforms used in the paper ablation study."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch


IGNITION_HOURLY_RAW_FEATURE_NAMES = [
    "wx_intraday_mean_u10",
    "wx_intraday_mean_v10",
    "wx_intraday_mean_ws",
    "wx_intraday_max_gust",
    "wx_intraday_wdir_sin",
    "wx_intraday_wdir_cos",
]

IGNITION_ENGINEERED_PROFILE_NAME = "speed_gust_attack"
IGNITION_ENGINEERED_FEATURE_NAMES = [
    "wx_intraday_mean_ws",
    "wx_intraday_max_gust",
    "wx_intraday_attack_abs_sin",
    "wx_intraday_attack_abs_cos",
    "wx_intraday_attack_crosswind_ws",
    "wx_intraday_attack_crosswind_gust",
]

_EPS = 1e-6


def aggregate_intraday_to_parts(
    intraday_matrix: np.ndarray,
    node_to_part: np.ndarray,
    num_parts: int,
) -> np.ndarray:
    counts = np.bincount(node_to_part, minlength=int(num_parts)).astype(np.float32)
    safe_counts = np.where(counts > 0, counts, 1.0)
    cols = []
    for col_idx in range(intraday_matrix.shape[1]):
        cols.append(
            np.bincount(
                node_to_part,
                weights=intraday_matrix[:, col_idx],
                minlength=int(num_parts),
            )
            / safe_counts
        )
    return np.stack(cols, axis=1).astype(np.float32, copy=False)


def _normalize_pair(sin_vals: np.ndarray, cos_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.hypot(sin_vals, cos_vals)
    safe = np.where(norms > _EPS, norms, 1.0)
    out_sin = np.divide(sin_vals, safe, out=np.zeros_like(sin_vals, dtype=np.float32), where=safe > 0)
    out_cos = np.divide(cos_vals, safe, out=np.ones_like(cos_vals, dtype=np.float32), where=safe > 0)
    missing = norms <= _EPS
    if np.any(missing):
        out_sin = out_sin.astype(np.float32, copy=False)
        out_cos = out_cos.astype(np.float32, copy=False)
        out_sin[missing] = 0.0
        out_cos[missing] = 1.0
    return out_sin.astype(np.float32, copy=False), out_cos.astype(np.float32, copy=False)


def load_incident_bearing_vectors(
    coarse_source_dir: str | Path,
    *,
    node_to_part: np.ndarray | None = None,
    num_parts: int,
) -> np.ndarray:
    coarse_source_dir = Path(coarse_source_dir)
    meta = pickle.load(open(coarse_source_dir / "coarsen_metadata.pkl", "rb"))
    edge_feature_names = list(meta.get("edge_feature_names") or [])
    if "bearing_sin" not in edge_feature_names or "bearing_cos" not in edge_feature_names:
        raise RuntimeError(f"Missing bearing edge features in {coarse_source_dir}: {edge_feature_names}")

    adapter_manifest_path = coarse_source_dir / "adapter_manifest.json"
    if node_to_part is not None and adapter_manifest_path.exists():
        adapter_manifest = json_load(adapter_manifest_path)
        adapter_root = Path(adapter_manifest["adapter_root"])
        edge_names_path = adapter_root / "edge_feature_names.txt"
        shared_edge_index_path = adapter_root / "edge_index_shared.npy"
        shared_edge_attr_path = adapter_root / "edge_features_shared.npy"
        if edge_names_path.exists() and shared_edge_index_path.exists() and shared_edge_attr_path.exists():
            edge_names = [line.strip() for line in edge_names_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            bearing_sin_idx = edge_names.index("bearing_sin")
            bearing_cos_idx = edge_names.index("bearing_cos")
            edge_index_np = np.load(shared_edge_index_path).astype(np.int64, copy=False)
            edge_attr_np = np.load(shared_edge_attr_path).astype(np.float32, copy=False)
            src_part = np.asarray(node_to_part[edge_index_np[0]], dtype=np.int64)
            dst_part = np.asarray(node_to_part[edge_index_np[1]], dtype=np.int64)
            edge_sin = np.asarray(edge_attr_np[:, bearing_sin_idx], dtype=np.float32)
            edge_cos = np.asarray(edge_attr_np[:, bearing_cos_idx], dtype=np.float32)

            sum_sin = np.zeros(int(num_parts), dtype=np.float32)
            sum_cos = np.zeros(int(num_parts), dtype=np.float32)
            counts = np.zeros(int(num_parts), dtype=np.float32)

            np.add.at(sum_sin, src_part, edge_sin)
            np.add.at(sum_sin, dst_part, edge_sin)
            np.add.at(sum_cos, src_part, edge_cos)
            np.add.at(sum_cos, dst_part, edge_cos)
            np.add.at(counts, src_part, 1.0)
            np.add.at(counts, dst_part, 1.0)
        else:
            sum_sin, sum_cos, counts = _coarse_endpoint_bearing_aggregate(coarse_source_dir, edge_feature_names, num_parts)
    else:
        sum_sin, sum_cos, counts = _coarse_endpoint_bearing_aggregate(coarse_source_dir, edge_feature_names, num_parts)

    global_sin = float(np.nanmean(sum_sin[counts > 0])) if np.any(counts > 0) else 0.0
    global_cos = float(np.nanmean(sum_cos[counts > 0])) if np.any(counts > 0) else 1.0
    avg_sin = np.divide(sum_sin, np.where(counts > 0, counts, 1.0)).astype(np.float32, copy=False)
    avg_cos = np.divide(sum_cos, np.where(counts > 0, counts, 1.0)).astype(np.float32, copy=False)

    missing = counts <= 0
    if np.any(missing):
        avg_sin[missing] = global_sin
        avg_cos[missing] = global_cos

    norm_sin, norm_cos = _normalize_pair(avg_sin, avg_cos)
    return np.stack([norm_sin, norm_cos], axis=1).astype(np.float32, copy=False)


def _coarse_endpoint_bearing_aggregate(
    coarse_source_dir: Path,
    edge_feature_names: list[str],
    num_parts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bearing_sin_idx = edge_feature_names.index("bearing_sin")
    bearing_cos_idx = edge_feature_names.index("bearing_cos")
    edge_index_path = coarse_source_dir / "edge_index_coarse.pt"
    edge_attr_path = coarse_source_dir / "edge_attr_coarse.pt"
    if not edge_index_path.exists() or not edge_attr_path.exists():
        raise FileNotFoundError(f"Missing coarse edge tensors for attack-angle features in {coarse_source_dir}")

    edge_index = torch.load(edge_index_path, map_location="cpu", weights_only=False)
    edge_attr = torch.load(edge_attr_path, map_location="cpu", weights_only=False)
    edge_index_np = edge_index.detach().cpu().numpy() if isinstance(edge_index, torch.Tensor) else np.asarray(edge_index)
    edge_attr_np = edge_attr.detach().cpu().numpy() if isinstance(edge_attr, torch.Tensor) else np.asarray(edge_attr)

    if edge_index_np.ndim != 2 or edge_index_np.shape[0] != 2:
        raise RuntimeError(f"Unexpected edge_index shape in {coarse_source_dir}: {edge_index_np.shape}")
    if edge_attr_np.ndim != 2 or edge_attr_np.shape[0] != edge_index_np.shape[1]:
        raise RuntimeError(f"Unexpected edge_attr shape in {coarse_source_dir}: {edge_attr_np.shape} vs E={edge_index_np.shape[1]}")
    if max(bearing_sin_idx, bearing_cos_idx) >= edge_attr_np.shape[1]:
        raise RuntimeError(
            "Coarse edge_attr does not contain bearing columns; "
            f"shape={edge_attr_np.shape}, expected indices {(bearing_sin_idx, bearing_cos_idx)}"
        )

    src = edge_index_np[0].astype(np.int64, copy=False)
    dst = edge_index_np[1].astype(np.int64, copy=False)
    edge_sin = np.asarray(edge_attr_np[:, bearing_sin_idx], dtype=np.float32)
    edge_cos = np.asarray(edge_attr_np[:, bearing_cos_idx], dtype=np.float32)

    sum_sin = np.zeros(int(num_parts), dtype=np.float32)
    sum_cos = np.zeros(int(num_parts), dtype=np.float32)
    counts = np.zeros(int(num_parts), dtype=np.float32)
    np.add.at(sum_sin, src, edge_sin)
    np.add.at(sum_sin, dst, edge_sin)
    np.add.at(sum_cos, src, edge_cos)
    np.add.at(sum_cos, dst, edge_cos)
    np.add.at(counts, src, 1.0)
    np.add.at(counts, dst, 1.0)
    return sum_sin, sum_cos, counts


def json_load(path: Path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def build_attack_feature_block(
    coarse_intraday: np.ndarray,
    bearing_vectors: np.ndarray,
) -> np.ndarray:
    if coarse_intraday.shape[1] < 6:
        raise ValueError(
            f"Expected at least 6 coarse intraday features, got shape={coarse_intraday.shape}"
        )
    if coarse_intraday.shape[0] != bearing_vectors.shape[0]:
        raise ValueError(
            "Coarse intraday rows and bearing vectors must align: "
            f"{coarse_intraday.shape[0]} vs {bearing_vectors.shape[0]}"
        )

    mean_ws = np.asarray(coarse_intraday[:, 2], dtype=np.float32)
    max_gust = np.asarray(coarse_intraday[:, 3], dtype=np.float32)
    wind_sin_raw = np.asarray(coarse_intraday[:, 4], dtype=np.float32)
    wind_cos_raw = np.asarray(coarse_intraday[:, 5], dtype=np.float32)
    wind_sin, wind_cos = _normalize_pair(wind_sin_raw, wind_cos_raw)

    bearing_sin = np.asarray(bearing_vectors[:, 0], dtype=np.float32)
    bearing_cos = np.asarray(bearing_vectors[:, 1], dtype=np.float32)
    bearing_sin, bearing_cos = _normalize_pair(bearing_sin, bearing_cos)

    attack_abs_sin = np.abs((wind_sin * bearing_cos) - (wind_cos * bearing_sin)).astype(np.float32, copy=False)
    attack_abs_cos = np.abs((wind_cos * bearing_cos) + (wind_sin * bearing_sin)).astype(np.float32, copy=False)
    crosswind_ws = (mean_ws * attack_abs_sin).astype(np.float32, copy=False)
    crosswind_gust = (max_gust * attack_abs_sin).astype(np.float32, copy=False)

    return np.stack(
        [
            mean_ws,
            max_gust,
            attack_abs_sin,
            attack_abs_cos,
            crosswind_ws,
            crosswind_gust,
        ],
        axis=1,
    ).astype(np.float32, copy=False)


__all__ = [
    "IGNITION_ENGINEERED_FEATURE_NAMES",
    "IGNITION_ENGINEERED_PROFILE_NAME",
    "IGNITION_HOURLY_RAW_FEATURE_NAMES",
    "aggregate_intraday_to_parts",
    "build_attack_feature_block",
    "load_incident_bearing_vectors",
]
