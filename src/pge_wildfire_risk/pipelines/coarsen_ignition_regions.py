"""Construct the line-aware ignition screening regions used in Stage A."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
try:
    import networkx as nx
except Exception:  # pragma: no cover - local plan-only fallback
    nx = None
try:
    import torch
except Exception:  # pragma: no cover - local plan-only fallback
    torch = None
try:
    from torch_geometric.data import Data
except Exception:  # pragma: no cover - local plan-only fallback
    Data = object

from workspace_utils import (
    DATA_PROCESSING_ROOT,
    DEFAULT_V3_GRAPH_ROOT,
    default_layout,
    ensure_dir,
    write_json,
)
from v3_sharded_graph_adapter import build_legacy_processed_graphs_view


DEFAULT_MODELING_ROOT = DATA_PROCESSING_ROOT / "modeling_v3_line_etl"
DEFAULT_DATA_ROOT = DATA_PROCESSING_ROOT.parent / "Data"

DYNAMIC_PREFIXES = (
    "wx_daily_",
    "nld_daily_",
    "nld_sm_",
    "ltg_count_",
    "usdm_",
    "month_sin",
    "month_cos",
    "eb_bird_presence",
)
CATEGORICAL_HINTS = (
    "_encoded",
    "_flag",
    "_binary",
    "lf_fuel_code_13",
    "nlcd_landcover",
    "pole_tower_flag_encoded",
)
DEFAULT_EDGE_NAMES = [
    "conductor_size",
    "ultimate_tension",
    "num_phases",
    "span_distance",
    "span_age_years",
    "conductor_type_encoded",
    "bearing_sin",
    "bearing_cos",
    "line_voltage_kv",
    "line_type",
    "edge_is_imputed",
]
CHECKPOINT_EVERY = 25
SCAFFOLD_WEIGHT = 10**6
WEIGHT_FIELD = "span_distance"


def log(message: str) -> None:
    print(message, flush=True)


def human_mem(n_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(n_bytes)
    idx = 0
    while value >= 1024 and idx < len(units) - 1:
        value /= 1024.0
        idx += 1
    return f"{value:.2f} {units[idx]}"


def load_dict(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_names(n_cols: int, txt_path: Path | None, meta: dict, meta_key: str, fallback_prefix: str) -> list[str]:
    names = None
    if txt_path and txt_path.exists():
        names = [line.strip() for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if names is None and meta_key in meta:
        names = list(meta[meta_key])
    if names is None:
        names = [f"{fallback_prefix}_{idx}" for idx in range(n_cols)]
    if len(names) < n_cols:
        names.extend(f"{fallback_prefix}_{idx}" for idx in range(len(names), n_cols))
    return names[:n_cols]


def is_dynamic(name: str) -> bool:
    return any(name.startswith(prefix) for prefix in DYNAMIC_PREFIXES)


def is_categorical_like(name: str) -> bool:
    return any(token in name for token in CATEGORICAL_HINTS)


def circular_mean(sin_vals: np.ndarray, cos_vals: np.ndarray) -> tuple[float, float]:
    s_mean = np.nanmean(sin_vals)
    c_mean = np.nanmean(cos_vals)
    norm = math.hypot(s_mean, c_mean)
    if norm == 0 or np.isnan(norm):
        return 0.0, 1.0
    return float(s_mean / norm), float(c_mean / norm)


def mode_or_mean(values: np.ndarray) -> float:
    clean = values[~np.isnan(values)]
    if clean.size == 0:
        return 0.0
    uniques = np.unique(clean)
    int_like = np.all(np.isclose(uniques, np.round(uniques)))
    if int_like and len(uniques) <= 50:
        counts = Counter(clean.astype(int))
        return float(counts.most_common(1)[0][0])
    return float(np.mean(clean))


def aggregate_partition_indices(node_to_part: np.ndarray, k_parts: int) -> list[list[int]]:
    groups = [[] for _ in range(k_parts)]
    for node_id, part_id in enumerate(node_to_part):
        groups[int(part_id)].append(int(node_id))
    for idx, members in enumerate(groups):
        if not members:
            raise RuntimeError(f"Empty partition encountered at part {idx}")
    return groups


def aggregate_static_features(x: np.ndarray, feature_names: list[str], groups: list[list[int]]) -> np.ndarray:
    t0 = perf_counter()
    k_parts = len(groups)
    n_features = x.shape[1]
    x_coarse = np.zeros((k_parts, n_features), dtype=np.float32)
    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    has_month = "month_sin" in name_to_idx and "month_cos" in name_to_idx
    month_sin_idx = name_to_idx.get("month_sin")
    month_cos_idx = name_to_idx.get("month_cos")

    for part_id, node_ids in enumerate(groups):
        block = x[np.asarray(node_ids, dtype=int), :]
        for feat_idx, feature_name in enumerate(feature_names):
            if feature_name in ("month_sin", "month_cos"):
                continue
            column = block[:, feat_idx]
            if feature_name.startswith("bearing_"):
                x_coarse[part_id, feat_idx] = float(np.nanmean(column))
            else:
                x_coarse[part_id, feat_idx] = (
                    mode_or_mean(column) if is_categorical_like(feature_name) else float(np.nanmean(column))
                )
        if has_month and month_sin_idx is not None and month_cos_idx is not None:
            s_mean, c_mean = circular_mean(block[:, month_sin_idx], block[:, month_cos_idx])
            x_coarse[part_id, month_sin_idx] = s_mean
            x_coarse[part_id, month_cos_idx] = c_mean

    log(f"[COARSE] static feature aggregation done: K={k_parts}, F={n_features}; took {perf_counter() - t0:.2f}s")
    return x_coarse


def aggregate_dynamic_features(x: np.ndarray, feature_names: list[str], groups: list[list[int]]) -> np.ndarray:
    t0 = perf_counter()
    k_parts = len(groups)
    n_features = x.shape[1]
    x_dyn = np.zeros((k_parts, n_features), dtype=np.float32)
    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    month_sin_idx = name_to_idx.get("month_sin")
    month_cos_idx = name_to_idx.get("month_cos")

    for part_id, node_ids in enumerate(groups):
        block = x[np.asarray(node_ids, dtype=int), :]
        for feat_idx, feature_name in enumerate(feature_names):
            if not is_dynamic(feature_name):
                continue
            if feature_name == "month_sin" and month_cos_idx is not None:
                continue
            if feature_name == "month_cos" and month_sin_idx is not None:
                continue
            column = block[:, feat_idx]
            x_dyn[part_id, feat_idx] = (
                mode_or_mean(column) if is_categorical_like(feature_name) else float(np.nanmean(column))
            )
        if month_sin_idx is not None and month_cos_idx is not None:
            s_mean, c_mean = circular_mean(block[:, month_sin_idx], block[:, month_cos_idx])
            x_dyn[part_id, month_sin_idx] = s_mean
            x_dyn[part_id, month_cos_idx] = c_mean

    dyn_count = int(sum(is_dynamic(name) for name in feature_names))
    log(f"[COARSE] dynamic feature aggregation done: K={k_parts}, Fdyn~={dyn_count}; took {perf_counter() - t0:.2f}s")
    return x_dyn


def build_superedges(
    edge_index: np.ndarray | torch.Tensor,
    edge_attr: np.ndarray,
    node_to_part: np.ndarray,
    weight_idx: int | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    t0 = perf_counter()
    if isinstance(edge_index, torch.Tensor):
        edge_u = edge_index[0].cpu().numpy()
        edge_v = edge_index[1].cpu().numpy()
    else:
        edge_u = edge_index[0]
        edge_v = edge_index[1]

    part_u = node_to_part[edge_u]
    part_v = node_to_part[edge_v]
    mask = part_u != part_v
    num_cross = int(mask.sum())
    k_parts = int(node_to_part.max()) + 1

    if num_cross == 0:
        if k_parts <= 1:
            edge_index_coarse = torch.empty((2, 0), dtype=torch.long)
            return edge_index_coarse, None
        edge_pairs = [(idx, idx + 1) for idx in range(k_parts - 1)]
        edge_index_coarse = torch.tensor(np.asarray(edge_pairs, dtype=np.int64).T, dtype=torch.long)
        edge_attr_coarse = torch.tensor(np.zeros((len(edge_pairs), 2), dtype=np.float32), dtype=torch.float32)
        log(f"[COARSE][FALLBACK] No cross-part edges found. Created thin chain; E'={edge_index_coarse.shape[1]}")
        return edge_index_coarse, edge_attr_coarse

    min_part = np.minimum(part_u[mask], part_v[mask])
    max_part = np.maximum(part_u[mask], part_v[mask])
    pair_keys = min_part.astype(np.int64) * (10**9) + max_part.astype(np.int64)
    order = np.argsort(pair_keys)
    pair_keys = pair_keys[order]
    min_part = min_part[order]
    max_part = max_part[order]
    boundaries = np.where(np.diff(pair_keys) != 0)[0] + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(order)]])

    if weight_idx is not None and 0 <= weight_idx < edge_attr.shape[1]:
        weights = edge_attr[:, weight_idx][mask][order]
    else:
        weights = None

    coarse_edges: list[tuple[int, int]] = []
    edge_counts: list[int] = []
    edge_weights: list[float] = []
    for start, end in zip(starts, ends):
        coarse_edges.append((int(min_part[start]), int(max_part[start])))
        edge_counts.append(int(end - start))
        if weights is None:
            edge_weights.append(float(end - start))
        else:
            edge_weights.append(float(np.nansum(weights[start:end])))

    edge_index_coarse = torch.tensor(np.asarray(coarse_edges, dtype=np.int64).T, dtype=torch.long)
    edge_attr_coarse = torch.tensor(
        np.stack(
            [
                np.asarray(edge_counts, dtype=np.float32),
                np.asarray(edge_weights, dtype=np.float32),
            ],
            axis=1,
        ),
        dtype=torch.float32,
    )
    log(f"[COARSE] superedges built: E'={edge_index_coarse.shape[1]} from cross-part edges={num_cross}; took {perf_counter() - t0:.2f}s")
    return edge_index_coarse, edge_attr_coarse


def save_json(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False, default=str)
    os.replace(tmp_path, path)


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_token(value: object, fallback: str) -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return fallback
    return text


def derive_atomic_groups(structures: pd.DataFrame, num_nodes: int) -> tuple[np.ndarray, pd.DataFrame]:
    if len(structures) != num_nodes:
        raise RuntimeError(f"Structure rows ({len(structures)}) do not match graph nodes ({num_nodes})")

    def choose_etl(row: pd.Series) -> str:
        for column in ("sap_func_loc_no", "guest_etl1", "guest_etl2", "guest_etl3"):
            if column in row.index:
                token = _clean_token(row[column], "")
                if token:
                    return token
        return "__MISSING_ETL__"

    line_tokens = structures["host_tline_nm"].apply(lambda value: _clean_token(value, "__MISSING_LINE__"))
    etl_tokens = structures.apply(choose_etl, axis=1)
    atomic_keys = etl_tokens + "||" + line_tokens
    atomic_codes, atomic_uniques = pd.factorize(atomic_keys, sort=True)

    atomic_frame = pd.DataFrame(
        {
            "node_id": np.arange(num_nodes, dtype=np.int64),
            "atomic_group_id": atomic_codes.astype(np.int64),
            "atomic_key": atomic_keys.astype(str),
            "etl_key": etl_tokens.astype(str),
            "line_key": line_tokens.astype(str),
            "latitude": pd.to_numeric(structures.get("latitude"), errors="coerce"),
            "longitude": pd.to_numeric(structures.get("longitude"), errors="coerce"),
            "etgis_id": structures.get("etgis_id", pd.Series(index=structures.index, dtype=object)),
            "structure_no": structures.get("structure_no", pd.Series(index=structures.index, dtype=object)),
        }
    )

    grouped = atomic_frame.groupby("atomic_group_id", sort=True)
    summary = grouped.agg(
        atomic_key=("atomic_key", "first"),
        etl_key=("etl_key", "first"),
        line_key=("line_key", "first"),
        node_count=("node_id", "size"),
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
    ).reset_index()
    summary["combo_rank"] = np.arange(len(summary), dtype=np.int64)

    preview = summary[["atomic_group_id", "etl_key", "line_key", "node_count"]].head(10)
    log(
        "[ATOMIC] line/ETL groups="
        f"{len(summary)} | min/median/max size="
        f"{int(summary['node_count'].min())}/{float(summary['node_count'].median()):.1f}/{int(summary['node_count'].max())}"
    )
    log(f"[ATOMIC] sample groups:\n{preview.to_string(index=False)}")
    return atomic_codes.astype(np.int64), summary


def _choose_component_bridge_nodes(
    summary: pd.DataFrame,
    component_a: list[int],
    component_b: list[int],
) -> tuple[int, int]:
    lat_a = summary.loc[summary["atomic_group_id"].isin(component_a), "latitude"].mean()
    lon_a = summary.loc[summary["atomic_group_id"].isin(component_a), "longitude"].mean()
    lat_b = summary.loc[summary["atomic_group_id"].isin(component_b), "latitude"].mean()
    lon_b = summary.loc[summary["atomic_group_id"].isin(component_b), "longitude"].mean()

    comp_a = summary[summary["atomic_group_id"].isin(component_a)].copy()
    comp_b = summary[summary["atomic_group_id"].isin(component_b)].copy()
    comp_a["_dist"] = (comp_a["latitude"] - lat_b) ** 2 + (comp_a["longitude"] - lon_b) ** 2
    comp_b["_dist"] = (comp_b["latitude"] - lat_a) ** 2 + (comp_b["longitude"] - lon_a) ** 2
    node_a = int(comp_a.sort_values("_dist").iloc[0]["atomic_group_id"])
    node_b = int(comp_b.sort_values("_dist").iloc[0]["atomic_group_id"])
    return node_a, node_b


def build_atomic_graph(
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    atomic_by_node: np.ndarray,
    summary: pd.DataFrame,
    edge_names: list[str],
) -> tuple[nx.Graph, pd.DataFrame]:
    t0 = perf_counter()
    weight_idx = edge_names.index(WEIGHT_FIELD) if WEIGHT_FIELD in edge_names else None
    graph = nx.Graph()

    for row in summary.itertuples(index=False):
        graph.add_node(
            int(row.atomic_group_id),
            weight=int(row.node_count),
            etl_key=row.etl_key,
            line_key=row.line_key,
            latitude=float(row.latitude) if not pd.isna(row.latitude) else np.nan,
            longitude=float(row.longitude) if not pd.isna(row.longitude) else np.nan,
        )

    cross_edge_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
    cross_edge_weights: defaultdict[tuple[int, int], float] = defaultdict(float)

    edge_u = edge_index[0, :].astype(np.int64, copy=False)
    edge_v = edge_index[1, :].astype(np.int64, copy=False)
    atomic_u = atomic_by_node[edge_u]
    atomic_v = atomic_by_node[edge_v]
    mask = atomic_u != atomic_v
    if weight_idx is not None:
        raw_weights = pd.to_numeric(pd.Series(edge_attr[:, weight_idx]), errors="coerce").fillna(1.0).to_numpy(np.float64)
    else:
        raw_weights = np.ones(edge_attr.shape[0], dtype=np.float64)

    for group_u, group_v, raw_weight in zip(atomic_u[mask], atomic_v[mask], raw_weights[mask]):
        left = int(min(group_u, group_v))
        right = int(max(group_u, group_v))
        cross_edge_counts[(left, right)] += 1
        cross_edge_weights[(left, right)] += float(raw_weight)

    for (left, right), count in cross_edge_counts.items():
        graph.add_edge(
            left,
            right,
            weight=int(max(1, count)),
            edge_count=int(count),
            span_weight=float(cross_edge_weights[(left, right)]),
            synthetic=False,
        )

    components = list(nx.connected_components(graph))
    synthetic_rows: list[dict[str, int | float]] = []
    if len(components) > 1:
        component_centroids = []
        for comp_id, members in enumerate(components):
            comp_df = summary[summary["atomic_group_id"].isin(members)]
            component_centroids.append(
                (
                    comp_id,
                    float(comp_df["latitude"].mean()),
                    float(comp_df["longitude"].mean()),
                    list(members),
                )
            )

        centroid_graph = nx.Graph()
        for comp_id, lat, lon, _members in component_centroids:
            centroid_graph.add_node(comp_id, latitude=lat, longitude=lon)
        for idx, (_, lat_a, lon_a, _members_a) in enumerate(component_centroids):
            for jdx in range(idx + 1, len(component_centroids)):
                _, lat_b, lon_b, _members_b = component_centroids[jdx]
                distance = float(math.hypot(lat_a - lat_b, lon_a - lon_b))
                centroid_graph.add_edge(idx, jdx, distance=distance)

        mst_edges = nx.minimum_spanning_tree(centroid_graph, weight="distance").edges()
        for comp_left, comp_right in mst_edges:
            members_left = component_centroids[comp_left][3]
            members_right = component_centroids[comp_right][3]
            node_left, node_right = _choose_component_bridge_nodes(summary, members_left, members_right)
            if not graph.has_edge(node_left, node_right):
                graph.add_edge(
                    node_left,
                    node_right,
                    weight=SCAFFOLD_WEIGHT,
                    edge_count=0,
                    span_weight=0.0,
                    synthetic=True,
                )
                synthetic_rows.append(
                    {
                        "atomic_group_u": node_left,
                        "atomic_group_v": node_right,
                        "weight": SCAFFOLD_WEIGHT,
                    }
                )

    component_count = nx.number_connected_components(graph)
    log(
        f"[ATOMIC_GRAPH] atomic nodes={graph.number_of_nodes()} edges={graph.number_of_edges()} "
        f"components={component_count} synthetic_added={len(synthetic_rows)}; took {perf_counter() - t0:.2f}s"
    )
    return graph, pd.DataFrame(synthetic_rows)


def partition_atomic_graph(graph: nx.Graph, summary: pd.DataFrame, target_k: int) -> np.ndarray:
    if target_k <= 0:
        raise ValueError("target_k must be positive")
    if graph.number_of_nodes() < target_k:
        raise RuntimeError(f"Atomic graph has only {graph.number_of_nodes()} nodes; cannot create K={target_k}")

    if graph.number_of_nodes() == target_k:
        membership = np.arange(target_k, dtype=np.int64)
        log(f"[PARTITION] atomic graph already matches K={target_k}")
        return membership

    try:
        import pymetis
    except Exception as exc:  # pragma: no cover - only exercised on unsupported envs
        raise RuntimeError("pymetis is required to run the ETL/line partitioner") from exc

    atomic_ids = sorted(int(node_id) for node_id in graph.nodes())
    id_to_local = {node_id: idx for idx, node_id in enumerate(atomic_ids)}
    local_to_atomic = {idx: node_id for node_id, idx in id_to_local.items()}

    adjacency: list[list[int]] = []
    eweights: list[int] = []
    vweights: list[int] = []
    for local_idx in range(len(atomic_ids)):
        atomic_id = local_to_atomic[local_idx]
        neighbors = []
        for neighbor in graph.neighbors(atomic_id):
            neighbors.append(id_to_local[int(neighbor)])
            edge_weight = int(graph.edges[atomic_id, neighbor].get("weight", 1))
            eweights.append(max(1, edge_weight))
        adjacency.append(neighbors)
        vweights.append(int(graph.nodes[atomic_id].get("weight", 1)))

    log(f"[PARTITION] running pymetis on line/ETL graph for K={target_k} ...")
    t0 = perf_counter()
    result = pymetis.part_graph(
        target_k,
        adjacency=adjacency,
        vweights=vweights,
        eweights=eweights,
        contiguous=False,
    )
    membership = np.asarray(getattr(result, "membership", result[1]), dtype=np.int64)
    if membership.shape[0] != len(atomic_ids):
        raise RuntimeError("Unexpected pymetis membership length")

    atomic_membership = np.empty(len(summary), dtype=np.int64)
    for local_idx, part_id in enumerate(membership):
        atomic_id = local_to_atomic[local_idx]
        atomic_membership[atomic_id] = int(part_id)

    used_parts = sorted(np.unique(atomic_membership).tolist())
    remap = {old_id: new_id for new_id, old_id in enumerate(used_parts)}
    atomic_membership = np.asarray([remap[int(part_id)] for part_id in atomic_membership], dtype=np.int64)

    current_k = len(used_parts)
    if current_k < target_k:
        target_size = float(summary["node_count"].sum()) / float(target_k)
        node_counts = summary["node_count"].to_numpy(np.int64)
        next_part = current_k
        while next_part < target_k:
            donor_candidates = []
            for part_id in range(next_part):
                member_ids = np.where(atomic_membership == part_id)[0]
                if len(member_ids) <= 1:
                    continue
                donor_size = int(node_counts[member_ids].sum())
                donor_candidates.append((donor_size, part_id, member_ids))
            if not donor_candidates:
                raise RuntimeError(
                    f"Unable to expand partition membership from {current_k} to exact K={target_k}; "
                    "all remaining parts contain only one ETL/line group."
                )
            donor_candidates.sort(reverse=True, key=lambda item: item[0])
            donor_size, donor_part, member_ids = donor_candidates[0]
            member_sizes = node_counts[member_ids]
            best_local_idx = int(np.argmin(np.abs(member_sizes.astype(np.float64) - target_size)))
            atomic_id = int(member_ids[best_local_idx])
            atomic_membership[atomic_id] = next_part
            next_part += 1

    sizes = np.bincount(atomic_membership, weights=summary["node_count"].to_numpy(np.int64), minlength=target_k)
    log(
        f"[PARTITION] done in {perf_counter() - t0:.2f}s | "
        f"node-weighted sizes min/mean/max={int(sizes.min())}/{float(sizes.mean()):.1f}/{int(sizes.max())}"
    )
    return atomic_membership


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create ETL/line-aware coarse datasets for legacy ignition benchmarks without modifying the old coarsening code."
    )
    parser.add_argument("--v3-root", type=Path, default=DEFAULT_V3_GRAPH_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--modeling-root", type=Path, default=DEFAULT_MODELING_ROOT)
    parser.add_argument("--adapter-root", type=Path, default=None)
    parser.add_argument("--coarse-dir", type=Path, default=None)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--link-mode", choices=("auto", "symlink", "hardlink", "copy"), default="auto")
    parser.add_argument("--force-refresh-adapter", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_layout(args.modeling_root)
    adapter_root = args.adapter_root or (layout.adapters_root / "full_graph_v3_legacy")
    coarse_dir = args.coarse_dir or (layout.coarse_root / f"coarse_line_etl_k{args.k:03d}")
    ensure_dir(coarse_dir)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "strategy": "etl_line_atomic_graph_partition",
        "k": int(args.k),
        "v3_root": str(Path(args.v3_root)),
        "adapter_root": str(Path(adapter_root)),
        "coarse_dir": str(Path(coarse_dir)),
        "data_root": str(Path(args.data_root)),
        "max_events": int(args.max_events) if args.max_events is not None else None,
    }
    write_json(coarse_dir / "run_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    if args.plan_only:
        return 0

    if nx is None or torch is None or Data is object:
        raise RuntimeError(
            "Execution requires networkx, torch, and torch_geometric in the active environment. "
            "Use a fully provisioned Python environment with the graph dependencies installed."
        )

    adapter_manifest_path = Path(adapter_root) / "adapter_manifest.json"
    adapter_ready = (
        not args.force_refresh_adapter
        and adapter_manifest_path.exists()
        and (Path(adapter_root) / "metadata.pkl").exists()
        and (Path(adapter_root) / "graphs").exists()
    )
    if adapter_ready:
        adapter_manifest = json.loads(adapter_manifest_path.read_text(encoding="utf-8"))
        log(f"[ADAPTER] reusing existing legacy adapter at {adapter_root}")
    else:
        adapter_manifest = build_legacy_processed_graphs_view(
            args.v3_root,
            adapter_root,
            link_mode=args.link_mode,
            force_refresh=args.force_refresh_adapter,
        )
        log(f"[ADAPTER] built legacy adapter at {adapter_root}")
    write_json(coarse_dir / "adapter_manifest.json", adapter_manifest)

    meta = load_dict(Path(adapter_root) / "metadata.pkl")
    edge_index_path = Path(adapter_root) / "edge_index_shared.npy"
    edge_attr_path = Path(adapter_root) / "edge_features_shared.npy"
    node_names_path = Path(adapter_root) / "node_feature_names.txt"
    edge_names_path = Path(adapter_root) / "edge_feature_names.txt"
    graphs_dir = Path(adapter_root) / "graphs"
    graph_files = sorted(graphs_dir.glob("graph_*.npy"))
    if args.max_events is not None:
        graph_files = graph_files[: int(args.max_events)]
    if not graph_files:
        raise FileNotFoundError(f"No graph files found in {graphs_dir}")

    edge_index = np.load(edge_index_path)
    edge_attr = np.load(edge_attr_path)
    log(f"[LOAD] edge_index shape={edge_index.shape} ({human_mem(edge_index.nbytes)})")
    log(f"[LOAD] edge_attr shape={edge_attr.shape} ({human_mem(edge_attr.nbytes)})")

    sample_graph = np.load(graph_files[0], allow_pickle=True).item()
    x0 = np.asarray(sample_graph["node_features"])
    num_nodes = int(x0.shape[0])
    node_names = load_names(
        x0.shape[1],
        node_names_path,
        meta,
        "node_feature_names" if "node_feature_names" in meta else "feature_names",
        "node_feat",
    )
    edge_names = load_names(edge_attr.shape[1], edge_names_path, meta, "edge_feature_names", "edge_feat")
    if all(name.startswith("edge_feat_") for name in edge_names) and edge_attr.shape[1] == len(DEFAULT_EDGE_NAMES):
        edge_names = DEFAULT_EDGE_NAMES[:]

    structures = pd.read_csv(
        Path(args.data_root) / "clean_structure.csv",
        usecols=[
            "etgis_id",
            "structure_no",
            "sap_func_loc_no",
            "host_tline_nm",
            "guest_etl1",
            "guest_etl2",
            "guest_etl3",
            "latitude",
            "longitude",
        ],
    )
    atomic_by_node, atomic_summary = derive_atomic_groups(structures, num_nodes)
    atomic_graph, synthetic_edges = build_atomic_graph(edge_index, edge_attr, atomic_by_node, atomic_summary, edge_names)
    atomic_membership = partition_atomic_graph(atomic_graph, atomic_summary, args.k)
    node_to_part = atomic_membership[atomic_by_node]
    groups = aggregate_partition_indices(node_to_part, args.k)

    np.save(coarse_dir / "node_to_part.npy", node_to_part)
    atomic_summary = atomic_summary.copy()
    atomic_summary["partition_id"] = atomic_membership
    atomic_summary.to_csv(coarse_dir / "atomic_group_manifest.csv", index=False)
    synthetic_edges.to_csv(coarse_dir / "atomic_graph_synthetic_edges.csv", index=False)

    edge_weight_idx = edge_names.index(WEIGHT_FIELD) if WEIGHT_FIELD in edge_names else None
    edge_index_coarse, edge_attr_coarse = build_superedges(edge_index, edge_attr, node_to_part, edge_weight_idx)
    x_static_coarse = aggregate_static_features(x0, node_names, groups)

    torch.save(edge_index_coarse, coarse_dir / "edge_index_coarse.pt")
    if edge_attr_coarse is not None:
        torch.save(edge_attr_coarse, coarse_dir / "edge_attr_coarse.pt")
    torch.save(torch.tensor(x_static_coarse, dtype=torch.float32), coarse_dir / "x_static.pt")

    connected_edges = []
    synthetic_mask = []
    for left, right, data in atomic_graph.edges(data=True):
        left_part = int(atomic_membership[left])
        right_part = int(atomic_membership[right])
        if left_part == right_part:
            continue
        connected_edges.append((left_part, right_part))
        synthetic_mask.append(bool(data.get("synthetic", False)))
    if connected_edges:
        edge_index_connected = torch.tensor(np.asarray(connected_edges, dtype=np.int64).T, dtype=torch.long)
    else:
        edge_index_connected = torch.empty((2, 0), dtype=torch.long)
    torch.save(edge_index_connected, coarse_dir / "edge_index_connected.pt")
    np.save(coarse_dir / "edge_synthetic_mask.npy", np.asarray(synthetic_mask, dtype=bool))

    partition_summary = {
        "k": int(args.k),
        "num_nodes": num_nodes,
        "num_graphs": len(graph_files),
        "num_atomic_groups": int(len(atomic_summary)),
        "num_unique_etl": int(atomic_summary["etl_key"].nunique(dropna=True)),
        "num_unique_lines": int(atomic_summary["line_key"].nunique(dropna=True)),
        "partition_sizes": np.bincount(node_to_part, minlength=args.k).astype(int).tolist(),
        "atomic_group_sizes": atomic_summary[["atomic_group_id", "node_count", "partition_id"]].to_dict(orient="records"),
    }
    write_json(coarse_dir / "partition_summary.json", partition_summary)

    coarsen_meta = {
        "K": int(args.k),
        "requested_K": int(args.k),
        "random_seed": 13,
        "weight_field": WEIGHT_FIELD if WEIGHT_FIELD in edge_names else "uniform_1",
        "node_feature_names": node_names,
        "edge_feature_names": edge_names,
        "edge_index_coarse_shape": [int(edge_index_coarse.shape[0]), int(edge_index_coarse.shape[1])],
        "partition_strategy": "etl_line_atomic_graph_partition",
        "num_atomic_groups": int(len(atomic_summary)),
        "saved_edge_index_connected": True,
    }
    with open(coarse_dir / "coarsen_metadata.pkl", "wb") as handle:
        pickle.dump(coarsen_meta, handle)

    out_dir = coarse_dir / "events"
    ensure_dir(out_dir)
    progress_path = coarse_dir / "progress.json"
    progress = load_json(progress_path) if not args.no_resume else {}
    done_files = set(progress.get("done_files", []))
    if args.no_resume:
        done_files = set()

    dyn_mask = np.asarray([is_dynamic(name) for name in node_names], dtype=bool)
    new_files = 0
    t_events = perf_counter()
    for idx, graph_path in enumerate(graph_files, start=1):
        out_path = out_dir / f"{graph_path.stem}.pt"
        if not args.no_resume and (graph_path.name in done_files or out_path.exists()):
            continue
        if idx == 1 or idx % 50 == 0 or idx == len(graph_files):
            log(f"[EVENTS] processing {idx}/{len(graph_files)} -> {graph_path.name}")

        graph = np.load(graph_path, allow_pickle=True).item()
        x = np.asarray(graph["node_features"])
        x_dyn = aggregate_dynamic_features(x, node_names, groups)
        x_coarse = np.asarray(x_static_coarse, dtype=np.float32).copy()
        x_coarse[:, dyn_mask] = x_dyn[:, dyn_mask]
        x_tensor = torch.tensor(x_coarse, dtype=torch.float32)

        y_value = None
        ignition_labels = graph.get("ignition_labels")
        if ignition_labels is None:
            ignition_labels = graph.get("failure_labels")
        if ignition_labels is not None:
            ignition_labels = np.asarray(ignition_labels).reshape(-1)
            if ignition_labels.sum() == 1:
                fine_idx = int(np.argmax(ignition_labels))
                y_value = int(node_to_part[fine_idx])
        if y_value is None:
            fine_idx = graph.get("ignited_node_id")
            if fine_idx is None:
                fine_idx = graph.get("failed_node_id")
            if fine_idx is not None:
                y_value = int(node_to_part[int(fine_idx)])

        metadata = graph.get("metadata", {})
        event_ts = (
            metadata.get("event_timestamp")
            or metadata.get("event_ts")
            or graph.get("ignition_timestamp")
            or graph.get("failure_timestamp", "")
        )
        row_idx = metadata.get("row_idx")
        if row_idx is None:
            row_idx = metadata.get("__row_idx")
        if row_idx is None:
            row_idx = graph.get("source_row", -1)

        data = Data(
            x=x_tensor,
            edge_index=edge_index_coarse,
            edge_attr=edge_attr_coarse,
            y=(torch.tensor([y_value], dtype=torch.long) if y_value is not None else None),
        )
        data.event_ts = str(event_ts) if event_ts is not None else ""
        data.row_idx = int(row_idx) if row_idx is not None else -1
        data.source_graph = graph_path.name

        tmp_path = out_path.with_suffix(".pt.tmp")
        torch.save(data, tmp_path)
        os.replace(tmp_path, out_path)

        done_files.add(graph_path.name)
        new_files += 1
        if new_files % CHECKPOINT_EVERY == 0:
            save_json(progress_path, {"done_files": sorted(done_files)})
            log(f"[EVENTS][CKPT] saved progress after {new_files} new events")

    save_json(progress_path, {"done_files": sorted(done_files)})
    log(f"[DONE] ETL/line-aware ignition coarse dataset ready at {coarse_dir}")
    log(f"[DONE] events new={new_files} total={len(done_files)} took {perf_counter() - t_events:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
