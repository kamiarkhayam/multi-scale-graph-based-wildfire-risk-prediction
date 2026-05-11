from __future__ import annotations

import argparse
import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from workspace_utils import (
    DEFAULT_V3_GRAPH_ROOT,
    ensure_dir,
    link_or_copy,
    write_json,
)


SHARED_ASSET_NAMES = (
    "edge_index_shared.npy",
    "edge_features_shared.npy",
    "edge_index_augmented.npy",
    "edge_features_augmented.npy",
    "edge_is_inferred.npy",
    "edge_inferred_kind.npy",
    "edge_features_schema.json",
    "metadata_connectivity_v2.pkl",
    "node_features_baseline.npy",
    "shared_manifest.json",
)


_SHARD_PATTERN = re.compile(r"shard_(\d+)")
_GRAPH_PATTERN = re.compile(r"graph_(\d+)\.npy$")


@dataclass(frozen=True)
class GraphRecord:
    global_index: int
    shard_id: int
    shard_graph_index: int
    source_path: Path


def _parse_numeric_suffix(pattern: re.Pattern[str], value: str, kind: str) -> int:
    match = pattern.search(value)
    if match is None:
        raise ValueError(f"Unable to parse {kind} from {value}")
    return int(match.group(1))


def iter_graph_records(v3_root: Path) -> list[GraphRecord]:
    shards_root = Path(v3_root) / "shards"
    if not shards_root.exists():
        raise FileNotFoundError(f"Missing shards directory: {shards_root}")

    raw_records: list[tuple[int, int, Path]] = []
    for shard_dir in sorted(shards_root.glob("shard_*")):
        graphs_dir = shard_dir / "graphs"
        if not graphs_dir.exists():
            continue
        shard_id = _parse_numeric_suffix(_SHARD_PATTERN, shard_dir.name, "shard id")
        for graph_path in sorted(graphs_dir.glob("graph_*.npy")):
            graph_idx = _parse_numeric_suffix(_GRAPH_PATTERN, graph_path.name, "graph index")
            raw_records.append((shard_id, graph_idx, graph_path))

    return [
        GraphRecord(
            global_index=global_idx,
            shard_id=shard_id,
            shard_graph_index=graph_idx,
            source_path=graph_path,
        )
        for global_idx, (shard_id, graph_idx, graph_path) in enumerate(raw_records)
    ]


def _read_first_existing_json(paths: Iterable[Path]) -> dict | None:
    for path in paths:
        if path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
    return None


def _load_sample_graph(graph_path: Path) -> dict:
    graph = np.load(graph_path, allow_pickle=True).item()
    if not isinstance(graph, dict):
        raise TypeError(f"Expected dict payload in {graph_path}, found {type(graph).__name__}")
    return graph


def _load_node_feature_names(v3_root: Path, records: list[GraphRecord]) -> list[str]:
    candidate_paths = []
    for record in records:
        candidate_paths.append(
            Path(v3_root)
            / "shards"
            / f"shard_{record.shard_id:04d}"
            / "features_manifest.json"
        )
    manifest = _read_first_existing_json(candidate_paths)
    if manifest and isinstance(manifest.get("node_feature_names"), list):
        return list(manifest["node_feature_names"])
    return []


def _load_edge_feature_names(shared_dir: Path) -> list[str]:
    schema_path = shared_dir / "edge_features_schema.json"
    if schema_path.exists():
        with open(schema_path, "r", encoding="utf-8") as handle:
            schema = json.load(handle)
        columns = schema.get("columns")
        if isinstance(columns, list):
            return list(columns)
    return []


def _infer_failure_reason_classes(records: list[GraphRecord]) -> dict[int, str]:
    max_label = -1
    for record in records:
        graph = _load_sample_graph(record.source_path)
        label = int(graph.get("failure_reason", -1))
        if label > max_label:
            max_label = label
    if max_label < 0:
        raise ValueError("Unable to infer graph-cause classes from v3 graph payloads")
    return {idx: f"class_{idx}" for idx in range(max_label + 1)}


def build_legacy_processed_graphs_view(
    v3_root: Path,
    adapter_root: Path,
    *,
    link_mode: str = "auto",
    force_refresh: bool = False,
    expected_node_features: int | None = 44,
    num_classes: int | None = None,
) -> dict:
    v3_root = Path(v3_root)
    adapter_root = Path(adapter_root)
    shared_dir = v3_root / "shared"
    graphs_dir = adapter_root / "graphs"

    records = iter_graph_records(v3_root)
    if not records:
        raise FileNotFoundError(f"No graph files found under {v3_root / 'shards'}")

    ensure_dir(adapter_root)
    ensure_dir(graphs_dir)

    sample_graph = _load_sample_graph(records[0].source_path)
    node_features = np.asarray(sample_graph["node_features"])
    num_nodes, observed_node_features = node_features.shape
    if expected_node_features is not None and observed_node_features != expected_node_features:
        raise ValueError(
            f"Sample graph has {observed_node_features} node features; expected {expected_node_features}"
        )

    node_feature_names = _load_node_feature_names(v3_root, records)
    if not node_feature_names:
        node_feature_names = [f"node_feat_{idx}" for idx in range(observed_node_features)]

    edge_feature_names = _load_edge_feature_names(shared_dir)
    if not edge_feature_names:
        edge_feature_names = [f"edge_feat_{idx}" for idx in range(11)]

    edge_index = np.load(shared_dir / "edge_index_shared.npy")
    edge_features = np.load(shared_dir / "edge_features_shared.npy")

    for asset_name in SHARED_ASSET_NAMES:
        asset_path = shared_dir / asset_name
        if asset_path.exists():
            link_or_copy(asset_path, adapter_root / asset_name, mode=link_mode, overwrite=force_refresh)

    node_names_path = adapter_root / "node_feature_names.txt"
    edge_names_path = adapter_root / "edge_feature_names.txt"
    with open(node_names_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(node_feature_names) + "\n")
    with open(edge_names_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(edge_feature_names) + "\n")

    linked_graphs = []
    for record in records:
        target_name = f"graph_{record.global_index:04d}.npy"
        target_path = graphs_dir / target_name
        action = link_or_copy(
            record.source_path,
            target_path,
            mode=link_mode,
            overwrite=force_refresh,
        )
        linked_graphs.append(
            {
                "global_index": record.global_index,
                "shard_id": record.shard_id,
                "shard_graph_index": record.shard_graph_index,
                "source_path": str(record.source_path),
                "adapter_path": str(target_path),
                "action": action,
            }
        )

    shared_manifest = _read_first_existing_json([shared_dir / "shared_manifest.json"]) or {}
    if num_classes is None:
        category_mapping = _infer_failure_reason_classes(records)
    else:
        category_mapping = {int(idx): f"class_{idx}" for idx in range(int(num_classes))}

    metadata = {
        "num_nodes": int(num_nodes),
        "num_edges": int(edge_index.shape[1]),
        "num_node_features": int(observed_node_features),
        "num_edge_features": int(edge_features.shape[1]),
        "num_graphs": int(len(records)),
        "feature_names": node_feature_names,
        "node_feature_names": node_feature_names,
        "edge_feature_names": edge_feature_names,
        "category_mapping": category_mapping,
        "v3_root": str(v3_root),
        "shared_dir": str(shared_dir),
        "coverage_summary": shared_manifest.get("coverage_summary"),
        "event_filter_summary": shared_manifest.get("event_filter_summary"),
    }

    with open(adapter_root / "metadata.pkl", "wb") as handle:
        pickle.dump(metadata, handle)

    manifest = {
        "adapter_root": str(adapter_root),
        "v3_root": str(v3_root),
        "shared_dir": str(shared_dir),
        "num_graphs": len(records),
        "num_nodes": int(num_nodes),
        "num_edges": int(edge_index.shape[1]),
        "num_node_features": int(observed_node_features),
        "num_edge_features": int(edge_features.shape[1]),
        "node_feature_names": node_feature_names,
        "edge_feature_names": edge_feature_names,
        "graph_links": linked_graphs,
    }
    write_json(adapter_root / "adapter_manifest.json", manifest)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a legacy-compatible processed_graphs view from the sharded v3 graph output."
    )
    parser.add_argument(
        "--v3-root",
        type=Path,
        default=DEFAULT_V3_GRAPH_ROOT,
        help="Root of the sharded v3 graph output.",
    )
    parser.add_argument(
        "--adapter-root",
        type=Path,
        required=True,
        help="Destination directory for the legacy-compatible processed_graphs view.",
    )
    parser.add_argument(
        "--link-mode",
        choices=("auto", "symlink", "hardlink", "copy"),
        default="auto",
        help="How to materialize graph files and shared assets in the adapter view.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Refresh any existing links/files under the adapter root.",
    )
    parser.add_argument(
        "--expected-node-features",
        type=int,
        default=44,
        help="Optional safety check on node feature width.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help="Optional graph-cause class count override. Defaults to inferring the max failure_reason label from the v3 graphs.",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    manifest = build_legacy_processed_graphs_view(
        args.v3_root,
        args.adapter_root,
        link_mode=args.link_mode,
        force_refresh=args.force_refresh,
        expected_node_features=args.expected_node_features,
        num_classes=args.num_classes,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
