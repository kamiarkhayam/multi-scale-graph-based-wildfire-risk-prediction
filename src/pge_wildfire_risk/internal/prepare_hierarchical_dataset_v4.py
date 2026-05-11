from __future__ import annotations

import argparse
import json
import pickle
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from tqdm import tqdm

from hierarchical_v4_utils import (
    default_hierarchical_layout,
    maybe_write_manifest,
    write_jsonl,
)
from workspace_utils import DATA_PROCESSING_ROOT, DEFAULT_V3_GRAPH_ROOT, ensure_dir
from v3_sharded_graph_adapter import build_legacy_processed_graphs_view


DEFAULT_V3_MODELING_ROOT = DATA_PROCESSING_ROOT / "modeling_v3"


@dataclass(frozen=True)
class LocalTemplate:
    key: tuple[int, ...]
    node_ids: np.ndarray
    global_to_local: np.ndarray
    edge_index: torch.Tensor
    edge_attr: torch.Tensor | None


def safe_torch_load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _graph_idx_from_path(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare a v4 fine-stage dataset of local reranking subgraphs derived from the full v3 event graphs."
    )
    parser.add_argument("--v3-root", type=Path, default=DEFAULT_V3_GRAPH_ROOT)
    parser.add_argument(
        "--adapter-root",
        type=Path,
        default=DEFAULT_V3_MODELING_ROOT / "adapters" / "full_graph_v3_legacy",
    )
    parser.add_argument(
        "--coarse-dir",
        type=Path,
        required=True,
        help="Existing coarse dataset directory, e.g. modeling_v3/coarse_datasets/coarse_k150",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination fine-stage dataset root. Defaults under modeling_v4/datasets.",
    )
    parser.add_argument("--part-hops", type=int, default=1, help="How many coarse hops to include around the true partition during training.")
    parser.add_argument("--link-mode", choices=("auto", "symlink", "hardlink", "copy"), default="auto")
    parser.add_argument("--force-refresh-adapter", action="store_true")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def _default_output_dir(coarse_dir: Path, part_hops: int) -> Path:
    layout = default_hierarchical_layout()
    return layout.datasets_root / f"{coarse_dir.name}_local_h{part_hops}"


def load_shared_arrays(adapter_root: Path) -> tuple[np.ndarray, np.ndarray]:
    edge_index = np.load(Path(adapter_root) / "edge_index_shared.npy")
    edge_attr = np.load(Path(adapter_root) / "edge_features_shared.npy")
    return edge_index.astype(np.int64), edge_attr.astype(np.float32)


def _to_numpy_edge_index(edge_index_obj) -> np.ndarray:
    if isinstance(edge_index_obj, torch.Tensor):
        edge_index = edge_index_obj.cpu().numpy()
    else:
        edge_index = np.asarray(edge_index_obj)
    edge_index = edge_index.astype(np.int64)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"Expected edge_index with shape (2, E); got {edge_index.shape}")
    return edge_index


def _project_node_edges_to_part_edges(edge_index: np.ndarray, node_to_part: np.ndarray, num_parts: int) -> np.ndarray:
    if edge_index.size == 0:
        return np.empty((2, 0), dtype=np.int64)
    max_node_id = int(edge_index.max())
    if max_node_id >= int(node_to_part.shape[0]):
        raise ValueError(
            f"Node-level coarse edge index references node id {max_node_id}, "
            f"but node_to_part only has {node_to_part.shape[0]} nodes"
        )

    src_parts = node_to_part[edge_index[0]]
    dst_parts = node_to_part[edge_index[1]]
    non_self = src_parts != dst_parts
    if not np.any(non_self):
        return np.empty((2, 0), dtype=np.int64)

    part_pairs = np.stack([src_parts[non_self], dst_parts[non_self]], axis=1).astype(np.int64, copy=False)
    if part_pairs.size == 0:
        return np.empty((2, 0), dtype=np.int64)
    part_pairs.sort(axis=1)
    part_pairs = np.unique(part_pairs, axis=0)

    if part_pairs.size and int(part_pairs.max()) >= num_parts:
        raise ValueError(
            f"Projected part edge index has max part id {int(part_pairs.max())}, "
            f"which exceeds num_parts={num_parts}"
        )
    return part_pairs.T.astype(np.int64, copy=False)


def load_coarse_graph(coarse_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    node_to_part = np.load(Path(coarse_dir) / "node_to_part.npy").astype(np.int64)
    edge_index_path = Path(coarse_dir) / "edge_index_connected.pt"
    if not edge_index_path.exists():
        edge_index_path = Path(coarse_dir) / "edge_index_coarse.pt"
    edge_index = _to_numpy_edge_index(safe_torch_load(edge_index_path))
    with open(Path(coarse_dir) / "coarsen_metadata.pkl", "rb") as handle:
        metadata = pickle.load(handle)
    num_parts = int(metadata["K"])
    if int(node_to_part.max()) >= num_parts:
        raise ValueError(
            f"node_to_part max id {int(node_to_part.max())} is inconsistent with num_parts={num_parts}"
        )

    # Some coarse datasets save a "connected" edge file on full-node ids rather than part ids.
    # Project those edges down to part adjacency so hop neighborhoods operate in partition space.
    if edge_index.size and int(edge_index.max()) >= num_parts:
        edge_index = _project_node_edges_to_part_edges(edge_index, node_to_part, num_parts)
    return node_to_part, edge_index, num_parts


def compute_part_hop_sets(edge_index: np.ndarray, num_parts: int, hops: int) -> dict[int, tuple[int, ...]]:
    adjacency = [set() for _ in range(num_parts)]
    for src, dst in edge_index.T:
        src_i = int(src)
        dst_i = int(dst)
        if src_i == dst_i:
            continue
        if src_i < 0 or src_i >= num_parts or dst_i < 0 or dst_i >= num_parts:
            raise ValueError(
                f"Part edge ({src_i}, {dst_i}) is out of range for num_parts={num_parts}"
            )
        adjacency[src_i].add(dst_i)
        adjacency[dst_i].add(src_i)

    part_sets: dict[int, tuple[int, ...]] = {}
    for part in range(num_parts):
        visited = {part}
        frontier = deque([(part, 0)])
        while frontier:
            current, dist = frontier.popleft()
            if dist >= hops:
                continue
            for nbr in adjacency[current]:
                if nbr in visited:
                    continue
                visited.add(nbr)
                frontier.append((nbr, dist + 1))
        part_sets[part] = tuple(sorted(visited))
    return part_sets


class LocalTemplateCache:
    def __init__(
        self,
        *,
        node_to_part: np.ndarray,
        full_edge_index: np.ndarray,
        full_edge_attr: np.ndarray | None,
        part_sets: dict[int, tuple[int, ...]],
    ) -> None:
        self.node_to_part = node_to_part
        self.full_edge_index = full_edge_index
        self.full_edge_attr = full_edge_attr
        self.part_sets = part_sets
        self.num_nodes = int(node_to_part.shape[0])
        self.part_to_nodes = {
            part: np.flatnonzero(node_to_part == part).astype(np.int64)
            for part in sorted(set(int(x) for x in np.unique(node_to_part)))
        }
        self._cache: dict[tuple[int, ...], LocalTemplate] = {}

    def template_for_center(self, center_part: int) -> LocalTemplate:
        return self.template_for_parts(self.part_sets[int(center_part)])

    def template_for_parts(self, parts: tuple[int, ...]) -> LocalTemplate:
        key = tuple(sorted(set(int(part) for part in parts)))
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        node_blocks = [self.part_to_nodes[part] for part in key if part in self.part_to_nodes]
        if not node_blocks:
            raise ValueError(f"No nodes found for parts {key}")
        node_ids = np.unique(np.concatenate(node_blocks))
        global_to_local = np.full(self.num_nodes, -1, dtype=np.int64)
        global_to_local[node_ids] = np.arange(node_ids.shape[0], dtype=np.int64)

        src = self.full_edge_index[0]
        dst = self.full_edge_index[1]
        src_local = global_to_local[src]
        dst_local = global_to_local[dst]
        edge_mask = (src_local >= 0) & (dst_local >= 0)
        local_edge_index = np.stack([src_local[edge_mask], dst_local[edge_mask]], axis=0)
        edge_index_tensor = torch.from_numpy(local_edge_index).long()

        edge_attr_tensor = None
        if self.full_edge_attr is not None:
            edge_attr_tensor = torch.from_numpy(self.full_edge_attr[edge_mask]).float()

        template = LocalTemplate(
            key=key,
            node_ids=node_ids,
            global_to_local=global_to_local,
            edge_index=edge_index_tensor,
            edge_attr=edge_attr_tensor,
        )
        self._cache[key] = template
        return template


def build_fine_dataset(
    *,
    v3_root: Path,
    adapter_root: Path,
    coarse_dir: Path,
    output_dir: Path,
    part_hops: int,
    link_mode: str,
    force_refresh_adapter: bool,
    max_events: int | None,
) -> dict:
    adapter_manifest_path = Path(adapter_root) / "adapter_manifest.json"
    if force_refresh_adapter or not adapter_manifest_path.exists() or not (Path(adapter_root) / "graphs").exists():
        build_legacy_processed_graphs_view(
            v3_root,
            adapter_root,
            link_mode=link_mode,
            force_refresh=force_refresh_adapter,
        )
    else:
        with open(adapter_manifest_path, "r", encoding="utf-8") as handle:
            json.load(handle)

    ensure_dir(output_dir)
    events_dir = ensure_dir(output_dir / "events")

    node_to_part, coarse_edge_index, num_parts = load_coarse_graph(coarse_dir)
    full_edge_index, full_edge_attr = load_shared_arrays(adapter_root)
    part_sets = compute_part_hop_sets(coarse_edge_index, num_parts, part_hops)
    templates = LocalTemplateCache(
        node_to_part=node_to_part,
        full_edge_index=full_edge_index,
        full_edge_attr=full_edge_attr,
        part_sets=part_sets,
    )

    graph_files = sorted((Path(adapter_root) / "graphs").glob("graph_*.npy"))
    if max_events is not None:
        graph_files = graph_files[: max_events]

    event_rows: list[dict] = []
    template_sizes: list[int] = []
    template_edges: list[int] = []

    for graph_path in tqdm(graph_files, desc="Preparing fine-stage events"):
        graph_idx = _graph_idx_from_path(graph_path)
        graph_payload = np.load(graph_path, allow_pickle=True).item()
        failed_node_id = int(graph_payload["failed_node_id"])
        true_part = int(node_to_part[failed_node_id])
        template = templates.template_for_center(true_part)
        local_target = int(template.global_to_local[failed_node_id])
        if local_target < 0:
            raise ValueError(f"Failed node {failed_node_id} not present in template for part {true_part}")

        local_x = torch.from_numpy(np.asarray(graph_payload["node_features"])[template.node_ids]).float()
        data = Data(
            x=local_x,
            edge_index=template.edge_index.clone(),
            y=torch.tensor([local_target], dtype=torch.long),
        )
        if template.edge_attr is not None:
            data.edge_attr = template.edge_attr.clone()

        data.graph_y = torch.tensor([int(graph_payload["failure_reason"])], dtype=torch.long)
        data.graph_idx = int(graph_idx)
        data.coarse_y = torch.tensor([true_part], dtype=torch.long)
        data.failed_node_global = torch.tensor([failed_node_id], dtype=torch.long)
        data.global_node_ids = torch.from_numpy(template.node_ids).long()
        data.candidate_parts = torch.tensor(template.key, dtype=torch.long)
        data.event_ts = str(graph_payload.get("failure_timestamp", ""))

        torch.save(data, events_dir / f"graph_{graph_idx:04d}.pt")

        event_rows.append(
            {
                "graph_idx": graph_idx,
                "graph_file": str(graph_path),
                "event_file": str(events_dir / f"graph_{graph_idx:04d}.pt"),
                "failure_timestamp": str(graph_payload.get("failure_timestamp", "")),
                "failure_reason": int(graph_payload["failure_reason"]),
                "failed_node_id": failed_node_id,
                "coarse_part": true_part,
                "template_parts": list(template.key),
                "local_num_nodes": int(template.node_ids.shape[0]),
                "local_num_edges": int(template.edge_index.shape[1]),
            }
        )
        template_sizes.append(int(template.node_ids.shape[0]))
        template_edges.append(int(template.edge_index.shape[1]))

    event_index_path = output_dir / "event_index.jsonl"
    write_jsonl(event_index_path, event_rows)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "v3_root": str(v3_root),
        "adapter_root": str(adapter_root),
        "coarse_dir": str(coarse_dir),
        "output_dir": str(output_dir),
        "num_events": len(event_rows),
        "num_parts": num_parts,
        "part_hops": int(part_hops),
        "avg_local_nodes": float(np.mean(template_sizes)) if template_sizes else 0.0,
        "avg_local_edges": float(np.mean(template_edges)) if template_edges else 0.0,
        "max_local_nodes": int(max(template_sizes)) if template_sizes else 0,
        "max_local_edges": int(max(template_edges)) if template_edges else 0,
        "event_index": str(event_index_path),
    }
    maybe_write_manifest(output_dir / "dataset_manifest.json", manifest)
    return manifest


def main() -> int:
    args = build_arg_parser().parse_args()
    output_dir = args.output_dir or _default_output_dir(args.coarse_dir, args.part_hops)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "v3_root": str(args.v3_root),
        "adapter_root": str(args.adapter_root),
        "coarse_dir": str(args.coarse_dir),
        "output_dir": str(output_dir),
        "part_hops": int(args.part_hops),
        "max_events": args.max_events,
    }
    maybe_write_manifest(Path(output_dir) / "dataset_manifest.json", manifest)
    print(f"[PLAN] coarse_dir={args.coarse_dir}")
    print(f"[PLAN] output_dir={output_dir}")
    print(f"[PLAN] part_hops={args.part_hops}")
    if args.plan_only:
        return 0

    final_manifest = build_fine_dataset(
        v3_root=args.v3_root,
        adapter_root=args.adapter_root,
        coarse_dir=args.coarse_dir,
        output_dir=output_dir,
        part_hops=args.part_hops,
        link_mode=args.link_mode,
        force_refresh_adapter=args.force_refresh_adapter,
        max_events=args.max_events,
    )
    print(final_manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
