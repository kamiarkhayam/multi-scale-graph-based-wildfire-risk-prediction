"""Materialize the paper's Stage A regional screening datasets.

The daily-anchor corpora store event-level graph snapshots. This script converts
those snapshots into horizon-specific coarse datasets at K=10, 50, and 150 so
graph and non-graph regional screeners can train on the same anchored examples.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from regional_benchmark_utils import (
    DEFAULT_TEMPORAL_DAILY_ROOT,
    build_anchor_splits,
    build_multi_hot,
    build_temporal_coarse_data,
    coarse_key,
    default_temporal_benchmark_v10_layout,
    ensure_dir,
    horizon_dirname,
    horizon_tag,
    load_daily_feature_names,
    load_json,
    load_view_rows,
    load_coarse_components,
    aggregate_anchor_to_coarse,
    maybe_write_manifest,
    parse_horizon_csv,
    parse_k_csv,
    write_json,
    write_jsonl,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Materialize temporal coarse benchmark datasets from the daily-anchor benchmark corpus."
    )
    parser.add_argument("--daily-root", type=Path, default=DEFAULT_TEMPORAL_DAILY_ROOT)
    parser.add_argument("--coarse-dirs", nargs="+", required=True, help="Entries like k010=/path/to/coarse_dir")
    parser.add_argument("--horizons", default="1,3,7,14,30")
    parser.add_argument("--k-values", default="10,50,150")
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def parse_coarse_dir_entries(entries: list[str]) -> dict[int, Path]:
    """Parse repeated ``kNNN=/path`` arguments into a K-to-directory map."""
    out: dict[int, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Expected kNNN=/path entry, got {entry}")
        key, value = entry.split("=", 1)
        digits = "".join(ch for ch in key if ch.isdigit())
        if not digits:
            raise ValueError(f"Could not parse K value from {entry}")
        out[int(digits)] = Path(value)
    return out


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_temporal_benchmark_v10_layout(args.modeling_root)
    coarse_dirs = parse_coarse_dir_entries(args.coarse_dirs)
    horizons = parse_horizon_csv(args.horizons)
    k_values = parse_k_csv(args.k_values)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "daily_root": str(args.daily_root),
        "coarse_dirs": {coarse_key(k): str(v) for k, v in coarse_dirs.items()},
        "horizons": horizons,
        "k_values": k_values,
        "max_events": args.max_events,
        "seed": int(args.seed),
        "layout_root": str(layout.modeling_root),
    }
    maybe_write_manifest(layout.generated_root / "materialize_temporal_coarse_views_v10_manifest.json", manifest)
    print(f"[PLAN] daily_root={args.daily_root}")
    print(f"[PLAN] horizons={horizons} | k_values={k_values}")
    if args.plan_only:
        return 0

    feature_names = load_daily_feature_names(args.daily_root)
    ensure_dir(layout.coarse_datasets_root)

    # Every horizon/K pair becomes one released Stage A dataset directory with
    # event tensors, split manifests, and a dataset manifest for reproducibility.
    for k_value in k_values:
        if k_value not in coarse_dirs:
            raise KeyError(f"Missing coarse dir for K={k_value}")
        coarse = load_coarse_components(coarse_dirs[k_value])
        for horizon_days in horizons:
            dataset_dir = (
                layout.coarse_datasets_root
                / horizon_dirname(horizon_days)
                / f"coarse_{coarse_key(k_value)}"
            )
            events_dir = ensure_dir(dataset_dir / "events")
            view_rows = load_view_rows(args.daily_root, horizon_days=horizon_days, k_value=k_value)
            if args.max_events is not None:
                view_rows = view_rows[: int(args.max_events)]
            split_manifest = build_anchor_splits(view_rows, seed=args.seed)
            event_index_rows: list[dict] = []
            h_tag = horizon_tag(horizon_days)
            label_parts_key = f"part_ids_{coarse_key(k_value)}_{h_tag}"
            label_nodes_key = f"node_ids_{h_tag}"

            for event_id, row in enumerate(tqdm(view_rows, desc=f"materialize h{horizon_days:02d} K={k_value}", leave=False)):
                graph = np.load(row["graph_file"], allow_pickle=True).item()
                node_features = np.asarray(graph["node_features"], dtype=np.float32)
                # Stage A operates on coarse regions, so node-level features are
                # aggregated to the selected partition before training.
                x_coarse = aggregate_anchor_to_coarse(node_features, feature_names, coarse["groups"])

                labels = np.load(row["label_file"], allow_pickle=True)
                positive_part_ids = np.asarray(labels[label_parts_key], dtype=np.int64)
                positive_node_ids = np.asarray(labels[label_nodes_key], dtype=np.int64)
                y_multi = build_multi_hot(positive_part_ids, coarse["num_parts"])

                data = build_temporal_coarse_data(
                    x_coarse=x_coarse,
                    edge_index=coarse["edge_index"],
                    edge_attr=coarse["edge_attr"],
                    y_multi=y_multi,
                    anchor_date=row["anchor_date"],
                    event_id=event_id,
                    positive_part_ids=positive_part_ids,
                    positive_node_count=int(len(positive_node_ids)),
                    graph_file=row["graph_file"],
                    label_file=row["label_file"],
                    meta_file=row["meta_file"],
                )
                event_path = events_dir / f"graph_{event_id:05d}.pt"
                torch.save(data, event_path)
                event_index_rows.append(
                    {
                        "event_id": int(event_id),
                        "anchor_date": row["anchor_date"],
                        "graph_file": row["graph_file"],
                        "label_file": row["label_file"],
                        "meta_file": row["meta_file"],
                        "positive_part_count": int(len(np.unique(positive_part_ids))),
                        "positive_node_count": int(len(np.unique(positive_node_ids))),
                        "horizon_days": int(horizon_days),
                        "k_value": int(k_value),
                        "event_count": int(row.get(f"{h_tag}_event_count", row.get("event_count", len(positive_node_ids)))),
                    }
                )

            write_jsonl(dataset_dir / "event_index.jsonl", event_index_rows)
            write_json(dataset_dir / "split_manifest.json", split_manifest)
            write_json(
                dataset_dir / "dataset_manifest.json",
                {
                    "script": str(Path(__file__).resolve()),
                    "daily_root": str(args.daily_root),
                    "coarse_source_dir": str(coarse_dirs[k_value]),
                    "dataset_dir": str(dataset_dir),
                    "event_count": int(len(event_index_rows)),
                    "horizon_days": int(horizon_days),
                    "k_value": int(k_value),
                    "num_parts": int(coarse["num_parts"]),
                    "num_node_features": int(len(feature_names)),
                    "feature_names": feature_names,
                    "split_manifest": str(dataset_dir / "split_manifest.json"),
                },
            )

            np.save(dataset_dir / "node_to_part.npy", coarse["node_to_part"])
            torch.save(coarse["edge_index"], dataset_dir / "edge_index_connected.pt")
            if coarse["edge_attr"] is not None:
                torch.save(coarse["edge_attr"], dataset_dir / "edge_attr_coarse.pt")
            print(
                f"[V10][MATERIALIZE] horizon={horizon_days}d K={k_value} "
                f"| events={len(event_index_rows)} | dir={dataset_dir}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
