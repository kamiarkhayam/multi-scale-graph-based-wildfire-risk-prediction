"""Build the failure Stage B local-refinement datasets from Stage A shortlists.

For each event, this script freezes the released K10 -> K50 regional screening
logic, expands the shortlisted K50 regions back to node-level subgraphs, and
writes the local candidate graphs used by the failure Stage B refiner.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from failure_pipeline_paths import (
    DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL,
    DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL,
    DEFAULT_FAILURE_PUB_DAILY_ROOT,
    DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL,
    DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL,
    DEFAULT_FAILURE_PUB_HORIZONS,
    DEFAULT_FAILURE_PUB_SOURCE_ROOT,
    default_failure_publication_pipeline_layout,
    parse_horizon_csv,
    pipeline_name_slug,
    predicted_fine_dir,
    write_json,
)
from ignition_common import select_best_run
from prepare_hierarchical_dataset_v4 import LocalTemplateCache, compute_part_hop_sets
from regional_benchmark_utils import (
    TemporalCoarseDataset,
    apply_feature_cleanup_and_scale,
    compute_feature_scaler,
    coarse_key,
    ensure_dir,
    flatten_part_rows,
    horizon_tag,
    predict_child_to_parent,
)
from temporal_teacher_v12_utils import source_coarse_dataset_dir
from train_regional_screeners import (
    _predict_probs,
    build_neural_model,
    predict_tree_probs,
    reshape_flat_probs,
)


TREE_MODEL_KINDS = {"xgboost", "catboost", "ngboost", "balanced_rf"}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build fresh predicted fine datasets for the frozen failure publication pipeline."
    )
    parser.add_argument("--daily-root", type=Path, default=DEFAULT_FAILURE_PUB_DAILY_ROOT)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_FAILURE_PUB_SOURCE_ROOT)
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--pipeline-kind", choices=("graph", "baseline"), required=True)
    parser.add_argument("--graph-k10-model", default=DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL)
    parser.add_argument("--graph-k50-model", default=DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL)
    parser.add_argument("--baseline-k10-model", default=DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL)
    parser.add_argument("--baseline-k50-model", default=DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL)
    parser.add_argument("--selection-metric", default="pr_auc")
    parser.add_argument("--horizons", default="30,14,7,3,1")
    parser.add_argument("--topk10", type=int, default=5)
    parser.add_argument("--topk50", type=int, default=3)
    parser.add_argument("--part-hops", type=int, default=0)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def _load_shared_arrays(daily_root: Path) -> tuple[np.ndarray, np.ndarray | None]:
    shared_dir = Path(daily_root) / "shared"
    edge_index = np.load(shared_dir / "edge_index_shared.npy").astype(np.int64)
    edge_attr = None
    edge_attr_path = shared_dir / "edge_features_shared.npy"
    if edge_attr_path.exists():
        edge_attr = np.load(edge_attr_path).astype(np.float32)
    return edge_index, edge_attr


def _topk_parts(probs: np.ndarray, topk: int) -> tuple[int, ...]:
    order = np.argsort(-np.asarray(probs, dtype=np.float32), kind="stable")
    chosen = order[: max(1, min(int(topk), order.size))]
    return tuple(sorted(int(x) for x in np.unique(chosen)))


def _subset_rows_with_split_manifest(
    dataset: TemporalCoarseDataset,
    max_events: int | None,
) -> tuple[list[dict], dict]:
    """Keep train/val/test bookkeeping aligned after optional event subsetting."""
    split_manifest = dataset.split_manifest
    train_idx = [int(idx) for idx in split_manifest["train_indices"] if int(idx) < len(dataset)]
    val_idx = [int(idx) for idx in split_manifest["val_indices"] if int(idx) < len(dataset)]
    test_idx = [int(idx) for idx in split_manifest["test_indices"] if int(idx) < len(dataset)]
    if max_events is not None:
        per_split_limit = max(1, int(max_events))
        train_idx = train_idx[: min(per_split_limit, len(train_idx))]
        val_idx = val_idx[: min(per_split_limit, len(val_idx))]
        test_idx = test_idx[: min(per_split_limit, len(test_idx))]

    selected_indices = train_idx + val_idx + test_idx
    new_index_by_old = {old_idx: new_idx for new_idx, old_idx in enumerate(selected_indices)}
    rows = []
    for idx in selected_indices:
        row = dict(dataset.event_index[idx])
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
        "train_anchor_dates": [rows[new_index_by_old[idx]]["anchor_date"] for idx in train_idx],
        "val_anchor_dates": [rows[new_index_by_old[idx]]["anchor_date"] for idx in val_idx],
        "test_anchor_dates": [rows[new_index_by_old[idx]]["anchor_date"] for idx in test_idx],
    }
    return rows, new_split


def _member_state_lookup(checkpoint: dict) -> list[tuple[str, str, dict]]:
    if isinstance(checkpoint.get("members"), list):
        members = []
        for member in checkpoint["members"]:
            if isinstance(member, dict) and member.get("state_dict") is not None:
                members.append(
                    (
                        str(member.get("name", "member")),
                        str(member.get("kind", checkpoint.get("model_kind", "mgnn"))),
                        member["state_dict"],
                    )
                )
        if members:
            return members
    state_dict = checkpoint.get("state_dict")
    if isinstance(state_dict, dict):
        kind = str(checkpoint.get("model_kind", "mgnn"))
        return [("single", kind, state_dict)]
    return []


def _best_run_for_model(
    source_root: Path,
    *,
    horizon_days: int,
    k_value: int,
    model_kind: str,
    selection_metric: str,
) -> dict:
    runs_dir = (
        Path(source_root)
        / "runs"
        / "temporal_benchmark_v10"
        / f"horizon_{int(horizon_days):02d}d"
        / f"coarse_k{int(k_value):03d}"
    )
    model_kind = str(model_kind).strip().lower()
    if model_kind == "mgnn":
        best_payload = None
        best_score = -float("inf")
        for metrics_path in runs_dir.glob("*/metrics_summary.json"):
            try:
                summary = json_load(metrics_path)
            except Exception:
                continue
            run_dir = metrics_path.parent
            run_name = run_dir.name.lower()
            if bool(summary.get("parent_manifest")) or ("mgnn_hier" in run_name):
                continue
            if str(summary.get("model_kind", "")).strip().lower() != "mgnn":
                continue
            score = summary.get("val_metrics", {}).get(selection_metric)
            if score is None:
                score = summary.get("test_metrics", {}).get(selection_metric)
            try:
                score = float(score)
            except Exception:
                score = -float("inf")
            if np.isnan(score):
                score = -float("inf")
            if score > best_score:
                best_score = score
                best_payload = {
                    "run_dir": str(run_dir),
                    "metrics_path": str(metrics_path),
                    "model_kind": model_kind,
                    "selection_metric": selection_metric,
                    "selection_score": float(score),
                    "summary": summary,
                }
        payload = best_payload
    else:
        payload = select_best_run(runs_dir, model_kind=model_kind, selection_metric=selection_metric)
    if payload is None:
        raise RuntimeError(
            f"No suitable coarse run found for model_kind={model_kind}, horizon={horizon_days}, k={k_value}"
        )
    return payload


def json_load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        import json

        return json.load(handle)


def _load_tree_probs(
    *,
    dataset: TemporalCoarseDataset,
    rows: list[int],
    run_dir: Path,
    model_kind: str,
) -> np.ndarray:
    import pickle

    feature_cleanup = json_load(run_dir / "feature_cleanup_manifest.json")
    keep_indices = list(feature_cleanup["keep_indices"])
    train_idx = list(dataset.split_manifest["train_indices"])
    x_mean, x_std = compute_feature_scaler([dataset.data_list[idx] for idx in train_idx], keep_indices)
    graphs = apply_feature_cleanup_and_scale([dataset.data_list[idx] for idx in rows], keep_indices, x_mean, x_std)
    x_rows, _, _ = flatten_part_rows(graphs)
    with open(run_dir / "model.pkl", "rb") as handle:
        model = pickle.load(handle)
    probs_flat = predict_tree_probs(model, model_kind, x_rows)
    return reshape_flat_probs(probs_flat, graphs).astype(np.float32)


def _load_neural_probs(
    *,
    dataset: TemporalCoarseDataset,
    rows: list[int],
    run_dir: Path,
) -> np.ndarray:
    checkpoint = torch.load(run_dir / "model_checkpoint.pt", map_location="cpu", weights_only=False)
    keep_indices = list(checkpoint["keep_indices"])
    x_mean = checkpoint["x_mean"]
    x_std = checkpoint["x_std"]
    graphs = apply_feature_cleanup_and_scale([dataset.data_list[idx] for idx in rows], keep_indices, x_mean, x_std)
    loader = DataLoader(graphs, batch_size=64, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    member_probs: list[np.ndarray] = []
    for _, kind, state_dict in _member_state_lookup(checkpoint):
        model_type = "epd" if kind == "epd" else "gnn"
        model, _ = build_neural_model(
            model_type,
            in_dim=len(keep_indices),
            edge_dim=int(checkpoint.get("edge_dim", dataset.edge_dim)),
            hidden_dim=int(checkpoint["config"].get("hidden_dim", 128)),
            layers=int(checkpoint["config"].get("layers", 3)),
            heads=int(checkpoint["config"].get("heads", 4)),
            dropout=float(checkpoint["config"].get("dropout", 0.25)),
            processor_layers=int(checkpoint["config"].get("processor_layers", 3)),
        )
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)
        probs, _ = _predict_probs(
            model,
            loader,
            device=device,
            child_to_parent=None,
            parent_labels=None,
            parent_row_lookup=None,
            num_parts=dataset.num_parts,
        )
        member_probs.append(probs.astype(np.float32))
    return np.mean(np.stack(member_probs, axis=0), axis=0).astype(np.float32)


def _load_stage_scores(
    *,
    source_root: Path,
    dataset: TemporalCoarseDataset,
    rows: list[int],
    horizon_days: int,
    k_value: int,
    model_kind: str,
    selection_metric: str,
) -> tuple[np.ndarray, dict]:
    best = _best_run_for_model(
        source_root,
        horizon_days=horizon_days,
        k_value=k_value,
        model_kind=model_kind,
        selection_metric=selection_metric,
    )
    run_dir = Path(best["run_dir"])
    if str(model_kind).strip().lower() in TREE_MODEL_KINDS:
        probs = _load_tree_probs(dataset=dataset, rows=rows, run_dir=run_dir, model_kind=str(model_kind).strip().lower())
    else:
        probs = _load_neural_probs(dataset=dataset, rows=rows, run_dir=run_dir)
    return probs, {
        "screen_model_name": str(model_kind),
        "screen_run_dir": str(run_dir),
        "selection_metric": str(selection_metric),
        "selection_score": float(best["selection_score"]),
    }


def _pipeline_models(args, pipeline_kind: str) -> tuple[str, str]:
    pipeline_kind = pipeline_name_slug(pipeline_kind)
    if pipeline_kind == "graph":
        return str(args.graph_k10_model), str(args.graph_k50_model)
    return str(args.baseline_k10_model), str(args.baseline_k50_model)


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_failure_publication_pipeline_layout(args.modeling_root)
    horizons = parse_horizon_csv(args.horizons) if args.horizons else list(DEFAULT_FAILURE_PUB_HORIZONS)
    pipeline_kind = pipeline_name_slug(args.pipeline_kind)
    k10_model, k50_model = _pipeline_models(args, pipeline_kind)
    root_manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "tag": args.tag,
        "pipeline_kind": pipeline_kind,
        "source_root": str(args.source_root),
        "daily_root": str(args.daily_root),
        "graph_k10_model": str(args.graph_k10_model),
        "graph_k50_model": str(args.graph_k50_model),
        "baseline_k10_model": str(args.baseline_k10_model),
        "baseline_k50_model": str(args.baseline_k50_model),
        "selection_metric": str(args.selection_metric),
        "horizons": horizons,
        "topk10": int(args.topk10),
        "topk50": int(args.topk50),
        "part_hops": int(args.part_hops),
        "max_events": args.max_events,
    }
    write_json(layout.modeling_root / "build_manifest_plan.json", root_manifest)
    if args.plan_only:
        import json

        print(json.dumps(root_manifest, indent=2))
        return 0

    ensure_dir(layout.modeling_root)
    ensure_dir(layout.slurm_logs_root)
    full_edge_index, full_edge_attr = _load_shared_arrays(args.daily_root)
    horizon_summaries = []

    for horizon_days in horizons:
        k10_dir = source_coarse_dataset_dir(args.source_root, horizon_days, 10)
        k50_dir = source_coarse_dataset_dir(args.source_root, horizon_days, 50)
        k10_dataset = TemporalCoarseDataset(k10_dir)
        k50_dataset = TemporalCoarseDataset(k50_dir)
        dataset_manifest = json_load(k50_dir / "dataset_manifest.json")
        horizon = horizon_tag(horizon_days)
        rows, split_manifest = _subset_rows_with_split_manifest(k50_dataset, args.max_events)

        k10_row_by_event = {int(event_id): idx for idx, event_id in enumerate(k10_dataset.event_ids)}
        k50_row_by_event = {int(event_id): idx for idx, event_id in enumerate(k50_dataset.event_ids)}
        k10_rows = [k10_row_by_event[int(row["event_id"])] for row in rows]
        k50_rows = [k50_row_by_event[int(row["event_id"])] for row in rows]

        # Stage A first screens at K10, then masks the K50 scores so the public
        # Stage B datasets inherit exactly the shortlisted failure regions.
        k10_probs, k10_meta = _load_stage_scores(
            source_root=args.source_root,
            dataset=k10_dataset,
            rows=k10_rows,
            horizon_days=horizon_days,
            k_value=10,
            model_kind=k10_model,
            selection_metric=str(args.selection_metric),
        )
        k50_probs, k50_meta = _load_stage_scores(
            source_root=args.source_root,
            dataset=k50_dataset,
            rows=k50_rows,
            horizon_days=horizon_days,
            k_value=50,
            model_kind=k50_model,
            selection_metric=str(args.selection_metric),
        )

        child_to_parent, parent_manifest = predict_child_to_parent(k50_dir, k10_dir)
        coarse_source_dir = Path(dataset_manifest["coarse_source_dir"])
        node_to_part = np.load(coarse_source_dir / "node_to_part.npy").astype(np.int64)
        coarse_edge_index = torch.load(
            coarse_source_dir / "edge_index_connected.pt", map_location="cpu", weights_only=False
        )
        if isinstance(coarse_edge_index, torch.Tensor):
            coarse_edge_index = coarse_edge_index.cpu().numpy().astype(np.int64)
        part_sets = compute_part_hop_sets(coarse_edge_index, int(dataset_manifest["num_parts"]), int(args.part_hops))
        templates = LocalTemplateCache(
            node_to_part=node_to_part,
            full_edge_index=full_edge_index,
            full_edge_attr=full_edge_attr,
            part_sets=part_sets,
        )

        out_dir = predicted_fine_dir(layout, tag=args.tag, pipeline_kind=pipeline_kind, horizon_days=horizon_days)
        events_dir = ensure_dir(out_dir / "events")
        event_index_rows = []
        template_sizes = []
        candidate_survival = 0
        part_id_key = f"part_ids_{coarse_key(50)}_{horizon}"
        node_id_key = f"node_ids_{horizon}"

        for row_idx, row in enumerate(tqdm(rows, desc=f"Building {pipeline_kind} horizon {horizon_days}d")):
            event_id = int(row["event_id"])
            labels = np.load(row["label_file"], allow_pickle=True)
            positive_parts = np.asarray(labels[part_id_key], dtype=np.int64)
            positive_nodes = np.asarray(labels[node_id_key], dtype=np.int64)
            chosen_k10 = _topk_parts(k10_probs[row_idx], args.topk10)
            allowed_k50 = np.isin(child_to_parent, np.asarray(chosen_k10, dtype=np.int64))
            masked_k50 = np.asarray(k50_probs[row_idx], dtype=np.float32).copy()
            masked_k50[~allowed_k50] = -np.inf
            chosen_parts = _topk_parts(masked_k50, args.topk50)

            expanded_parts = set()
            for part in chosen_parts:
                expanded_parts.update(part_sets[int(part)])
            # The template cache turns shortlisted coarse parts back into one
            # reusable local graph structure per event.
            template = templates.template_for_parts(tuple(sorted(expanded_parts)))

            graph_payload = np.load(row["graph_file"], allow_pickle=True).item()
            local_x = torch.from_numpy(np.asarray(graph_payload["node_features"])[template.node_ids]).float()
            positive_local = np.intersect1d(template.node_ids, positive_nodes, assume_unique=False)
            local_y = np.zeros(template.node_ids.shape[0], dtype=np.float32)
            if positive_local.size:
                local_indices = template.global_to_local[positive_local]
                local_y[local_indices] = 1.0
                candidate_survival += 1

            data = Data(
                x=local_x,
                edge_index=template.edge_index.clone(),
                y=torch.from_numpy(local_y).float(),
            )
            if template.edge_attr is not None:
                data.edge_attr = template.edge_attr.clone()
            data.event_id = int(event_id)
            data.anchor_date = str(row["anchor_date"])
            data.global_node_ids = torch.from_numpy(template.node_ids).long()
            data.candidate_k10_parts = torch.tensor(chosen_k10, dtype=torch.long)
            data.candidate_k50_parts = torch.tensor(tuple(sorted(expanded_parts)), dtype=torch.long)
            data.predicted_k50_parts = torch.tensor(chosen_parts, dtype=torch.long)
            data.oracle_positive_k50_parts = torch.tensor(tuple(sorted(int(x) for x in np.unique(positive_parts))), dtype=torch.long)
            data.positive_global_node_ids = torch.from_numpy(np.asarray(positive_nodes, dtype=np.int64))
            data.source_graph = str(row["graph_file"])
            data.source_label = str(row["label_file"])
            data.source_meta = str(row["meta_file"])

            event_path = events_dir / f"graph_{event_id:05d}.pt"
            torch.save(data, event_path)
            event_index_rows.append(
                {
                    "event_id": int(event_id),
                    "subset_index": int(len(event_index_rows)),
                    "anchor_date": row["anchor_date"],
                    "event_file": str(event_path),
                    "graph_file": row["graph_file"],
                    "label_file": row["label_file"],
                    "meta_file": row["meta_file"],
                    "candidate_k10_parts": list(int(x) for x in chosen_k10),
                    "predicted_k50_parts": list(int(x) for x in chosen_parts),
                    "oracle_positive_k50_parts": list(int(x) for x in sorted(np.unique(positive_parts))),
                    "candidate_k50_parts": list(int(x) for x in sorted(expanded_parts)),
                    "positive_node_count": int(len(np.unique(positive_nodes))),
                    "local_num_nodes": int(template.node_ids.shape[0]),
                    "stage_a_survived": bool(positive_local.size > 0),
                }
            )
            template_sizes.append(int(template.node_ids.shape[0]))

        with open(out_dir / "event_index.jsonl", "w", encoding="utf-8") as handle:
            for row in event_index_rows:
                import json

                handle.write(json.dumps(row))
                handle.write("\n")
        write_json(out_dir / "split_manifest.json", split_manifest)
        write_json(
            out_dir / "dataset_manifest.json",
            {
                "script": str(Path(__file__).resolve()),
                "pipeline_kind": pipeline_kind,
                "daily_root": str(args.daily_root),
                "source_root": str(args.source_root),
                "k10_dataset_dir": str(k10_dir),
                "k50_dataset_dir": str(k50_dir),
                "output_dir": str(out_dir),
                "event_count": int(len(event_index_rows)),
                "part_hops": int(args.part_hops),
                "topk10": int(args.topk10),
                "topk50": int(args.topk50),
                "horizon_days": int(horizon_days),
                "avg_local_num_nodes": float(np.mean(template_sizes)) if template_sizes else 0.0,
                "max_local_num_nodes": int(max(template_sizes)) if template_sizes else 0,
                "stage_a_candidate_coverage": float(candidate_survival / max(len(event_index_rows), 1)),
                "k10_screen": k10_meta,
                "k50_screen": k50_meta,
                "parent_manifest": parent_manifest,
            },
        )
        horizon_summaries.append(
            {
                "horizon_days": int(horizon_days),
                "predicted_fine_dir": str(out_dir),
                "event_count": int(len(event_index_rows)),
                "stage_a_candidate_coverage": float(candidate_survival / max(len(event_index_rows), 1)),
                "avg_local_num_nodes": float(np.mean(template_sizes)) if template_sizes else 0.0,
                "k10_screen": k10_meta,
                "k50_screen": k50_meta,
            }
        )

    write_json(
        layout.summaries_root / f"failure_publication_predicted_fine_{pipeline_kind}_{args.tag}.json",
        {
            **root_manifest,
            "pipeline_kind": pipeline_kind,
            "selected_models": {"k10": k10_model, "k50": k50_model},
            "horizon_summaries": horizon_summaries,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
