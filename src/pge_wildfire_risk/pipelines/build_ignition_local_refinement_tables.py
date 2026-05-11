"""Build ignition Stage B local-refinement candidate tables from Stage A shortlists.

This script freezes the released K50 ignition screeners, projects their
shortlists onto the K150 partition, and writes row-wise candidate tables for
the local reranker reported in the paper.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from ignition_common import coarse_dataset_dir, coarse_runs_dir, select_best_run
from ignition_graph_multitask_v6_utils import (
    default_ignition_graph_multitask_v6_layout,
    stage_run_dir as v6_stage_run_dir,
)
from ignition_pipeline_paths import (
    DEFAULT_IG_PUB_BASELINE_MODEL,
    DEFAULT_IG_PUB_GRAPH_MODEL,
    DEFAULT_IG_PUB_HORIZONS,
    DEFAULT_IG_PUB_SOURCE_ROOT,
    DEFAULT_IG_PUB_V6_ROOT,
    candidate_table_dir,
    candidate_table_path,
    child_hard_keep_limit,
    default_ignition_publication_pipeline_layout,
    ensure_dir,
    load_json,
    parent_shortlist_limit,
    parse_horizon_csv,
    pipeline_name_slug,
    scorer_description,
    shortlist_rank_bucket,
    stage_horizon_dir,
    write_json,
)
from regional_benchmark_utils import (
    TemporalCoarseDataset,
    apply_feature_cleanup_and_scale,
    compute_feature_scaler,
    flatten_part_rows,
    predict_child_to_parent,
)
from train_regional_screeners import (
    _predict_probs,
    build_neural_model,
    predict_tree_probs,
    reshape_flat_probs,
)


TREE_MODEL_KINDS = ("xgboost", "catboost", "ngboost", "balanced_rf")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build unified ignition publication-pipeline local K150 tables."
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_IG_PUB_SOURCE_ROOT)
    parser.add_argument("--ig-v6-root", type=Path, default=DEFAULT_IG_PUB_V6_ROOT)
    parser.add_argument("--ig-v6-tag", default="full_20260326_v6_r1")
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--pipeline-kind", choices=("graph", "baseline"), required=True)
    parser.add_argument("--graph-model", default=DEFAULT_IG_PUB_GRAPH_MODEL)
    parser.add_argument("--baseline-model", default=DEFAULT_IG_PUB_BASELINE_MODEL)
    parser.add_argument("--kind", choices=("oracle", "predicted"), required=True)
    parser.add_argument("--horizons", default="30,14,7,3")
    parser.add_argument("--selection-metric", default="recall@5")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def _component_label(name: str) -> str:
    return str(name).replace("-", "_").replace(" ", "_")


def _subset_rows_with_split_manifest(
    event_index: list[dict],
    split_manifest: dict,
    max_events: int | None,
) -> tuple[list[dict], dict]:
    """Keep train/val/test bookkeeping aligned after optional event subsetting."""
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


def _split_code_array(num_rows: int, split_manifest: dict) -> np.ndarray:
    out = np.full(int(num_rows), -1, dtype=np.int8)
    out[np.asarray(split_manifest["train_indices"], dtype=np.int64)] = 0
    out[np.asarray(split_manifest["val_indices"], dtype=np.int64)] = 1
    out[np.asarray(split_manifest["test_indices"], dtype=np.int64)] = 2
    return out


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


def _load_tree_probs(
    *,
    dataset: TemporalCoarseDataset,
    rows: list[int],
    run_dir: Path,
    model_kind: str,
) -> np.ndarray:
    import pickle

    feature_cleanup = load_json(run_dir / "feature_cleanup_manifest.json")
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
    parent_dataset_dir: Path | None,
) -> np.ndarray:
    checkpoint = torch.load(run_dir / "model_checkpoint.pt", map_location="cpu", weights_only=False)
    keep_indices = list(checkpoint["keep_indices"])
    x_mean = checkpoint["x_mean"]
    x_std = checkpoint["x_std"]
    graphs = apply_feature_cleanup_and_scale([dataset.data_list[idx] for idx in rows], keep_indices, x_mean, x_std)
    loader = DataLoader(graphs, batch_size=64, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    child_to_parent = None
    parent_labels = None
    parent_lookup = None
    if parent_dataset_dir is not None:
        parent_dataset = TemporalCoarseDataset(parent_dataset_dir)
        child_to_parent, _ = predict_child_to_parent(dataset.dataset_dir, parent_dataset_dir)
        parent_labels = _event_labels_matrix(parent_dataset, rows)
        parent_lookup = _event_row_lookup(parent_dataset, rows)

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
            child_to_parent=child_to_parent,
            parent_labels=parent_labels,
            parent_row_lookup=parent_lookup,
            num_parts=dataset.num_parts,
        )
        member_probs.append(probs.astype(np.float32))
    return np.mean(np.stack(member_probs, axis=0), axis=0).astype(np.float32)


def _event_labels_matrix(dataset: TemporalCoarseDataset, rows: list[int]) -> np.ndarray:
    return np.stack([dataset.data_list[idx].y.detach().cpu().numpy().reshape(-1) for idx in rows], axis=0).astype(
        np.float32
    )


def _event_row_lookup(dataset: TemporalCoarseDataset, rows: list[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for row_idx, source_idx in enumerate(rows):
        event_id = int(getattr(dataset.data_list[source_idx], "event_id"))
        out[event_id] = row_idx
    return out


def _best_run_for_model(
    source_root: Path,
    *,
    horizon_days: int,
    k_value: int,
    model_kind: str,
    selection_metric: str,
) -> dict:
    run_root = coarse_runs_dir(source_root, horizon_days, k_value)
    model_kind = str(model_kind).strip().lower()
    if model_kind == "mgnn_hier":
        best_payload = None
        best_score = -float("inf")
        for metrics_path in run_root.glob("*/metrics_summary.json"):
            try:
                summary = load_json(metrics_path)
            except Exception:
                continue
            run_dir = metrics_path.parent
            run_name = run_dir.name.lower()
            parent_manifest = summary.get("parent_manifest")
            is_hier = bool(parent_manifest) or ("mgnn_hier" in run_name)
            if not is_hier:
                continue
            if str(summary.get("model_kind", "")).strip().lower() not in {"mgnn", "mgnn_hier"}:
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
                    "model_kind": str(model_kind),
                    "selection_metric": str(selection_metric),
                    "selection_score": float(score),
                    "summary": summary,
                }
        payload = best_payload
    else:
        payload = select_best_run(run_root, model_kind=model_kind, selection_metric=selection_metric)
    if payload is None:
        raise RuntimeError(
            f"No coarse run found for model_kind={model_kind}, horizon={horizon_days}, k={k_value}"
        )
    return payload


def _load_stage_a_scores(
    *,
    pipeline_kind: str,
    graph_model: str,
    baseline_model: str,
    source_root: Path,
    ig_v6_root: Path,
    ig_v6_tag: str,
    dataset: TemporalCoarseDataset,
    rows: list[int],
    horizon_days: int,
    k_value: int,
    selection_metric: str,
) -> tuple[np.ndarray, dict]:
    """Load the released Stage A scores for one ignition screener family."""
    pipeline_kind = pipeline_name_slug(pipeline_kind)
    if pipeline_kind == "graph":
        graph_model_kind = str(graph_model).strip().lower()
        parent_dataset_dir = None
        if graph_model_kind == "mgnn_hier":
            if int(k_value) >= 150:
                parent_dataset_dir = coarse_dataset_dir(source_root, horizon_days, 50)
            elif int(k_value) >= 50:
                parent_dataset_dir = coarse_dataset_dir(source_root, horizon_days, 10)
        if graph_model_kind == "ig_v6":
            run_dir = v6_stage_run_dir(
                default_ignition_graph_multitask_v6_layout(ig_v6_root),
                stage_name="graph_multitask",
                tag=ig_v6_tag,
                horizon_days=horizon_days,
                k_value=k_value,
            )
            if not (run_dir / "model_checkpoint.pt").exists():
                raise RuntimeError(f"Missing ig_v6 checkpoint for horizon={horizon_days}, k={k_value}: {run_dir}")
            scores = _load_neural_probs(
                dataset=dataset,
                rows=rows,
                run_dir=run_dir,
                parent_dataset_dir=parent_dataset_dir,
            )
            meta = {"screen_model_name": "ig_v6", "screen_run_dir": str(run_dir)}
            return scores, meta

        best_run = _best_run_for_model(
            source_root,
            horizon_days=horizon_days,
            k_value=k_value,
            model_kind=graph_model_kind,
            selection_metric=selection_metric,
        )
        run_dir = Path(best_run["run_dir"])
        if graph_model_kind in TREE_MODEL_KINDS:
            scores = _load_tree_probs(dataset=dataset, rows=rows, run_dir=run_dir, model_kind=graph_model_kind)
        else:
            scores = _load_neural_probs(
                dataset=dataset,
                rows=rows,
                run_dir=run_dir,
                parent_dataset_dir=parent_dataset_dir,
            )
        meta = {"screen_model_name": graph_model_kind, "screen_run_dir": str(run_dir)}
        return scores, meta

    parent_dataset_dir = None
    model_kind = str(baseline_model).strip().lower()
    best_run = _best_run_for_model(
        source_root,
        horizon_days=horizon_days,
        k_value=k_value,
        model_kind=model_kind,
        selection_metric=selection_metric,
    )
    run_dir = Path(best_run["run_dir"])
    if model_kind in TREE_MODEL_KINDS:
        scores = _load_tree_probs(dataset=dataset, rows=rows, run_dir=run_dir, model_kind=model_kind)
    else:
        scores = _load_neural_probs(dataset=dataset, rows=rows, run_dir=run_dir, parent_dataset_dir=parent_dataset_dir)
    meta = {"screen_model_name": model_kind, "screen_run_dir": str(run_dir)}
    return scores, meta


def _child_parent_details(
    child_source: Path,
    parent_source: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    child_node_to_part, _, child_num_parts = load_coarse_graph(child_source)
    parent_node_to_part, _, _ = load_coarse_graph(parent_source)
    child_to_parent = np.full(child_num_parts, -1, dtype=np.int64)
    purity = np.zeros(child_num_parts, dtype=np.float32)
    child_size = np.zeros(child_num_parts, dtype=np.float32)
    for child_part in range(child_num_parts):
        mask = child_node_to_part == child_part
        parent_ids, counts = np.unique(parent_node_to_part[mask], return_counts=True)
        best_idx = int(np.argmax(counts))
        child_to_parent[child_part] = int(parent_ids[best_idx])
        purity[child_part] = float(counts[best_idx] / counts.sum())
        child_size[child_part] = float(counts.sum())
    parent_child_count = np.bincount(child_to_parent, minlength=int(parent_node_to_part.max()) + 1).astype(np.float32)
    return child_to_parent, purity, child_size, parent_child_count


def load_coarse_graph(source_dir: Path):
    from prepare_hierarchical_dataset_v4 import load_coarse_graph as _load_coarse_graph

    return _load_coarse_graph(source_dir)


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_ignition_publication_pipeline_layout(args.modeling_root)
    horizons = parse_horizon_csv(args.horizons) if args.horizons else list(DEFAULT_IG_PUB_HORIZONS)
    pipeline_kind = pipeline_name_slug(args.pipeline_kind)
    manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "tag": args.tag,
        "pipeline_kind": pipeline_kind,
        "kind": args.kind,
        "source_root": str(args.source_root),
        "ig_v6_root": str(args.ig_v6_root),
        "ig_v6_tag": str(args.ig_v6_tag),
        "graph_model": str(args.graph_model),
        "baseline_model": str(args.baseline_model),
        "horizons": horizons,
        "selection_metric": str(args.selection_metric),
        "max_events": args.max_events,
        "description": scorer_description(pipeline_kind, str(args.baseline_model), str(args.graph_model)),
    }
    write_json(
        layout.modeling_root
        / f"ignition_publication_pipeline_build_manifest_{pipeline_kind}_{args.kind}_{args.tag}.json",
        manifest,
    )
    if args.plan_only:
        print(json.dumps(manifest, indent=2))
        return 0

    for horizon in horizons:
        k50_dir = coarse_dataset_dir(args.source_root, horizon, 50)
        k150_dir = coarse_dataset_dir(args.source_root, horizon, 150)
        k50_dataset = TemporalCoarseDataset(k50_dir)
        k150_dataset = TemporalCoarseDataset(k150_dir)
        selected_rows, split_manifest = _subset_rows_with_split_manifest(
            k150_dataset.event_index,
            k150_dataset.split_manifest,
            args.max_events,
        )
        split_codes = _split_code_array(len(selected_rows), split_manifest)
        source_indices = [int(row["source_dataset_index"]) for row in selected_rows]

        # Stage B is built from a frozen K50 shortlist; the graph and baseline
        # pipelines differ only in which released Stage A screener family they use.
        k50_scores, screen_meta = _load_stage_a_scores(
            pipeline_kind=pipeline_kind,
            graph_model=str(args.graph_model),
            baseline_model=str(args.baseline_model),
            source_root=args.source_root,
            ig_v6_root=args.ig_v6_root,
            ig_v6_tag=args.ig_v6_tag,
            dataset=k50_dataset,
            rows=source_indices,
            horizon_days=horizon,
            k_value=50,
            selection_metric=str(args.selection_metric),
        )

        child_source = Path(load_json(k150_dir / "dataset_manifest.json")["coarse_source_dir"])
        parent_source = Path(load_json(k50_dir / "dataset_manifest.json")["coarse_source_dir"])
        child_to_parent, child_purity, child_size, parent_child_count = _child_parent_details(
            child_source, parent_source
        )

        chunks = []
        feature_names = None
        shortlist_limit = parent_shortlist_limit(horizon)
        hard_keep_limit = child_hard_keep_limit(horizon)
        screen_component_name = _component_label(screen_meta["screen_model_name"])

        for subset_idx, row in enumerate(selected_rows):
            source_idx = int(row["source_dataset_index"])
            split_code = int(split_codes[subset_idx])
            event_id = int(row["event_id"])
            k50_data = k50_dataset[source_idx]
            k150_data = k150_dataset[source_idx]
            k150_x = k150_data.x.detach().cpu().numpy().astype(np.float32)
            k150_y = k150_data.y.detach().cpu().numpy().astype(np.float32)
            screen_score = np.asarray(k50_scores[subset_idx], dtype=np.float32)

            parent_order = np.argsort(-screen_score, kind="stable")
            if args.kind == "oracle":
                shortlisted_parents = np.flatnonzero(k50_data.y.detach().cpu().numpy() > 0.5).astype(np.int64)
            else:
                shortlisted_parents = parent_order[: min(shortlist_limit, parent_order.size)].astype(np.int64)
            if shortlisted_parents.size == 0:
                shortlisted_parents = parent_order[:1].astype(np.int64)

            parent_rank_norm = np.zeros(screen_score.shape[0], dtype=np.float32)
            parent_selected_rank = np.zeros(screen_score.shape[0], dtype=np.float32)
            for rank, parent_id in enumerate(parent_order.tolist()):
                denom = max(int(parent_order.size) - 1, 1)
                parent_rank_norm[parent_id] = 1.0 - (float(rank) / float(denom) if parent_order.size > 1 else 0.0)
            for rank, parent_id in enumerate(shortlisted_parents.tolist()):
                denom = max(int(shortlisted_parents.size) - 1, 1)
                parent_selected_rank[parent_id] = 1.0 - (
                    float(rank) / float(denom) if shortlisted_parents.size > 1 else 0.0
                )

            # Candidate child rows inherit parent-ranking signals so the local
            # reranker can reason jointly about node features and shortlist context.
            child_ids = np.arange(k150_x.shape[0], dtype=np.int64)
            parent_ids = child_to_parent[child_ids]
            candidate_ids = child_ids[np.isin(parent_ids, shortlisted_parents)]
            if candidate_ids.size == 0:
                candidate_ids = child_ids[: min(child_ids.size, hard_keep_limit)]
            candidate_parent_ids = parent_ids[candidate_ids]
            candidate_screen_scores = screen_score[candidate_parent_ids].astype(np.float32)
            top_parent_score = float(screen_score[parent_order[0]]) if parent_order.size else 0.0
            candidate_order = np.argsort(-candidate_screen_scores, kind="stable")
            hard_keep = np.zeros(candidate_ids.shape[0], dtype=np.int8)
            hard_weight = np.ones(candidate_ids.shape[0], dtype=np.float32)
            for local_rank, local_pos in enumerate(candidate_order.tolist()):
                child_id = int(candidate_ids[local_pos])
                if k150_y[child_id] > 0.5 or local_rank < hard_keep_limit:
                    hard_keep[local_pos] = 1
                hard_weight[local_pos] = shortlist_rank_bucket(local_rank)

            derived_columns = [
                candidate_screen_scores,
                parent_rank_norm[candidate_parent_ids],
                parent_selected_rank[candidate_parent_ids],
                np.asarray([top_parent_score - score for score in candidate_screen_scores], dtype=np.float32),
                np.full(candidate_ids.shape[0], float(shortlisted_parents.size), dtype=np.float32),
                child_purity[candidate_ids].astype(np.float32),
                child_size[candidate_ids].astype(np.float32),
                parent_child_count[candidate_parent_ids].astype(np.float32),
            ]
            derived_names = [
                "parent_screen_score",
                "parent_screen_rank_norm",
                "parent_shortlist_rank_norm",
                "parent_screen_gap_to_top1",
                "parent_shortlist_size",
                "child_parent_purity",
                "child_size",
                "parent_child_count",
                f"parent_{screen_component_name}_score",
            ]
            derived_columns.append(candidate_screen_scores.astype(np.float32))
            derived = np.stack(derived_columns, axis=1).astype(np.float32)

            if feature_names is None:
                feature_names = [f"k150_x_{idx:03d}" for idx in range(k150_x.shape[1])] + derived_names

            chunks.append(
                {
                    "x": np.concatenate([k150_x[candidate_ids], derived], axis=1).astype(np.float32),
                    "y": k150_y[candidate_ids].astype(np.float32),
                    "event_id": np.full(candidate_ids.shape[0], event_id, dtype=np.int64),
                    "k150_id": candidate_ids.astype(np.int64),
                    "k50_parent_id": candidate_parent_ids.astype(np.int64),
                    "split_code": np.full(candidate_ids.shape[0], split_code, dtype=np.int8),
                    "source_code": np.full(candidate_ids.shape[0], int(args.kind == "predicted"), dtype=np.int8),
                    "base_score": candidate_screen_scores.astype(np.float32),
                    "hard_keep": hard_keep.astype(np.int8),
                    "hard_weight": hard_weight.astype(np.float32),
                }
            )

        out_dir = candidate_table_dir(
            layout,
            tag=args.tag,
            pipeline_kind=pipeline_kind,
            horizon_days=horizon,
            kind=args.kind,
        )
        ensure_dir(out_dir)
        payload = {
            key: np.concatenate([chunk[key] for chunk in chunks], axis=0)
            for key in (
                "x",
                "y",
                "event_id",
                "k150_id",
                "k50_parent_id",
                "split_code",
                "source_code",
                "base_score",
                "hard_keep",
                "hard_weight",
            )
        }
        np.savez_compressed(candidate_table_path(out_dir), **payload)
        write_json(
            out_dir / "dataset_manifest.json",
            {
                "script": str(Path(__file__).resolve()),
                "pipeline_kind": pipeline_kind,
                "screen_model_name": screen_meta["screen_model_name"],
                "screen_run_dir": screen_meta["screen_run_dir"],
                "kind": args.kind,
                "tag": args.tag,
                "horizon_days": int(horizon),
                "source_k50_dataset_dir": str(k50_dir),
                "source_k150_dataset_dir": str(k150_dir),
                "row_count": int(payload["x"].shape[0]),
                "query_count": int(np.unique(payload["event_id"]).size),
                "positive_rows": int(np.sum(payload["y"] > 0.5)),
                "hard_keep_rows": int(np.sum(payload["hard_keep"] > 0)),
                "feature_names": feature_names,
                "parent_shortlist_limit": int(shortlist_limit),
                "split_manifest": split_manifest,
                "description": scorer_description(
                    pipeline_kind, str(args.baseline_model), str(args.graph_model)
                ),
            },
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
