"""Evaluate the end-to-end failure pipeline reported in the paper.

This freezes one Stage A screener family and one Stage B local refiner family,
then reports the regional shortlist quality, the local reranking quality, and
the explicit end-to-end handoff metrics for the failure task.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from build_failure_local_refinement_datasets import (
    _load_stage_scores,
    _subset_rows_with_split_manifest,
    _topk_parts,
)
from failure_pipeline_paths import (
    DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL,
    DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL,
    DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL,
    DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL,
    DEFAULT_FAILURE_PUB_HORIZONS,
    DEFAULT_FAILURE_PUB_SOURCE_ROOT,
    DEFAULT_FAILURE_PUB_STAGEB_V18_ROOT,
    DEFAULT_FAILURE_PUB_STAGEB_V18_TAG,
    DEFAULT_FAILURE_PUB_STAGEB_V19_ROOT,
    DEFAULT_FAILURE_PUB_STAGEB_V19_TAG,
    DEFAULT_FAILURE_PUB_STAGEB_V19_VARIANT,
    baseline_stage_description,
    default_failure_publication_pipeline_layout,
    graph_stage_description,
    pipeline_name_slug,
    stage_eval_dir,
    write_json,
)
from regional_benchmark_utils import TemporalCoarseDataset, parse_horizon_csv, predict_child_to_parent
from temporal_precision_v19_utils import (
    default_temporal_precision_v19_layout,
    precision_table_dir,
    precision_table_path,
    stage_horizon_dir as v19_stage_horizon_dir,
    stage_run_dir as v19_stage_run_dir,
)
from temporal_shortgroup_v18_utils import (
    candidate_table_dir as v18_candidate_table_dir,
    default_temporal_shortgroup_v18_layout,
    group_table_path as v18_group_table_path,
    node_table_path as v18_node_table_path,
    stage_horizon_dir as v18_stage_horizon_dir,
    stage_run_dir as v18_stage_run_dir,
)
from temporal_teacher_v12_utils import source_coarse_dataset_dir


LONG_HORIZON_V18 = {30, 14, 7}
SHORT_HORIZON_V19 = {3, 1}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen failure publication pipeline (Option A: coarse screening -> node localization)."
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_FAILURE_PUB_SOURCE_ROOT)
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--graph-k10-model", default=DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL)
    parser.add_argument("--graph-k50-model", default=DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL)
    parser.add_argument("--baseline-k10-model", default=DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL)
    parser.add_argument("--baseline-k50-model", default=DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL)
    parser.add_argument("--eval-stage-name", default="eval_publication_pipeline")
    parser.add_argument("--selection-metric", default="pr_auc")
    parser.add_argument("--horizons", default="30,14,7,3,1")
    parser.add_argument("--topk10", type=int, default=5)
    parser.add_argument("--topk50", type=int, default=3)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--v18-root", type=Path, default=DEFAULT_FAILURE_PUB_STAGEB_V18_ROOT)
    parser.add_argument("--v18-tag", default=DEFAULT_FAILURE_PUB_STAGEB_V18_TAG)
    parser.add_argument("--v18-stage-name", default="tree_rank")
    parser.add_argument("--v19-root", type=Path, default=DEFAULT_FAILURE_PUB_STAGEB_V19_ROOT)
    parser.add_argument("--v19-tag", default=DEFAULT_FAILURE_PUB_STAGEB_V19_TAG)
    parser.add_argument("--v19-variant", default=DEFAULT_FAILURE_PUB_STAGEB_V19_VARIANT)
    parser.add_argument("--v19-stage-name", default="precision_rerank")
    parser.add_argument("--plan-only", action="store_true")
    return parser


def _description(args, pipeline_kind: str) -> str:
    if pipeline_name_slug(pipeline_kind) == "graph":
        return graph_stage_description(str(args.graph_k10_model), str(args.graph_k50_model))
    return baseline_stage_description(str(args.baseline_k10_model), str(args.baseline_k50_model))


def _load_table_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def _split_mask(split_codes: np.ndarray, code: int) -> np.ndarray:
    return np.asarray(split_codes == int(code), dtype=bool)


def _filter_table_by_events(table: dict[str, np.ndarray], event_ids: np.ndarray) -> dict[str, np.ndarray]:
    keep = np.isin(table["event_id"].astype(np.int64), np.asarray(event_ids, dtype=np.int64))
    return {key: value[keep] for key, value in table.items()}


def _query_ranking_metrics(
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
        out = {"query_count": 0.0, "candidate_coverage": 0.0, "mean_best_rank": 0.0}
        for k in topk:
            out[f"hit@{k}"] = 0.0
            out[f"recall@{k}"] = 0.0
            out[f"precision@{k}"] = 0.0
        return out

    coverage = 0.0
    mean_best_rank = 0.0
    hit_acc = {k: 0.0 for k in topk}
    recall_acc = {k: 0.0 for k in topk}
    precision_acc = {k: 0.0 for k in topk}
    for qid in unique_queries:
        mask = query_ids == qid
        y = labels[mask]
        s = scores[mask]
        positives = float(np.sum(y > 0.5))
        if positives > 0.0:
            coverage += 1.0
        order = np.argsort(-s, kind="stable")
        y_ordered = y[order]
        positive_positions = np.flatnonzero(y_ordered > 0.5)
        if positive_positions.size > 0:
            mean_best_rank += float(int(positive_positions[0]) + 1)
        else:
            mean_best_rank += float(y_ordered.size + 1)
        for k in topk:
            top_n = min(int(k), int(order.size))
            if top_n <= 0:
                continue
            top_idx = order[:top_n]
            tp = float(np.sum(y[top_idx] > 0.5))
            hit_acc[k] += float(tp > 0.0)
            recall_acc[k] += tp / max(positives, 1.0)
            precision_acc[k] += tp / float(top_n)
    denom = float(unique_queries.size)
    out = {
        "query_count": float(unique_queries.size),
        "candidate_coverage": float(coverage / denom),
        "mean_best_rank": float(mean_best_rank / denom),
    }
    for k in topk:
        out[f"hit@{k}"] = float(hit_acc[k] / denom)
        out[f"recall@{k}"] = float(recall_acc[k] / denom)
        out[f"precision@{k}"] = float(precision_acc[k] / denom)
    return out


def _query_ranking_metrics_with_expected_queries(
    *,
    expected_query_ids: np.ndarray,
    query_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    full_candidate_count_by_query: dict[int, int],
    topk: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    expected_query_ids = np.asarray(expected_query_ids, dtype=np.int64)
    query_ids = np.asarray(query_ids, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float64)
    if expected_query_ids.size == 0:
        out = {"query_count": 0.0, "candidate_coverage": 0.0, "mean_best_rank": 0.0}
        for k in topk:
            out[f"hit@{k}"] = 0.0
            out[f"recall@{k}"] = 0.0
            out[f"precision@{k}"] = 0.0
        return out

    coverage = 0.0
    mean_best_rank = 0.0
    hit_acc = {k: 0.0 for k in topk}
    recall_acc = {k: 0.0 for k in topk}
    precision_acc = {k: 0.0 for k in topk}

    for qid in expected_query_ids.tolist():
        mask = query_ids == int(qid)
        full_count = max(int(full_candidate_count_by_query.get(int(qid), 0)), 1)
        if not np.any(mask):
            mean_best_rank += float(full_count + 1)
            continue

        y = labels[mask]
        s = scores[mask]
        order = np.argsort(-s, kind="stable")
        y_ordered = y[order]
        positive_positions = np.flatnonzero(y_ordered > 0.5)
        positives_in_filtered = float(np.sum(y > 0.5))
        if positive_positions.size > 0:
            coverage += 1.0
            mean_best_rank += float(int(positive_positions[0]) + 1)
        else:
            mean_best_rank += float(full_count + 1)
        for k in topk:
            top_n = min(int(k), int(order.size))
            if top_n <= 0:
                continue
            top_idx = order[:top_n]
            tp = float(np.sum(y[top_idx] > 0.5))
            hit_acc[k] += float(tp > 0.0)
            recall_acc[k] += tp / max(positives_in_filtered, 1.0)
            precision_acc[k] += tp / float(top_n)

    denom = float(expected_query_ids.size)
    out = {
        "query_count": float(expected_query_ids.size),
        "candidate_coverage": float(coverage / denom),
        "mean_best_rank": float(mean_best_rank / denom),
    }
    for k in topk:
        out[f"hit@{k}"] = float(hit_acc[k] / denom)
        out[f"recall@{k}"] = float(recall_acc[k] / denom)
        out[f"precision@{k}"] = float(precision_acc[k] / denom)
    return out


def _augment_v18_with_group_scores(
    node_table: dict[str, np.ndarray],
    group_table: dict[str, np.ndarray],
    group_scores: np.ndarray,
) -> np.ndarray:
    group_query_ids = group_table["event_id"].astype(np.int64) * 2 + group_table["source_code"].astype(np.int64)
    node_query_ids = node_table["event_id"].astype(np.int64) * 2 + node_table["source_code"].astype(np.int64)
    score_map: dict[tuple[int, int], float] = {}
    rank_map: dict[tuple[int, int], float] = {}
    for qid in np.unique(group_query_ids):
        mask = group_query_ids == qid
        gids = group_table["group_id"][mask].astype(np.int64)
        scores = group_scores[mask]
        for gid, score in zip(gids.tolist(), scores.tolist(), strict=True):
            score_map[(int(qid), int(gid))] = float(score)
        order = np.argsort(-scores, kind="stable")
        denom = max(order.size - 1, 1)
        for rank, idx in enumerate(order.tolist()):
            rank_map[(int(qid), int(gids[idx]))] = 1.0 - (float(rank) / float(denom) if order.size > 1 else 0.0)
    group_score_feature = np.asarray(
        [score_map.get((int(qid), int(gid)), 0.0) for qid, gid in zip(node_query_ids, node_table["group_id"], strict=True)],
        dtype=np.float32,
    )
    group_rank_feature = np.asarray(
        [rank_map.get((int(qid), int(gid)), 0.0) for qid, gid in zip(node_query_ids, node_table["group_id"], strict=True)],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            node_table["x"].astype(np.float32),
            group_score_feature.reshape(-1, 1),
            group_rank_feature.reshape(-1, 1),
        ],
        axis=1,
    ).astype(np.float32)


def _stage_a_plan(
    *,
    pipeline_kind: str,
    source_root: Path,
    graph_k10_model: str,
    graph_k50_model: str,
    baseline_k10_model: str,
    baseline_k50_model: str,
    horizon_days: int,
    selection_metric: str,
    topk10: int,
    topk50: int,
    max_events: int | None,
) -> dict:
    """Freeze the released K10 -> K50 failure shortlist for one horizon."""
    k10_model, k50_model = (
        (graph_k10_model, graph_k50_model)
        if pipeline_name_slug(pipeline_kind) == "graph"
        else (baseline_k10_model, baseline_k50_model)
    )
    k10_dir = source_coarse_dataset_dir(source_root, horizon_days, 10)
    k50_dir = source_coarse_dataset_dir(source_root, horizon_days, 50)
    k10_dataset = TemporalCoarseDataset(k10_dir)
    k50_dataset = TemporalCoarseDataset(k50_dir)
    rows, split_manifest = _subset_rows_with_split_manifest(k50_dataset, max_events)
    k10_row_by_event = {int(event_id): idx for idx, event_id in enumerate(k10_dataset.event_ids)}
    k50_row_by_event = {int(event_id): idx for idx, event_id in enumerate(k50_dataset.event_ids)}
    k10_rows = [k10_row_by_event[int(row["event_id"])] for row in rows]
    k50_rows = [k50_row_by_event[int(row["event_id"])] for row in rows]

    k10_scores, k10_meta = _load_stage_scores(
        source_root=source_root,
        dataset=k10_dataset,
        rows=k10_rows,
        horizon_days=horizon_days,
        k_value=10,
        model_kind=k10_model,
        selection_metric=selection_metric,
    )
    k50_scores, k50_meta = _load_stage_scores(
        source_root=source_root,
        dataset=k50_dataset,
        rows=k50_rows,
        horizon_days=horizon_days,
        k_value=50,
        model_kind=k50_model,
        selection_metric=selection_metric,
    )

    labels = np.stack(
        [k50_dataset.data_list[source_idx].y.detach().cpu().numpy().reshape(-1) for source_idx in k50_rows],
        axis=0,
    ).astype(np.float32)
    child_to_parent, _ = predict_child_to_parent(k50_dir, k10_dir)

    masked_scores = []
    shortlist_by_event: dict[int, tuple[int, ...]] = {}
    for row_idx, row in enumerate(rows):
        chosen_k10 = _topk_parts(k10_scores[row_idx], topk10)
        allowed_k50 = np.isin(child_to_parent, np.asarray(chosen_k10, dtype=np.int64))
        row_scores = np.asarray(k50_scores[row_idx], dtype=np.float32).copy()
        row_scores[~allowed_k50] = -np.inf
        masked_scores.append(row_scores)
        shortlist_by_event[int(row["event_id"])] = _topk_parts(row_scores, topk50)

    masked_scores = np.stack(masked_scores, axis=0).astype(np.float32)
    test_mask = np.zeros(len(rows), dtype=bool)
    test_mask[np.asarray(split_manifest["test_indices"], dtype=np.int64)] = True
    test_event_ids = np.asarray([int(rows[idx]["event_id"]) for idx in np.flatnonzero(test_mask)], dtype=np.int64)
    query_ids = np.repeat(test_event_ids, masked_scores.shape[1])
    metrics = _query_ranking_metrics(
        query_ids=query_ids,
        labels=labels[test_mask].reshape(-1),
        scores=masked_scores[test_mask].reshape(-1),
        topk=(1, 5, 10),
    )
    metrics["k10_screen_model"] = k10_meta["screen_model_name"]
    metrics["k50_screen_model"] = k50_meta["screen_model_name"]
    metrics["k10_screen_run_dir"] = k10_meta["screen_run_dir"]
    metrics["k50_screen_run_dir"] = k50_meta["screen_run_dir"]
    return {
        "metrics": metrics,
        "test_event_ids": test_event_ids,
        "shortlist_by_event": {int(k): tuple(int(x) for x in v) for k, v in shortlist_by_event.items() if int(k) in set(test_event_ids.tolist())},
    }


def _load_v18_stage_b(
    *,
    root: Path,
    tag: str,
    stage_name: str,
    horizon_days: int,
    allowed_event_ids: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, str]:
    layout = default_temporal_shortgroup_v18_layout(root)
    pred_dir = v18_candidate_table_dir(layout, tag, horizon_days, "predicted")
    node_table = _filter_table_by_events(_load_table_npz(v18_node_table_path(pred_dir)), allowed_event_ids)
    group_table = _filter_table_by_events(_load_table_npz(v18_group_table_path(pred_dir)), allowed_event_ids)
    horizon_dir = v18_stage_horizon_dir(v18_stage_run_dir(layout, stage_name, tag), horizon_days)

    group_model = CatBoostClassifier()
    group_model.load_model(str(horizon_dir / "group_model.cbm"))
    group_scores = group_model.predict_proba(group_table["x"].astype(np.float32))[:, 1].astype(np.float32)

    node_model = CatBoostClassifier()
    node_model.load_model(str(horizon_dir / "node_model.cbm"))
    node_x = _augment_v18_with_group_scores(node_table, group_table, group_scores)
    node_scores = node_model.predict_proba(node_x)[:, 1].astype(np.float32)
    return node_table, node_scores, "v18_tree_rank"


def _load_v19_stage_b(
    *,
    root: Path,
    tag: str,
    variant: str,
    stage_name: str,
    horizon_days: int,
    allowed_event_ids: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, str]:
    layout = default_temporal_precision_v19_layout(root)
    pred_dir = precision_table_dir(layout, tag, horizon_days, "predicted")
    table = _filter_table_by_events(_load_table_npz(precision_table_path(pred_dir)), allowed_event_ids)
    horizon_dir = v19_stage_horizon_dir(v19_stage_run_dir(layout, variant, stage_name, tag), horizon_days)
    model = CatBoostClassifier()
    model.load_model(str(horizon_dir / "precision_model.cbm"))
    scores = model.predict_proba(table["x"].astype(np.float32))[:, 1].astype(np.float32)
    return table, scores, f"{variant}_precision_rerank"


def _stage_b_metrics(
    *,
    source_root: Path,
    v18_root: Path,
    v18_tag: str,
    v18_stage_name: str,
    v19_root: Path,
    v19_tag: str,
    v19_variant: str,
    v19_stage_name: str,
    horizon_days: int,
    stage_a_event_ids: np.ndarray,
    shortlist_by_event: dict[int, tuple[int, ...]],
) -> dict[str, float]:
    """Evaluate the failure local reranker inside the frozen Stage A shortlist."""
    if int(horizon_days) in LONG_HORIZON_V18:
        table, scores, stage_b_model_name = _load_v18_stage_b(
            root=v18_root,
            tag=v18_tag,
            stage_name=v18_stage_name,
            horizon_days=horizon_days,
            allowed_event_ids=stage_a_event_ids,
        )
    elif int(horizon_days) in SHORT_HORIZON_V19:
        table, scores, stage_b_model_name = _load_v19_stage_b(
            root=v19_root,
            tag=v19_tag,
            variant=v19_variant,
            stage_name=v19_stage_name,
            horizon_days=horizon_days,
            allowed_event_ids=stage_a_event_ids,
        )
    else:
        raise ValueError(f"Unsupported horizon for Stage B: {horizon_days}")

    k50_dir = source_coarse_dataset_dir(source_root, horizon_days, 50)
    node_to_part = np.load(k50_dir / "node_to_part.npy").astype(np.int64)

    test_mask = _split_mask(table["split_code"], 2)
    event_ids_full = table["event_id"][test_mask].astype(np.int64)
    labels_full = table["y"][test_mask].astype(np.float32)
    scores_full = scores[test_mask].astype(np.float32)
    node_ids_full = table["node_id"][test_mask].astype(np.int64)
    k50_parts_full = node_to_part[node_ids_full]

    full_candidate_count_by_query: dict[int, int] = {}
    for event_id in np.unique(event_ids_full):
        full_candidate_count_by_query[int(event_id)] = int(np.sum(event_ids_full == int(event_id)))

    keep = np.asarray(
        [
            int(k50_part) in shortlist_by_event.get(int(event_id), ())
            for event_id, k50_part in zip(event_ids_full.tolist(), k50_parts_full.tolist(), strict=True)
        ],
        dtype=bool,
    )

    metrics = _query_ranking_metrics_with_expected_queries(
        expected_query_ids=stage_a_event_ids,
        query_ids=event_ids_full[keep],
        labels=labels_full[keep],
        scores=scores_full[keep],
        full_candidate_count_by_query=full_candidate_count_by_query,
        topk=(1, 5, 10),
    )
    metrics["stage_a_survival_rate"] = float(metrics["candidate_coverage"])
    metrics["pipeline_hit@1"] = float(metrics["hit@1"])
    metrics["pipeline_hit@5"] = float(metrics["hit@5"])
    metrics["pipeline_hit@10"] = float(metrics["hit@10"])
    metrics["stage_b_model_name"] = stage_b_model_name
    return metrics


def _flatten_for_csv(row: dict, prefix: str, payload: dict) -> dict:
    out = dict(row)
    for key, value in payload.items():
        out[f"{prefix}_{key}"] = value
    return out


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_failure_publication_pipeline_layout(args.modeling_root)
    horizons = parse_horizon_csv(args.horizons) if args.horizons else list(DEFAULT_FAILURE_PUB_HORIZONS)
    eval_dir = stage_eval_dir(layout, eval_stage_name=args.eval_stage_name, tag=args.tag)
    eval_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "tag": args.tag,
        "graph_k10_model": str(args.graph_k10_model),
        "graph_k50_model": str(args.graph_k50_model),
        "baseline_k10_model": str(args.baseline_k10_model),
        "baseline_k50_model": str(args.baseline_k50_model),
        "v18_root": str(args.v18_root),
        "v18_tag": str(args.v18_tag),
        "v19_root": str(args.v19_root),
        "v19_tag": str(args.v19_tag),
        "v19_variant": str(args.v19_variant),
        "horizons": horizons,
        "source_root": str(args.source_root),
        "description": (
            "Frozen failure publication pipeline evaluation (Option A): "
            "Stage A uses coarse regional screening to shortlist K50 parents, and Stage B applies the proven "
            "CatBoost node-localization branch only within the shortlisted K50 regions."
        ),
    }
    write_json(eval_dir / "run_manifest.json", manifest)
    if args.plan_only:
        print(json.dumps(manifest, indent=2))
        return 0

    summary_rows = []
    flat_rows = []
    # The public report compares one graph pipeline and one baseline pipeline
    # under the same Stage A -> Stage B metric family.
    for pipeline_kind in ("graph", "baseline"):
        for horizon in horizons:
            stage_a_plan = _stage_a_plan(
                pipeline_kind=pipeline_kind,
                source_root=args.source_root,
                graph_k10_model=str(args.graph_k10_model),
                graph_k50_model=str(args.graph_k50_model),
                baseline_k10_model=str(args.baseline_k10_model),
                baseline_k50_model=str(args.baseline_k50_model),
                horizon_days=horizon,
                selection_metric=str(args.selection_metric),
                topk10=int(args.topk10),
                topk50=int(args.topk50),
                max_events=args.max_events,
            )
            stage_b = _stage_b_metrics(
                source_root=args.source_root,
                v18_root=args.v18_root,
                v18_tag=str(args.v18_tag),
                v18_stage_name=str(args.v18_stage_name),
                v19_root=args.v19_root,
                v19_tag=str(args.v19_tag),
                v19_variant=str(args.v19_variant),
                v19_stage_name=str(args.v19_stage_name),
                horizon_days=horizon,
                stage_a_event_ids=stage_a_plan["test_event_ids"],
                shortlist_by_event=stage_a_plan["shortlist_by_event"],
            )
            row = {
                "pipeline_kind": pipeline_name_slug(pipeline_kind),
                "horizon_days": int(horizon),
                "description": _description(args, pipeline_kind),
                "stage_a_metrics": stage_a_plan["metrics"],
                "stage_b_metrics": stage_b,
            }
            summary_rows.append(row)
            flat_row = _flatten_for_csv(
                {
                    "pipeline_kind": pipeline_name_slug(pipeline_kind),
                    "horizon_days": int(horizon),
                    "graph_k10_model": str(args.graph_k10_model),
                    "graph_k50_model": str(args.graph_k50_model),
                    "baseline_k10_model": str(args.baseline_k10_model),
                    "baseline_k50_model": str(args.baseline_k50_model),
                    "v18_tag": str(args.v18_tag),
                    "v19_tag": str(args.v19_tag),
                    "v19_variant": str(args.v19_variant),
                },
                "stage_a",
                stage_a_plan["metrics"],
            )
            flat_rows.append(_flatten_for_csv(flat_row, "stage_b", stage_b))

    write_json(
        eval_dir / "publication_pipeline_summary.json",
        {
            "script": str(Path(__file__).resolve()),
            "tag": args.tag,
            "graph_k10_model": str(args.graph_k10_model),
            "graph_k50_model": str(args.graph_k50_model),
            "baseline_k10_model": str(args.baseline_k10_model),
            "baseline_k50_model": str(args.baseline_k50_model),
            "v18_tag": str(args.v18_tag),
            "v19_tag": str(args.v19_tag),
            "v19_variant": str(args.v19_variant),
            "horizons": horizons,
            "rows": summary_rows,
        },
    )

    csv_path = eval_dir / "publication_pipeline_summary.csv"
    if flat_rows:
        fieldnames = sorted({key for row in flat_rows for key in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)

    md_lines = [
        "# Failure Publication Pipeline Evaluation",
        "",
        f"- Graph screeners: `K10={args.graph_k10_model}`, `K50={args.graph_k50_model}`",
        f"- Baseline screeners: `K10={args.baseline_k10_model}`, `K50={args.baseline_k50_model}`",
        f"- Long-horizon node localizer source: `v18 {args.v18_tag}`",
        f"- Short-horizon node localizer source: `{args.v19_variant} {args.v19_tag}`",
        "- Stage A metrics: `hit@1`, `hit@5`, `hit@10`, `recall@5`, `precision@5`, `mean_best_rank`",
        "- Stage B metrics: same family, plus `stage_a_survival_rate` as the explicit handoff metric",
        "",
    ]
    for row in summary_rows:
        md_lines.append(f"## {row['pipeline_kind'].title()} pipeline, horizon {int(row['horizon_days'])}d")
        md_lines.append("")
        md_lines.append("Stage A")
        md_lines.append("")
        for key, value in sorted(row["stage_a_metrics"].items()):
            md_lines.append(f"- `{key}`: `{value}`")
        md_lines.append("")
        md_lines.append("Stage B")
        md_lines.append("")
        for key, value in sorted(row["stage_b_metrics"].items()):
            md_lines.append(f"- `{key}`: `{value}`")
        md_lines.append("")
    (eval_dir / "publication_pipeline_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps({"eval_dir": str(eval_dir), "rows": len(summary_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
