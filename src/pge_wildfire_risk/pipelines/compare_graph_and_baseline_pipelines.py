"""Assemble the final graph-versus-baseline comparison reported in the paper.

This is the final paper-level aggregator. It freezes one graph pipeline and one
baseline pipeline for ignition and failure, converts each stage into comparable
per-query rows, and writes the relative summaries and bootstrap confidence
intervals used in the public comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from repo_paths import analysis_root

from build_failure_local_refinement_datasets import (
    _load_stage_scores as load_failure_stage_scores,
    _subset_rows_with_split_manifest as subset_failure_rows_with_split_manifest,
    _topk_parts,
)
from build_ignition_local_refinement_tables import (
    _load_stage_a_scores as load_ignition_stage_a_scores,
    _subset_rows_with_split_manifest as subset_ignition_rows_with_split_manifest,
)
from failure_pipeline_paths import (
    DEFAULT_FAILURE_PUBLICATION_PIPELINE_ROOT,
    DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL,
    DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL,
    DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL,
    DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL,
    DEFAULT_FAILURE_PUB_SOURCE_ROOT,
    DEFAULT_FAILURE_PUB_STAGEB_V18_ROOT,
    DEFAULT_FAILURE_PUB_STAGEB_V18_TAG,
    DEFAULT_FAILURE_PUB_STAGEB_V19_ROOT,
    DEFAULT_FAILURE_PUB_STAGEB_V19_TAG,
    DEFAULT_FAILURE_PUB_STAGEB_V19_VARIANT,
    ensure_dir,
    write_json,
)
from ignition_common import coarse_dataset_dir
from ignition_pipeline_paths import (
    DEFAULT_IGNITION_PUBLICATION_PIPELINE_ROOT,
    DEFAULT_IG_PUB_BASELINE_MODEL,
    DEFAULT_IG_PUB_GRAPH_MODEL,
    DEFAULT_IG_PUB_SOURCE_ROOT,
    DEFAULT_IG_PUB_V6_ROOT,
    candidate_table_dir,
    candidate_table_path,
    default_ignition_publication_pipeline_layout,
    stage_horizon_dir as ig_stage_horizon_dir,
    stage_run_dir as ig_stage_run_dir,
)
from regional_benchmark_utils import TemporalCoarseDataset, predict_child_to_parent
from temporal_teacher_v12_utils import source_coarse_dataset_dir


DEFAULT_PUBLICATION_FINAL_ROOT = Path(
    os.environ.get(
        "PGE_PUBLICATION_PIPELINE_FINAL_ROOT",
        str(analysis_root() / "publication_pipeline_final"),
    )
)
DEFAULT_IGNITION_PIPELINE_TAG = "full_20260416_pubpipe_hier_r1"
DEFAULT_FAILURE_PIPELINE_TAG = "full_20260417_failpub_option_a_topk8_r1"
LONG_HORIZON_V18 = {30, 14, 7}
SHORT_HORIZON_V19 = {3, 1}

REPORT_METRICS = ("hit@1", "hit@5", "hit@10", "recall@5", "precision@5", "mean_best_rank")
CI_METRICS = ("hit@5", "hit@10", "recall@5", "precision@5", "mean_best_rank")
HIGHER_IS_BETTER = {
    "hit@1": True,
    "hit@5": True,
    "hit@10": True,
    "recall@5": True,
    "precision@5": True,
    "mean_best_rank": False,
    "survival_rate": True,
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the final ignition/failure publication pipelines and build relative "
            "comparison tables with bootstrap confidence intervals."
        )
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PUBLICATION_FINAL_ROOT)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--ignition-root", type=Path, default=DEFAULT_IGNITION_PUBLICATION_PIPELINE_ROOT)
    parser.add_argument("--ignition-tag", default=DEFAULT_IGNITION_PIPELINE_TAG)
    parser.add_argument("--ignition-source-root", type=Path, default=DEFAULT_IG_PUB_SOURCE_ROOT)
    parser.add_argument("--ignition-ig-v6-root", type=Path, default=DEFAULT_IG_PUB_V6_ROOT)
    parser.add_argument("--ignition-ig-v6-tag", default="full_20260326_v6_r1")
    parser.add_argument("--ignition-graph-model", default=DEFAULT_IG_PUB_GRAPH_MODEL)
    parser.add_argument("--ignition-baseline-model", default=DEFAULT_IG_PUB_BASELINE_MODEL)
    parser.add_argument("--ignition-selection-metric", default="recall@5")
    parser.add_argument("--ignition-horizons", default="30,14,7,3")
    parser.add_argument("--failure-root", type=Path, default=DEFAULT_FAILURE_PUBLICATION_PIPELINE_ROOT)
    parser.add_argument("--failure-tag", default=DEFAULT_FAILURE_PIPELINE_TAG)
    parser.add_argument("--failure-source-root", type=Path, default=DEFAULT_FAILURE_PUB_SOURCE_ROOT)
    parser.add_argument("--failure-graph-k10-model", default=DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL)
    parser.add_argument("--failure-graph-k50-model", default=DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL)
    parser.add_argument("--failure-baseline-k10-model", default=DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL)
    parser.add_argument("--failure-baseline-k50-model", default=DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL)
    parser.add_argument("--failure-selection-metric", default="pr_auc")
    parser.add_argument("--failure-topk10", type=int, default=5)
    parser.add_argument("--failure-topk50", type=int, default=8)
    parser.add_argument("--failure-v18-root", type=Path, default=DEFAULT_FAILURE_PUB_STAGEB_V18_ROOT)
    parser.add_argument("--failure-v18-tag", default=DEFAULT_FAILURE_PUB_STAGEB_V18_TAG)
    parser.add_argument("--failure-v18-stage-name", default="tree_rank")
    parser.add_argument("--failure-v19-root", type=Path, default=DEFAULT_FAILURE_PUB_STAGEB_V19_ROOT)
    parser.add_argument("--failure-v19-tag", default=DEFAULT_FAILURE_PUB_STAGEB_V19_TAG)
    parser.add_argument("--failure-v19-variant", default=DEFAULT_FAILURE_PUB_STAGEB_V19_VARIANT)
    parser.add_argument("--failure-v19-stage-name", default="precision_rerank")
    parser.add_argument("--failure-horizons", default="30,14,7,3,1")
    parser.add_argument("--plan-only", action="store_true")
    return parser


def parse_horizons(text: str) -> list[int]:
    parts = [chunk.strip() for chunk in str(text).replace("|", ",").split(",") if chunk.strip()]
    return [int(chunk) for chunk in parts]


def load_npz_table(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def split_mask(split_codes: np.ndarray, code: int) -> np.ndarray:
    return np.asarray(split_codes == int(code), dtype=bool)


def _query_groups(
    query_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    query_ids = np.asarray(query_ids, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(query_ids, kind="stable")
    q_sorted = query_ids[order]
    y_sorted = labels[order]
    s_sorted = scores[order]
    unique_q, starts, counts = np.unique(q_sorted, return_index=True, return_counts=True)
    grouped: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for qid, start, count in zip(unique_q.tolist(), starts.tolist(), counts.tolist(), strict=True):
        grouped[int(qid)] = (
            y_sorted[start : start + count].copy(),
            s_sorted[start : start + count].copy(),
        )
    return grouped


def _per_query_metric_rows(
    *,
    query_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    expected_query_ids: Iterable[int] | None = None,
    missing_candidate_count_by_query: dict[int, int] | None = None,
    default_missing_candidate_count: int = 1,
) -> pd.DataFrame:
    grouped = _query_groups(query_ids, labels, scores)
    expected = sorted(grouped.keys()) if expected_query_ids is None else [int(qid) for qid in expected_query_ids]
    rows: list[dict[str, float | int]] = []
    missing_counts = missing_candidate_count_by_query or {}
    default_missing_candidate_count = max(int(default_missing_candidate_count), 1)
    for qid in expected:
        pair = grouped.get(int(qid))
        if pair is None:
            candidate_count = max(int(missing_counts.get(int(qid), default_missing_candidate_count)), 1)
            rows.append(
                {
                    "query_id": int(qid),
                    "candidate_count": candidate_count,
                    "positive_count": 0,
                    "survived": 0.0,
                    "hit@1": 0.0,
                    "hit@5": 0.0,
                    "hit@10": 0.0,
                    "recall@5": 0.0,
                    "precision@5": 0.0,
                    "mean_best_rank": float(candidate_count + 1),
                }
            )
            continue

        y, s = pair
        candidate_count = int(y.size)
        positives = int(np.sum(y > 0.5))
        order = np.argsort(-s, kind="stable")
        y_ordered = y[order]
        positive_positions = np.flatnonzero(y_ordered > 0.5)
        best_rank = int(positive_positions[0]) + 1 if positive_positions.size > 0 else candidate_count + 1
        top5_n = max(min(5, candidate_count), 1)
        tp5 = float(np.sum(y_ordered[:top5_n] > 0.5))
        rows.append(
            {
                "query_id": int(qid),
                "candidate_count": candidate_count,
                "positive_count": positives,
                "survived": float(positives > 0),
                "hit@1": float(best_rank <= 1 and positives > 0),
                "hit@5": float(best_rank <= 5 and positives > 0),
                "hit@10": float(best_rank <= 10 and positives > 0),
                "recall@5": float(tp5 / max(float(positives), 1.0)),
                "precision@5": float(tp5 / float(top5_n)),
                "mean_best_rank": float(best_rank),
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_summary(
    rows: pd.DataFrame,
    *,
    metrics: Iterable[str],
    ci_metrics: Iterable[str],
    iterations: int,
    seed: int,
) -> dict[str, float]:
    out: dict[str, float] = {"n_queries": float(len(rows))}
    if rows.empty:
        for metric in metrics:
            out[metric] = float("nan")
        for metric in ci_metrics:
            out[f"{metric}_ci_low"] = float("nan")
            out[f"{metric}_ci_high"] = float("nan")
        return out

    rng = np.random.default_rng(int(seed))
    n = int(len(rows))
    sample_idx = rng.integers(0, n, size=(int(max(iterations, 1)), n))
    for metric in metrics:
        arr = rows[metric].to_numpy(dtype=np.float64)
        out[metric] = float(np.mean(arr))
    if "survived" in rows.columns:
        out["survival_rate"] = float(np.mean(rows["survived"].to_numpy(dtype=np.float64)))
    for metric in ci_metrics:
        arr = rows[metric].to_numpy(dtype=np.float64)
        if n == 1:
            low = high = float(arr[0])
        else:
            boot = np.mean(arr[sample_idx], axis=1)
            low = float(np.percentile(boot, 2.5))
            high = float(np.percentile(boot, 97.5))
        out[f"{metric}_ci_low"] = low
        out[f"{metric}_ci_high"] = high
    return out


def _winner(metric: str, graph_value: float, baseline_value: float) -> str:
    if np.isnan(graph_value) and np.isnan(baseline_value):
        return "tie"
    if np.isnan(graph_value):
        return "baseline"
    if np.isnan(baseline_value):
        return "graph"
    if np.isclose(graph_value, baseline_value, atol=1e-12, rtol=1e-12):
        return "tie"
    higher = HIGHER_IS_BETTER.get(metric, True)
    return ("graph" if graph_value > baseline_value else "baseline") if higher else ("graph" if graph_value < baseline_value else "baseline")


def _build_stage_long_rows(
    *,
    problem: str,
    horizon_days: int,
    stage_label: str,
    graph_summary: dict[str, float],
    baseline_summary: dict[str, float],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    metric_names = list(REPORT_METRICS)
    if stage_label == "End-to-end":
        metric_names.append("survival_rate")
    for metric in metric_names:
        graph_value = float(graph_summary.get(metric, float("nan")))
        baseline_value = float(baseline_summary.get(metric, float("nan")))
        rows.append(
            {
                "problem": problem,
                "horizon_days": int(horizon_days),
                "stage": stage_label,
                "metric": metric,
                "graph": graph_value,
                "baseline": baseline_value,
                "delta_graph_minus_baseline": float(graph_value - baseline_value) if not (np.isnan(graph_value) or np.isnan(baseline_value)) else float("nan"),
                "winner": _winner(metric, graph_value, baseline_value),
                "higher_is_better": bool(HIGHER_IS_BETTER.get(metric, True)),
                "graph_ci_low": float(graph_summary.get(f"{metric}_ci_low", float("nan"))),
                "graph_ci_high": float(graph_summary.get(f"{metric}_ci_high", float("nan"))),
                "baseline_ci_low": float(baseline_summary.get(f"{metric}_ci_low", float("nan"))),
                "baseline_ci_high": float(baseline_summary.get(f"{metric}_ci_high", float("nan"))),
                "graph_n_queries": int(round(graph_summary.get("n_queries", 0.0))),
                "baseline_n_queries": int(round(baseline_summary.get("n_queries", 0.0))),
            }
        )
    return rows


def _build_wide_rows(long_df: pd.DataFrame) -> pd.DataFrame:
    wide_rows: list[dict[str, object]] = []
    for keys, group in long_df.groupby(["problem", "horizon_days", "stage"], sort=True):
        row = {"problem": keys[0], "horizon_days": keys[1], "stage": keys[2]}
        for _, entry in group.iterrows():
            metric = str(entry["metric"])
            row[f"graph_{metric}"] = entry["graph"]
            row[f"baseline_{metric}"] = entry["baseline"]
            row[f"delta_{metric}"] = entry["delta_graph_minus_baseline"]
            row[f"winner_{metric}"] = entry["winner"]
            if pd.notna(entry["graph_ci_low"]):
                row[f"graph_{metric}_ci_low"] = entry["graph_ci_low"]
                row[f"graph_{metric}_ci_high"] = entry["graph_ci_high"]
            if pd.notna(entry["baseline_ci_low"]):
                row[f"baseline_{metric}_ci_low"] = entry["baseline_ci_low"]
                row[f"baseline_{metric}_ci_high"] = entry["baseline_ci_high"]
        wide_rows.append(row)
    return pd.DataFrame(wide_rows)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_dataframe_csv(path: Path, frame: pd.DataFrame) -> None:
    ensure_dir(path.parent)
    frame.to_csv(path, index=False)


def _ignition_stage_a_rows(
    *,
    pipeline_kind: str,
    horizon_days: int,
    source_root: Path,
    ig_v6_root: Path,
    ig_v6_tag: str,
    graph_model: str,
    baseline_model: str,
    selection_metric: str,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, str]]:
    k50_dir = coarse_dataset_dir(source_root, horizon_days, 50)
    k150_dir = coarse_dataset_dir(source_root, horizon_days, 150)
    k50_dataset = TemporalCoarseDataset(k50_dir)
    k150_dataset = TemporalCoarseDataset(k150_dir)
    selected_rows, split_manifest = subset_ignition_rows_with_split_manifest(k150_dataset.event_index, k150_dataset.split_manifest, None)
    source_indices = [int(row["source_dataset_index"]) for row in selected_rows]
    query_ids = np.asarray([int(row["event_id"]) for row in selected_rows], dtype=np.int64)
    scores, meta = load_ignition_stage_a_scores(
        pipeline_kind=pipeline_kind,
        graph_model=graph_model,
        baseline_model=baseline_model,
        source_root=source_root,
        ig_v6_root=ig_v6_root,
        ig_v6_tag=ig_v6_tag,
        dataset=k50_dataset,
        rows=source_indices,
        horizon_days=horizon_days,
        k_value=50,
        selection_metric=selection_metric,
    )
    labels = np.stack([k50_dataset.data_list[source_idx].y.detach().cpu().numpy().reshape(-1) for source_idx in source_indices], axis=0).astype(np.float32)
    split_codes = np.full(len(selected_rows), -1, dtype=np.int8)
    split_codes[np.asarray(split_manifest["train_indices"], dtype=np.int64)] = 0
    split_codes[np.asarray(split_manifest["val_indices"], dtype=np.int64)] = 1
    split_codes[np.asarray(split_manifest["test_indices"], dtype=np.int64)] = 2
    test_mask = split_codes == 2
    test_query_ids = query_ids[test_mask]
    rows_df = _per_query_metric_rows(
        query_ids=np.repeat(test_query_ids, scores.shape[1]),
        labels=labels[test_mask].reshape(-1),
        scores=scores[test_mask].reshape(-1),
        expected_query_ids=test_query_ids.tolist(),
        default_missing_candidate_count=int(scores.shape[1]),
    )
    rows_df["problem"] = "ignition"
    rows_df["pipeline_kind"] = pipeline_kind
    rows_df["horizon_days"] = int(horizon_days)
    rows_df["stage"] = "Stage A"
    rows_df["screen_model_name"] = meta["screen_model_name"]
    return rows_df, test_query_ids, meta


def _ignition_stage_b_rows(
    *,
    pipeline_kind: str,
    horizon_days: int,
    layout,
    tag: str,
    expected_query_ids: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from catboost import CatBoostClassifier

    pred_dir = candidate_table_dir(layout, tag=tag, pipeline_kind=pipeline_kind, horizon_days=horizon_days, kind="predicted")
    pred_table = load_npz_table(candidate_table_path(pred_dir))
    run_dir = ig_stage_run_dir(layout, stage_name="publication_local150", tag=tag, pipeline_kind=pipeline_kind)
    horizon_train_dir = ig_stage_horizon_dir(run_dir, horizon_days)
    model = CatBoostClassifier()
    model.load_model(str(horizon_train_dir / "local_k150_model.cbm"))
    test_mask = split_mask(pred_table["split_code"], 2)
    x_test = pred_table["x"][test_mask].astype(np.float32)
    y_test = pred_table["y"][test_mask].astype(np.float32)
    q_test = pred_table["event_id"][test_mask].astype(np.int64)
    test_scores = model.predict_proba(x_test)[:, 1].astype(np.float32)
    count_by_query = {int(qid): int(np.sum(q_test == int(qid))) for qid in np.unique(q_test)}
    default_missing = max(count_by_query.values(), default=1)
    end_rows = _per_query_metric_rows(
        query_ids=q_test,
        labels=y_test,
        scores=test_scores,
        expected_query_ids=expected_query_ids.tolist(),
        missing_candidate_count_by_query=count_by_query,
        default_missing_candidate_count=default_missing,
    )
    end_rows["problem"] = "ignition"
    end_rows["pipeline_kind"] = pipeline_kind
    end_rows["horizon_days"] = int(horizon_days)
    end_rows["stage"] = "End-to-end"
    conditional_rows = end_rows[end_rows["survived"] > 0.5].copy()
    conditional_rows["stage"] = "Stage B"
    return conditional_rows, end_rows


def _failure_stage_a_rows(
    *,
    pipeline_kind: str,
    horizon_days: int,
    source_root: Path,
    graph_k10_model: str,
    graph_k50_model: str,
    baseline_k10_model: str,
    baseline_k50_model: str,
    selection_metric: str,
    topk10: int,
    topk50: int,
) -> tuple[pd.DataFrame, np.ndarray, dict[int, tuple[int, ...]], dict[str, str]]:
    k10_model, k50_model = (graph_k10_model, graph_k50_model) if pipeline_kind == "graph" else (baseline_k10_model, baseline_k50_model)
    k10_dir = source_coarse_dataset_dir(source_root, horizon_days, 10)
    k50_dir = source_coarse_dataset_dir(source_root, horizon_days, 50)
    k10_dataset = TemporalCoarseDataset(k10_dir)
    k50_dataset = TemporalCoarseDataset(k50_dir)
    rows, split_manifest = subset_failure_rows_with_split_manifest(k50_dataset, None)
    k10_row_by_event = {int(event_id): idx for idx, event_id in enumerate(k10_dataset.event_ids)}
    k50_row_by_event = {int(event_id): idx for idx, event_id in enumerate(k50_dataset.event_ids)}
    k10_rows = [k10_row_by_event[int(row["event_id"])] for row in rows]
    k50_rows = [k50_row_by_event[int(row["event_id"])] for row in rows]
    k10_scores, k10_meta = load_failure_stage_scores(source_root=source_root, dataset=k10_dataset, rows=k10_rows, horizon_days=horizon_days, k_value=10, model_kind=k10_model, selection_metric=selection_metric)
    k50_scores, k50_meta = load_failure_stage_scores(source_root=source_root, dataset=k50_dataset, rows=k50_rows, horizon_days=horizon_days, k_value=50, model_kind=k50_model, selection_metric=selection_metric)
    labels = np.stack([k50_dataset.data_list[source_idx].y.detach().cpu().numpy().reshape(-1) for source_idx in k50_rows], axis=0).astype(np.float32)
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
    rows_df = _per_query_metric_rows(
        query_ids=np.repeat(test_event_ids, masked_scores.shape[1]),
        labels=labels[test_mask].reshape(-1),
        scores=masked_scores[test_mask].reshape(-1),
        expected_query_ids=test_event_ids.tolist(),
        default_missing_candidate_count=int(masked_scores.shape[1]),
    )
    rows_df["problem"] = "failure"
    rows_df["pipeline_kind"] = pipeline_kind
    rows_df["horizon_days"] = int(horizon_days)
    rows_df["stage"] = "Stage A"
    rows_df["k10_screen_model"] = k10_meta["screen_model_name"]
    rows_df["k50_screen_model"] = k50_meta["screen_model_name"]
    shortlist_test = {int(event_id): tuple(int(x) for x in shortlist_by_event[int(event_id)]) for event_id in test_event_ids.tolist()}
    meta = {"k10_screen_model": str(k10_meta["screen_model_name"]), "k50_screen_model": str(k50_meta["screen_model_name"])}
    return rows_df, test_event_ids, shortlist_test, meta


def _failure_stage_b_rows(
    *,
    horizon_days: int,
    source_root: Path,
    v18_root: Path,
    v18_tag: str,
    v18_stage_name: str,
    v19_root: Path,
    v19_tag: str,
    v19_variant: str,
    v19_stage_name: str,
    stage_a_event_ids: np.ndarray,
    shortlist_by_event: dict[int, tuple[int, ...]],
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    from evaluate_failure_pipeline import _load_v18_stage_b, _load_v19_stage_b

    if int(horizon_days) in LONG_HORIZON_V18:
        table, scores, stage_b_model_name = _load_v18_stage_b(root=v18_root, tag=v18_tag, stage_name=v18_stage_name, horizon_days=horizon_days, allowed_event_ids=stage_a_event_ids)
    elif int(horizon_days) in SHORT_HORIZON_V19:
        table, scores, stage_b_model_name = _load_v19_stage_b(root=v19_root, tag=v19_tag, variant=v19_variant, stage_name=v19_stage_name, horizon_days=horizon_days, allowed_event_ids=stage_a_event_ids)
    else:
        raise ValueError(f"Unsupported failure horizon for Stage B: {horizon_days}")

    k50_dir = source_coarse_dataset_dir(source_root, horizon_days, 50)
    node_to_part = np.load(k50_dir / "node_to_part.npy").astype(np.int64)
    test_mask = split_mask(table["split_code"], 2)
    event_ids_full = table["event_id"][test_mask].astype(np.int64)
    labels_full = table["y"][test_mask].astype(np.float32)
    scores_full = scores[test_mask].astype(np.float32)
    node_ids_full = table["node_id"][test_mask].astype(np.int64)
    k50_parts_full = node_to_part[node_ids_full]
    full_candidate_count_by_query = {int(event_id): int(np.sum(event_ids_full == int(event_id))) for event_id in np.unique(event_ids_full)}
    keep = np.asarray([int(k50_part) in shortlist_by_event.get(int(event_id), ()) for event_id, k50_part in zip(event_ids_full.tolist(), k50_parts_full.tolist(), strict=True)], dtype=bool)
    filtered_query_ids = event_ids_full[keep]
    filtered_labels = labels_full[keep]
    filtered_scores = scores_full[keep]
    default_missing = max(full_candidate_count_by_query.values(), default=1)
    end_rows = _per_query_metric_rows(
        query_ids=filtered_query_ids,
        labels=filtered_labels,
        scores=filtered_scores,
        expected_query_ids=stage_a_event_ids.tolist(),
        missing_candidate_count_by_query=full_candidate_count_by_query,
        default_missing_candidate_count=default_missing,
    )
    end_rows["problem"] = "failure"
    end_rows["horizon_days"] = int(horizon_days)
    end_rows["stage"] = "End-to-end"
    conditional_rows = end_rows[end_rows["survived"] > 0.5].copy()
    conditional_rows["stage"] = "Stage B"
    return conditional_rows, end_rows, stage_b_model_name


def _summarize_problem(
    *,
    problem: str,
    stage_frames: dict[tuple[str, int, str], pd.DataFrame],
    output_dir: Path,
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    long_rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, object]] = []
    for horizon_days in sorted({key[1] for key in stage_frames.keys()}, reverse=True):
        for stage_label in ("Stage A", "Stage B", "End-to-end"):
            graph_rows = stage_frames.get(("graph", horizon_days, stage_label), pd.DataFrame())
            baseline_rows = stage_frames.get(("baseline", horizon_days, stage_label), pd.DataFrame())
            if graph_rows.empty and baseline_rows.empty:
                continue
            graph_summary = _bootstrap_summary(graph_rows, metrics=REPORT_METRICS, ci_metrics=CI_METRICS, iterations=bootstrap_iterations, seed=bootstrap_seed + int(horizon_days) * 17 + len(stage_label))
            baseline_summary = _bootstrap_summary(baseline_rows, metrics=REPORT_METRICS, ci_metrics=CI_METRICS, iterations=bootstrap_iterations, seed=bootstrap_seed + 10000 + int(horizon_days) * 19 + len(stage_label))
            long_rows.extend(_build_stage_long_rows(problem=problem, horizon_days=horizon_days, stage_label=stage_label, graph_summary=graph_summary, baseline_summary=baseline_summary))
            meta_rows.append(
                {
                    "problem": problem,
                    "horizon_days": int(horizon_days),
                    "stage": stage_label,
                    "graph_n_queries": int(round(graph_summary.get("n_queries", 0.0))),
                    "baseline_n_queries": int(round(baseline_summary.get("n_queries", 0.0))),
                }
            )
    long_df = pd.DataFrame(long_rows)
    wide_df = _build_wide_rows(long_df)
    if meta_rows:
        wide_df = wide_df.merge(pd.DataFrame(meta_rows), on=["problem", "horizon_days", "stage"], how="left")
    _write_dataframe_csv(output_dir / f"{problem}_relative_comparison_long.csv", long_df)
    _write_dataframe_csv(output_dir / f"{problem}_relative_comparison_wide.csv", wide_df)
    return long_df, wide_df


def _write_problem_query_outputs(output_dir: Path, stage_frames: dict[tuple[str, int, str], pd.DataFrame]) -> None:
    rows: list[pd.DataFrame] = []
    for (pipeline_kind, horizon_days, stage_label), frame in stage_frames.items():
        if frame.empty:
            continue
        tagged = frame.copy()
        tagged["pipeline_kind"] = pipeline_kind
        tagged["horizon_days"] = int(horizon_days)
        tagged["stage"] = stage_label
        rows.append(tagged)
    combined = pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()
    _write_dataframe_csv(output_dir / "query_level_metrics.csv", combined)


def _freeze_ignition_manifest(args: argparse.Namespace, output_dir: Path) -> dict:
    manifest = {
        "problem": "ignition",
        "frozen_pipeline_version": "v1",
        "pipeline_root": str(Path(args.ignition_root)),
        "pipeline_tag": str(args.ignition_tag),
        "graph_pipeline": {
            "stage_a": {"role": "regional_screening", "spatial_resolution": "K=50", "model_family": str(args.ignition_graph_model), "selection_metric": str(args.ignition_selection_metric)},
            "stage_b": {"role": "local_K150_refinement", "model_family": "local_hybrid_k150_refinement", "pipeline_tag": str(args.ignition_tag)},
        },
        "baseline_pipeline": {
            "stage_a": {"role": "regional_screening", "spatial_resolution": "K=50", "model_family": str(args.ignition_baseline_model), "selection_metric": str(args.ignition_selection_metric)},
            "stage_b": {"role": "local_K150_refinement", "model_family": "local_hybrid_k150_refinement", "pipeline_tag": str(args.ignition_tag)},
        },
        "horizons_days": parse_horizons(args.ignition_horizons),
        "evaluation_metric_family": list(REPORT_METRICS),
        "bootstrap_ci_metrics": list(CI_METRICS),
    }
    write_json(output_dir / "ignition_frozen_pipeline_manifest.json", manifest)
    return manifest


def _freeze_failure_manifest(args: argparse.Namespace, output_dir: Path) -> dict:
    manifest = {
        "problem": "failure",
        "frozen_pipeline_version": "option_a_v1",
        "pipeline_root": str(Path(args.failure_root)),
        "pipeline_tag": str(args.failure_tag),
        "graph_pipeline": {
            "stage_a": {"role": "regional_screening", "spatial_resolution": ["K=10", "K=50"], "k10_model_family": str(args.failure_graph_k10_model), "k50_model_family": str(args.failure_graph_k50_model), "selection_metric": str(args.failure_selection_metric), "topk10": int(args.failure_topk10), "topk50": int(args.failure_topk50)},
            "stage_b": {
                "role": "node_localization",
                "long_horizon_model": {"family": "v18_tree_rank", "root": str(Path(args.failure_v18_root)), "tag": str(args.failure_v18_tag), "stage_name": str(args.failure_v18_stage_name), "horizons_days": [30, 14, 7]},
                "short_horizon_model": {"family": str(args.failure_v19_variant), "root": str(Path(args.failure_v19_root)), "tag": str(args.failure_v19_tag), "stage_name": str(args.failure_v19_stage_name), "horizons_days": [3, 1]},
            },
        },
        "baseline_pipeline": {
            "stage_a": {"role": "regional_screening", "spatial_resolution": ["K=10", "K=50"], "k10_model_family": str(args.failure_baseline_k10_model), "k50_model_family": str(args.failure_baseline_k50_model), "selection_metric": str(args.failure_selection_metric), "topk10": int(args.failure_topk10), "topk50": int(args.failure_topk50)},
            "stage_b": "Same frozen node-localization branch as graph pipeline",
        },
        "horizons_days": parse_horizons(args.failure_horizons),
        "evaluation_metric_family": list(REPORT_METRICS),
        "bootstrap_ci_metrics": list(CI_METRICS),
    }
    write_json(output_dir / "failure_frozen_pipeline_manifest.json", manifest)
    return manifest


def _write_markdown_summary(path: Path, *, ignition_long: pd.DataFrame, failure_long: pd.DataFrame, manifest_root: Path) -> None:
    lines = [
        "# Publication Pipeline Final Comparison",
        "",
        "This report freezes one final graph pipeline and one final baseline pipeline for ignition and failure,",
        "then compares them with the same ranking and shortlist metric family across Stage A, Stage B, and end-to-end.",
        "",
        f"- Frozen manifests: `{manifest_root}`",
        "- Metrics with bootstrap 95% CIs: `hit@5`, `hit@10`, `recall@5`, `precision@5`, `mean_best_rank`",
        "",
    ]
    for title, frame in (("Ignition", ignition_long), ("Failure", failure_long)):
        lines.append(f"## {title}")
        lines.append("")
        if frame.empty:
            lines.append("_No rows available._")
            lines.append("")
            continue
        for horizon_days in sorted(frame["horizon_days"].unique().tolist(), reverse=True):
            lines.append(f"### {int(horizon_days)}d")
            lines.append("")
            subset = frame[(frame["horizon_days"] == int(horizon_days)) & (frame["metric"].isin(["hit@5", "hit@10", "recall@5", "precision@5", "mean_best_rank", "survival_rate"]))]
            for stage_label in ("Stage A", "Stage B", "End-to-end"):
                stage_subset = subset[subset["stage"] == stage_label]
                if stage_subset.empty:
                    continue
                lines.append(f"- **{stage_label}**")
                for _, row in stage_subset.iterrows():
                    lines.append(f"  - `{row['metric']}`: graph `{row['graph']:.4f}` vs baseline `{row['baseline']:.4f}` (delta `{row['delta_graph_minus_baseline']:.4f}`, winner `{row['winner']}`)")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _run_ignition_analysis(args: argparse.Namespace, output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    problem_dir = ensure_dir(output_root / "ignition")
    layout = default_ignition_publication_pipeline_layout(args.ignition_root)
    stage_frames: dict[tuple[str, int, str], pd.DataFrame] = {}
    metadata_rows: list[dict[str, object]] = []
    print(f"[publication-final] ignition analysis start: horizons={parse_horizons(args.ignition_horizons)}", file=sys.stderr, flush=True)
    # Freeze both released ignition pipelines under one metric family so the
    # relative comparison is about modeling choices rather than data splits.
    for pipeline_kind in ("graph", "baseline"):
        for horizon_days in parse_horizons(args.ignition_horizons):
            print(f"[publication-final] ignition {pipeline_kind} {horizon_days}d: stage A", file=sys.stderr, flush=True)
            stage_a_rows, expected_query_ids, stage_a_meta = _ignition_stage_a_rows(
                pipeline_kind=pipeline_kind,
                horizon_days=horizon_days,
                source_root=Path(args.ignition_source_root),
                ig_v6_root=Path(args.ignition_ig_v6_root),
                ig_v6_tag=str(args.ignition_ig_v6_tag),
                graph_model=str(args.ignition_graph_model),
                baseline_model=str(args.ignition_baseline_model),
                selection_metric=str(args.ignition_selection_metric),
            )
            stage_b_rows, end_rows = _ignition_stage_b_rows(
                pipeline_kind=pipeline_kind,
                horizon_days=horizon_days,
                layout=layout,
                tag=str(args.ignition_tag),
                expected_query_ids=expected_query_ids,
            )
            stage_frames[(pipeline_kind, int(horizon_days), "Stage A")] = stage_a_rows
            stage_frames[(pipeline_kind, int(horizon_days), "Stage B")] = stage_b_rows
            stage_frames[(pipeline_kind, int(horizon_days), "End-to-end")] = end_rows
            metadata_rows.append({"problem": "ignition", "pipeline_kind": pipeline_kind, "horizon_days": int(horizon_days), "stage_a_screen_model": stage_a_meta["screen_model_name"], "stage_b_model": "local_hybrid_k150_refinement"})
            print(f"[publication-final] ignition {pipeline_kind} {horizon_days}d: stage B/end complete", file=sys.stderr, flush=True)
    _write_problem_query_outputs(problem_dir, stage_frames)
    _write_csv(problem_dir / "model_metadata.csv", metadata_rows)
    print("[publication-final] ignition summaries", file=sys.stderr, flush=True)
    return _summarize_problem(problem="ignition", stage_frames=stage_frames, output_dir=problem_dir, bootstrap_iterations=int(args.bootstrap_iterations), bootstrap_seed=int(args.bootstrap_seed))


def _run_failure_analysis(args: argparse.Namespace, output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    problem_dir = ensure_dir(output_root / "failure")
    stage_frames: dict[tuple[str, int, str], pd.DataFrame] = {}
    metadata_rows: list[dict[str, object]] = []
    print(f"[publication-final] failure analysis start: horizons={parse_horizons(args.failure_horizons)}", file=sys.stderr, flush=True)
    # Freeze both released failure pipelines under one metric family so the
    # relative comparison is about modeling choices rather than data splits.
    for pipeline_kind in ("graph", "baseline"):
        for horizon_days in parse_horizons(args.failure_horizons):
            print(f"[publication-final] failure {pipeline_kind} {horizon_days}d: stage A", file=sys.stderr, flush=True)
            stage_a_rows, expected_event_ids, shortlist_by_event, stage_a_meta = _failure_stage_a_rows(
                pipeline_kind=pipeline_kind,
                horizon_days=horizon_days,
                source_root=Path(args.failure_source_root),
                graph_k10_model=str(args.failure_graph_k10_model),
                graph_k50_model=str(args.failure_graph_k50_model),
                baseline_k10_model=str(args.failure_baseline_k10_model),
                baseline_k50_model=str(args.failure_baseline_k50_model),
                selection_metric=str(args.failure_selection_metric),
                topk10=int(args.failure_topk10),
                topk50=int(args.failure_topk50),
            )
            stage_b_rows, end_rows, stage_b_model_name = _failure_stage_b_rows(
                horizon_days=horizon_days,
                source_root=Path(args.failure_source_root),
                v18_root=Path(args.failure_v18_root),
                v18_tag=str(args.failure_v18_tag),
                v18_stage_name=str(args.failure_v18_stage_name),
                v19_root=Path(args.failure_v19_root),
                v19_tag=str(args.failure_v19_tag),
                v19_variant=str(args.failure_v19_variant),
                v19_stage_name=str(args.failure_v19_stage_name),
                stage_a_event_ids=expected_event_ids,
                shortlist_by_event=shortlist_by_event,
            )
            stage_a_rows["pipeline_kind"] = pipeline_kind
            stage_b_rows["pipeline_kind"] = pipeline_kind
            end_rows["pipeline_kind"] = pipeline_kind
            stage_frames[(pipeline_kind, int(horizon_days), "Stage A")] = stage_a_rows
            stage_frames[(pipeline_kind, int(horizon_days), "Stage B")] = stage_b_rows
            stage_frames[(pipeline_kind, int(horizon_days), "End-to-end")] = end_rows
            metadata_rows.append({"problem": "failure", "pipeline_kind": pipeline_kind, "horizon_days": int(horizon_days), "stage_a_k10_model": stage_a_meta["k10_screen_model"], "stage_a_k50_model": stage_a_meta["k50_screen_model"], "stage_b_model": stage_b_model_name})
            print(f"[publication-final] failure {pipeline_kind} {horizon_days}d: stage B/end complete", file=sys.stderr, flush=True)
    _write_problem_query_outputs(problem_dir, stage_frames)
    _write_csv(problem_dir / "model_metadata.csv", metadata_rows)
    print("[publication-final] failure summaries", file=sys.stderr, flush=True)
    return _summarize_problem(problem="failure", stage_frames=stage_frames, output_dir=problem_dir, bootstrap_iterations=int(args.bootstrap_iterations), bootstrap_seed=int(args.bootstrap_seed))


def main() -> int:
    args = build_arg_parser().parse_args()
    output_root = ensure_dir(Path(args.output_root) / str(args.tag))
    manifests_dir = ensure_dir(output_root / "frozen_pipeline_manifests")
    write_json(output_root / "run_manifest.json", {"script": str(Path(__file__).resolve()), "tag": str(args.tag), "bootstrap_iterations": int(args.bootstrap_iterations), "bootstrap_seed": int(args.bootstrap_seed), "ignition_pipeline_tag": str(args.ignition_tag), "failure_pipeline_tag": str(args.failure_tag)})
    print(f"[publication-final] output_root={output_root}", file=sys.stderr, flush=True)
    ignition_manifest = _freeze_ignition_manifest(args, manifests_dir)
    failure_manifest = _freeze_failure_manifest(args, manifests_dir)
    if args.plan_only:
        print(json.dumps({"output_root": str(output_root), "ignition_manifest": ignition_manifest, "failure_manifest": failure_manifest}, indent=2))
        return 0

    ignition_long, ignition_wide = _run_ignition_analysis(args, output_root)
    failure_long, failure_wide = _run_failure_analysis(args, output_root)
    combined_long = pd.concat([ignition_long, failure_long], ignore_index=True, sort=False)
    combined_wide = pd.concat([ignition_wide, failure_wide], ignore_index=True, sort=False)
    _write_dataframe_csv(output_root / "publication_pipeline_relative_comparison_long.csv", combined_long)
    _write_dataframe_csv(output_root / "publication_pipeline_relative_comparison_wide.csv", combined_wide)
    _write_markdown_summary(output_root / "publication_pipeline_relative_summary.md", ignition_long=ignition_long, failure_long=failure_long, manifest_root=manifests_dir)
    print(json.dumps({"output_root": str(output_root), "ignition_rows": int(len(ignition_long)), "failure_rows": int(len(failure_long)), "combined_rows": int(len(combined_long))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
