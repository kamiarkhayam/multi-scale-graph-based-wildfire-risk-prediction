"""Evaluate the end-to-end ignition pipeline reported in the paper.

This freezes one Stage A screener family and one Stage B local reranker family,
then reports shortlist quality, local reranking quality, and end-to-end handoff
metrics for the ignition task.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from build_ignition_local_refinement_tables import (
    _load_stage_a_scores,
    _subset_rows_with_split_manifest,
)
from ignition_common import coarse_dataset_dir
from ignition_pipeline_paths import (
    DEFAULT_IG_PUB_BASELINE_MODEL,
    DEFAULT_IG_PUB_GRAPH_MODEL,
    DEFAULT_IG_PUB_HORIZONS,
    DEFAULT_IG_PUB_SOURCE_ROOT,
    DEFAULT_IG_PUB_V6_ROOT,
    candidate_table_dir,
    candidate_table_path,
    default_ignition_publication_pipeline_layout,
    parse_horizon_csv,
    pipeline_name_slug,
    scorer_description,
    stage_eval_dir,
    stage_horizon_dir,
    stage_run_dir,
    write_json,
)
from regional_benchmark_utils import TemporalCoarseDataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen graph vs baseline ignition publication pipelines."
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_IG_PUB_SOURCE_ROOT)
    parser.add_argument("--ig-v6-root", type=Path, default=DEFAULT_IG_PUB_V6_ROOT)
    parser.add_argument("--ig-v6-tag", default="full_20260326_v6_r1")
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--graph-model", default=DEFAULT_IG_PUB_GRAPH_MODEL)
    parser.add_argument("--baseline-model", default=DEFAULT_IG_PUB_BASELINE_MODEL)
    parser.add_argument("--stage-name", default="publication_local150")
    parser.add_argument("--eval-stage-name", default="eval_publication_pipeline")
    parser.add_argument("--horizons", default="30,14,7,3")
    parser.add_argument("--selection-metric", default="recall@5")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def _load_table_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def _split_mask(split_codes: np.ndarray, code: int) -> np.ndarray:
    return np.asarray(split_codes == int(code), dtype=bool)


def _ranking_metrics(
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
            top_idx = order[: min(int(k), int(order.size))]
            tp = float(np.sum(y[top_idx] > 0.5))
            hit_acc[k] += float(tp > 0.0)
            recall_acc[k] += tp / max(positives, 1.0)
            precision_acc[k] += tp / float(max(min(int(k), int(order.size)), 1))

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


def _stage_a_metrics(
    *,
    pipeline_kind: str,
    graph_model: str,
    baseline_model: str,
    source_root: Path,
    ig_v6_root: Path,
    ig_v6_tag: str,
    horizon_days: int,
    selection_metric: str,
    max_events: int | None,
) -> dict[str, float]:
    """Measure the released Stage A ignition shortlist at the regional level."""
    k50_dir = coarse_dataset_dir(source_root, horizon_days, 50)
    k150_dir = coarse_dataset_dir(source_root, horizon_days, 150)
    k50_dataset = TemporalCoarseDataset(k50_dir)
    k150_dataset = TemporalCoarseDataset(k150_dir)
    selected_rows, split_manifest = _subset_rows_with_split_manifest(
        k150_dataset.event_index,
        k150_dataset.split_manifest,
        max_events,
    )
    source_indices = [int(row["source_dataset_index"]) for row in selected_rows]
    query_ids = np.asarray([int(row["event_id"]) for row in selected_rows], dtype=np.int64)
    scores, meta = _load_stage_a_scores(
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
    labels = np.stack(
        [k50_dataset.data_list[source_idx].y.detach().cpu().numpy().reshape(-1) for source_idx in source_indices],
        axis=0,
    ).astype(np.float32)
    split_codes = np.full(len(selected_rows), -1, dtype=np.int8)
    split_codes[np.asarray(split_manifest["train_indices"], dtype=np.int64)] = 0
    split_codes[np.asarray(split_manifest["val_indices"], dtype=np.int64)] = 1
    split_codes[np.asarray(split_manifest["test_indices"], dtype=np.int64)] = 2
    test_mask = split_codes == 2
    test_query_ids = np.repeat(query_ids[test_mask], scores.shape[1])
    stage_metrics = _ranking_metrics(
        query_ids=test_query_ids,
        labels=labels[test_mask].reshape(-1),
        scores=scores[test_mask].reshape(-1),
        topk=(1, 5, 10),
    )
    stage_metrics["screen_model_name"] = meta["screen_model_name"]
    stage_metrics["screen_run_dir"] = meta["screen_run_dir"]
    return stage_metrics


def _stage_b_metrics(
    *,
    layout,
    tag: str,
    stage_name: str,
    pipeline_kind: str,
    horizon_days: int,
) -> dict[str, float]:
    """Measure the released Stage B ignition reranker on predicted candidate tables."""
    pred_dir = candidate_table_dir(
        layout, tag=tag, pipeline_kind=pipeline_kind, horizon_days=horizon_days, kind="predicted"
    )
    pred_table = _load_table_npz(candidate_table_path(pred_dir))
    run_dir = stage_run_dir(layout, stage_name=stage_name, tag=tag, pipeline_kind=pipeline_kind)
    horizon_train_dir = stage_horizon_dir(run_dir, horizon_days)

    model = CatBoostClassifier()
    model.load_model(str(horizon_train_dir / "local_k150_model.cbm"))

    test_mask = _split_mask(pred_table["split_code"], 2)
    x_test = pred_table["x"][test_mask].astype(np.float32)
    y_test = pred_table["y"][test_mask].astype(np.float32)
    q_test = pred_table["event_id"][test_mask].astype(np.int64)
    test_scores = model.predict_proba(x_test)[:, 1].astype(np.float32)
    local_metrics = _ranking_metrics(query_ids=q_test, labels=y_test, scores=test_scores, topk=(1, 5, 10))
    local_metrics["stage_a_survival_rate"] = float(local_metrics["candidate_coverage"])
    local_metrics["pipeline_hit@1"] = float(local_metrics["hit@1"])
    local_metrics["pipeline_hit@5"] = float(local_metrics["hit@5"])
    local_metrics["pipeline_hit@10"] = float(local_metrics["hit@10"])
    return local_metrics


def _flatten_for_csv(row: dict, prefix: str, payload: dict) -> dict:
    out = dict(row)
    for key, value in payload.items():
        out[f"{prefix}_{key}"] = value
    return out


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_ignition_publication_pipeline_layout(args.modeling_root)
    horizons = parse_horizon_csv(args.horizons) if args.horizons else list(DEFAULT_IG_PUB_HORIZONS)
    eval_dir = stage_eval_dir(layout, eval_stage_name=args.eval_stage_name, tag=args.tag)
    eval_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "tag": args.tag,
        "graph_model": str(args.graph_model),
        "baseline_model": str(args.baseline_model),
        "horizons": horizons,
        "source_root": str(args.source_root),
        "ig_v6_root": str(args.ig_v6_root),
        "ig_v6_tag": str(args.ig_v6_tag),
        "description": "Frozen ignition publication pipeline evaluation: graph vs baseline, same K50 shortlist -> local K150 reranker structure.",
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
            stage_a = _stage_a_metrics(
                pipeline_kind=pipeline_kind,
                graph_model=str(args.graph_model),
                baseline_model=str(args.baseline_model),
                source_root=args.source_root,
                ig_v6_root=args.ig_v6_root,
                ig_v6_tag=args.ig_v6_tag,
                horizon_days=horizon,
                selection_metric=str(args.selection_metric),
                max_events=args.max_events,
            )
            stage_b = _stage_b_metrics(
                layout=layout,
                tag=args.tag,
                stage_name=args.stage_name,
                pipeline_kind=pipeline_kind,
                horizon_days=horizon,
            )
            row = {
                "pipeline_kind": pipeline_name_slug(pipeline_kind),
                "horizon_days": int(horizon),
                "description": scorer_description(pipeline_kind, str(args.baseline_model), str(args.graph_model)),
                "stage_a_metrics": stage_a,
                "stage_b_metrics": stage_b,
            }
            summary_rows.append(row)
            flat_rows.append(
                _flatten_for_csv(
                    {
                        "pipeline_kind": pipeline_name_slug(pipeline_kind),
                        "horizon_days": int(horizon),
                        "graph_model": str(args.graph_model),
                        "baseline_model": str(args.baseline_model),
                    },
                    "stage_a",
                    stage_a,
                )
            )
            flat_rows[-1] = _flatten_for_csv(flat_rows[-1], "stage_b", stage_b)

    write_json(
        eval_dir / "publication_pipeline_summary.json",
        {
            "script": str(Path(__file__).resolve()),
            "tag": args.tag,
            "graph_model": str(args.graph_model),
            "baseline_model": str(args.baseline_model),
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
        "# Ignition Publication Pipeline Evaluation",
        "",
        f"- Graph screener family: `{args.graph_model}`",
        f"- Baseline screener family: `{args.baseline_model}`",
        "- Stage A metrics: `hit@1`, `hit@5`, `hit@10`, `recall@5`, `precision@5`, `mean_best_rank`",
        "- Stage B metrics: same family, plus `stage_a_survival_rate` as the explicit end-to-end handoff metric",
        "",
    ]
    for row in summary_rows:
        md_lines.append(
            f"## {row['pipeline_kind'].title()} pipeline, horizon {int(row['horizon_days'])}d"
        )
        md_lines.append("")
        md_lines.append(
            f"- Stage A screener: `{row['stage_a_metrics']['screen_model_name']}`"
        )
        md_lines.append(
            f"- Stage A Hit@5 / Recall@5 / Precision@5: "
            f"{row['stage_a_metrics']['hit@5']:.4f} / "
            f"{row['stage_a_metrics']['recall@5']:.4f} / "
            f"{row['stage_a_metrics']['precision@5']:.4f}"
        )
        md_lines.append(
            f"- Stage B Hit@5 / Mean Best Rank / Survival: "
            f"{row['stage_b_metrics']['hit@5']:.4f} / "
            f"{row['stage_b_metrics']['mean_best_rank']:.2f} / "
            f"{row['stage_b_metrics']['stage_a_survival_rate']:.4f}"
        )
        md_lines.append("")
    (eval_dir / "publication_pipeline_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps({"eval_dir": str(eval_dir), "row_count": len(summary_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
