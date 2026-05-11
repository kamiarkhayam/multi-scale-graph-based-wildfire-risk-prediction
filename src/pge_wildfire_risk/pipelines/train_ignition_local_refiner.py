"""Train the ignition Stage B local refiner used in the paper comparison.

The ignition Stage B model is trained on oracle and predicted candidate tables,
but validation and test always stay on predicted tables so the reported scores
match the end-to-end pipeline rather than an oracle shortlist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from ignition_pipeline_paths import (
    DEFAULT_IG_PUB_BASELINE_MODEL,
    DEFAULT_IG_PUB_HORIZONS,
    candidate_table_dir,
    candidate_table_path,
    default_ignition_publication_pipeline_layout,
    parse_horizon_csv,
    pipeline_name_slug,
    scorer_description,
    stage_horizon_dir,
    stage_run_dir,
    write_json,
)
from temporal_rank_v17_utils import binary_metrics, fit_threshold_by_f1, rank_metrics_from_queries


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train local K150 publication-pipeline rerankers for ignition."
    )
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--source-tag", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--pipeline-kind", choices=("graph", "baseline"), required=True)
    parser.add_argument("--baseline-model", default=DEFAULT_IG_PUB_BASELINE_MODEL)
    parser.add_argument("--stage-name", default="publication_local150")
    parser.add_argument("--horizons", default="30,14,7,3")
    parser.add_argument("--iterations", type=int, default=450)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def _load_table_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def _split_mask(split_codes: np.ndarray, code: int) -> np.ndarray:
    return np.asarray(split_codes == int(code), dtype=bool)


def _sample_weights(table: dict[str, np.ndarray]) -> np.ndarray:
    labels = table["y"].astype(np.float32)
    base_score = table["base_score"].astype(np.float32)
    hard_weight = table["hard_weight"].astype(np.float32)
    hard_keep = table["hard_keep"].astype(np.float32)
    weights = np.ones(labels.shape[0], dtype=np.float32)
    pos_mask = labels > 0.5
    neg_mask = ~pos_mask
    weights[pos_mask] = 2.0 + 0.75 * np.clip(base_score[pos_mask], 0.0, 1.0)
    weights[neg_mask] = (
        1.0
        + 0.50 * (hard_weight[neg_mask] - 1.0)
        + 0.35 * np.clip(base_score[neg_mask], 0.0, 1.0)
        + 0.25 * hard_keep[neg_mask]
    )
    return weights.astype(np.float32)


def _class_weight(labels: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    pos = float(np.sum(labels > 0))
    neg = float(np.sum(labels <= 0))
    if pos <= 0:
        return 1.0
    return max(1.0, min(16.0, neg / pos))


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_ignition_publication_pipeline_layout(args.modeling_root)
    horizons = parse_horizon_csv(args.horizons) if args.horizons else list(DEFAULT_IG_PUB_HORIZONS)
    pipeline_kind = pipeline_name_slug(args.pipeline_kind)
    run_dir = stage_run_dir(
        layout,
        stage_name=args.stage_name,
        tag=args.tag,
        pipeline_kind=pipeline_kind,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "source_tag": args.source_tag,
        "tag": args.tag,
        "pipeline_kind": pipeline_kind,
        "horizons": horizons,
        "description": scorer_description(pipeline_kind, str(args.baseline_model)),
        "config": vars(args),
        "run_dir": str(run_dir),
    }
    write_json(run_dir / "run_manifest.json", manifest)
    if args.plan_only:
        print(json.dumps(manifest, indent=2))
        return 0

    summary_rows = []
    for horizon in horizons:
        oracle_dir = candidate_table_dir(
            layout, tag=args.source_tag, pipeline_kind=pipeline_kind, horizon_days=horizon, kind="oracle"
        )
        pred_dir = candidate_table_dir(
            layout, tag=args.source_tag, pipeline_kind=pipeline_kind, horizon_days=horizon, kind="predicted"
        )
        oracle_table = _load_table_npz(candidate_table_path(oracle_dir))
        pred_table = _load_table_npz(candidate_table_path(pred_dir))

        train_mask_oracle = _split_mask(oracle_table["split_code"], 0)
        train_mask_pred = _split_mask(pred_table["split_code"], 0)
        val_mask_pred = _split_mask(pred_table["split_code"], 1)
        test_mask_pred = _split_mask(pred_table["split_code"], 2)

        # Oracle and predicted tables are both useful for training signal, but
        # the released evaluation remains strictly on predicted candidate tables.
        x_train = np.concatenate(
            [oracle_table["x"][train_mask_oracle], pred_table["x"][train_mask_pred]], axis=0
        ).astype(np.float32)
        y_train = np.concatenate(
            [oracle_table["y"][train_mask_oracle], pred_table["y"][train_mask_pred]], axis=0
        ).astype(np.float32)
        sample_weight = np.concatenate(
            [
                _sample_weights({key: value[train_mask_oracle] for key, value in oracle_table.items()}),
                _sample_weights({key: value[train_mask_pred] for key, value in pred_table.items()}),
            ],
            axis=0,
        ).astype(np.float32)

        x_val = pred_table["x"][val_mask_pred].astype(np.float32)
        y_val = pred_table["y"][val_mask_pred].astype(np.float32)
        q_val = pred_table["event_id"][val_mask_pred].astype(np.int64)
        x_test = pred_table["x"][test_mask_pred].astype(np.float32)
        y_test = pred_table["y"][test_mask_pred].astype(np.float32)
        q_test = pred_table["event_id"][test_mask_pred].astype(np.int64)

        if args.max_events is not None:
            keep_val_events = np.unique(q_val)[: int(args.max_events)]
            keep_val_mask = np.isin(q_val, keep_val_events)
            x_val = x_val[keep_val_mask]
            y_val = y_val[keep_val_mask]
            q_val = q_val[keep_val_mask]

            keep_test_events = np.unique(q_test)[: int(args.max_events)]
            keep_test_mask = np.isin(q_test, keep_test_events)
            x_test = x_test[keep_test_mask]
            y_test = y_test[keep_test_mask]
            q_test = q_test[keep_test_mask]

        model = CatBoostClassifier(
            iterations=int(args.iterations),
            learning_rate=float(args.learning_rate),
            depth=int(args.depth),
            loss_function="Logloss",
            eval_metric="AUC",
            verbose=False,
            random_seed=42,
            class_weights=[1.0, _class_weight(y_train)],
        )
        fit_kwargs = {
            "X": x_train,
            "y": y_train.astype(np.int32),
            "sample_weight": sample_weight,
        }
        if x_val.shape[0]:
            fit_kwargs["eval_set"] = (x_val, y_val.astype(np.int32))
            fit_kwargs["use_best_model"] = True
        model.fit(**fit_kwargs)

        val_scores = (
            model.predict_proba(x_val)[:, 1].astype(np.float32) if x_val.shape[0] else np.empty(0, dtype=np.float32)
        )
        test_scores = (
            model.predict_proba(x_test)[:, 1].astype(np.float32) if x_test.shape[0] else np.empty(0, dtype=np.float32)
        )
        row_threshold = fit_threshold_by_f1(y_val, val_scores) if y_val.size else 0.5
        row_binary_metrics = (
            binary_metrics(y_test, test_scores, row_threshold)
            if y_test.size
            else binary_metrics(np.zeros(0), np.zeros(0), 0.5)
        )
        rank_val_metrics = rank_metrics_from_queries(query_ids=q_val, labels=y_val, scores=val_scores, topk=(1, 5, 10))
        rank_test_metrics = rank_metrics_from_queries(
            query_ids=q_test, labels=y_test, scores=test_scores, topk=(1, 5, 10)
        )

        horizon_dir = stage_horizon_dir(run_dir, horizon)
        horizon_dir.mkdir(parents=True, exist_ok=True)
        model.save_model(str(horizon_dir / "local_k150_model.cbm"))
        write_json(
            horizon_dir / "metrics_summary.json",
            {
                "script": str(Path(__file__).resolve()),
                "pipeline_kind": pipeline_kind,
                "horizon_days": int(horizon),
                "source_tag": args.source_tag,
                "row_binary_metrics": row_binary_metrics,
                "rank_val_metrics": rank_val_metrics,
                "rank_test_metrics": rank_test_metrics,
                "feature_count": int(x_train.shape[1]),
            },
        )
        summary_rows.append(
            {
                "pipeline_kind": pipeline_kind,
                "horizon_days": int(horizon),
                "row_binary_metrics": row_binary_metrics,
                "rank_val_metrics": rank_val_metrics,
                "rank_test_metrics": rank_test_metrics,
                "feature_count": int(x_train.shape[1]),
            }
        )

    write_json(
        run_dir / "curriculum_summary.json",
        {
            "script": str(Path(__file__).resolve()),
            "source_tag": args.source_tag,
            "tag": args.tag,
            "pipeline_kind": pipeline_kind,
            "description": scorer_description(pipeline_kind, str(args.baseline_model)),
            "horizons": horizons,
            "summary_rows": summary_rows,
        },
    )
    print(json.dumps({"run_dir": str(run_dir), "horizons": horizons, "pipeline_kind": pipeline_kind}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
