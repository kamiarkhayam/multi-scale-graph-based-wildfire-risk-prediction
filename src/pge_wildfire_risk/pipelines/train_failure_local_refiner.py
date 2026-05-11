"""Train the failure Stage B local refiner used in the paper comparison.

The released failure pipeline trains the local reranker on a mix of oracle and
predicted local graphs, then evaluates on the predicted graphs only so the
reported numbers reflect the real Stage A -> Stage B handoff.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader

from failure_pipeline_paths import (
    DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL,
    DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL,
    DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL,
    DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL,
    DEFAULT_FAILURE_PUB_HORIZONS,
    DEFAULT_FAILURE_PUB_SOURCE_ROOT,
    baseline_stage_description,
    default_failure_publication_pipeline_layout,
    graph_stage_description,
    pipeline_name_slug,
    predicted_fine_dir,
    stage_horizon_dir,
    stage_run_dir,
    write_json,
)
from hierarchical_v5_utils import apply_feature_cleanup_tensor, compute_feature_cleanup_manifest
from regional_benchmark_utils import default_temporal_benchmark_v10_layout, parse_horizon_csv
from temporal_teacher_v12_utils import source_oracle_fine_dataset_dir
from train_temporal_fine_reranker_v10 import FineEventDataset, MultiPositiveFineReranker


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train frozen publication-pipeline local node rerankers for failure."
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_FAILURE_PUB_SOURCE_ROOT)
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--source-tag", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--pipeline-kind", choices=("graph", "baseline"), required=True)
    parser.add_argument("--stage-name", default="publication_local_node")
    parser.add_argument("--horizons", default="30,14,7,3,1")
    parser.add_argument("--graph-k10-model", default=DEFAULT_FAILURE_PUB_GRAPH_K10_MODEL)
    parser.add_argument("--graph-k50-model", default=DEFAULT_FAILURE_PUB_GRAPH_K50_MODEL)
    parser.add_argument("--baseline-k10-model", default=DEFAULT_FAILURE_PUB_BASELINE_K10_MODEL)
    parser.add_argument("--baseline-k50-model", default=DEFAULT_FAILURE_PUB_BASELINE_K50_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--val-every", type=int, default=3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--positive-weight", type=float, default=8.0)
    parser.add_argument("--cleanup-sample-events", type=int, default=48)
    parser.add_argument("--feature-corr-threshold", type=float, default=0.95)
    parser.add_argument("--feature-variance-threshold", type=float, default=1e-8)
    parser.add_argument("--selection-metric", default="precision@5")
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def _filtered_indices(dataset: FineEventDataset, split_key: str, max_events: int | None) -> list[int]:
    split_indices = [int(idx) for idx in dataset.split_manifest[f"{split_key}_indices"] if int(idx) < len(dataset)]
    if max_events is not None:
        split_indices = split_indices[: min(int(max_events), len(split_indices))]
    return split_indices


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _description(args, pipeline_kind: str) -> str:
    if pipeline_name_slug(pipeline_kind) == "graph":
        return graph_stage_description(str(args.graph_k10_model), str(args.graph_k50_model))
    return baseline_stage_description(str(args.baseline_k10_model), str(args.baseline_k50_model))


def _train_refs(
    oracle_dataset: FineEventDataset,
    pred_dataset: FineEventDataset,
    max_events: int | None,
) -> tuple[list[tuple[FineEventDataset, int]], list[tuple[FineEventDataset, int]], list[tuple[FineEventDataset, int]]]:
    """Blend oracle and predicted events the same way the released pipeline does."""
    train_refs = [(oracle_dataset, idx) for idx in _filtered_indices(oracle_dataset, "train", max_events)]
    train_refs.extend((pred_dataset, idx) for idx in _filtered_indices(pred_dataset, "train", max_events))
    val_refs = [(pred_dataset, idx) for idx in _filtered_indices(pred_dataset, "val", max_events)]
    test_refs = [(pred_dataset, idx) for idx in _filtered_indices(pred_dataset, "test", max_events)]
    return train_refs, val_refs, test_refs


def _compute_cleanup(
    refs: list[tuple[FineEventDataset, int]],
    *,
    variance_threshold: float,
    corr_threshold: float,
    sample_events: int,
) -> dict:
    chunks = []
    for dataset, idx in refs[: max(1, int(sample_events))]:
        chunks.append(dataset[idx].x.cpu().numpy())
    sample_x = np.concatenate(chunks, axis=0)
    feature_names = [f"node_feat_{idx:03d}" for idx in range(sample_x.shape[1])]
    return compute_feature_cleanup_manifest(
        sample_x,
        feature_names,
        variance_threshold=variance_threshold,
        corr_threshold=corr_threshold,
    )


def _compute_scalers(
    refs: list[tuple[FineEventDataset, int]],
    keep_indices: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.cat(
        [apply_feature_cleanup_tensor(dataset[idx].x, keep_indices) for dataset, idx in refs],
        dim=0,
    )
    return x.mean(dim=0), x.std(dim=0).clamp_min(1e-6)


class _RefSubset(torch.utils.data.Dataset):
    _KEEP_KEYS = {"x", "edge_index", "edge_attr", "y", "event_id"}

    def __init__(
        self,
        refs: list[tuple[FineEventDataset, int]],
        keep_indices: list[int],
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> None:
        self.refs = refs
        self.keep_indices = keep_indices
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, item: int):
        dataset, idx = self.refs[item]
        data = dataset[idx].clone()
        for key in list(data.keys()):
            if key not in self._KEEP_KEYS:
                del data[key]
        cleaned = apply_feature_cleanup_tensor(data.x, self.keep_indices)
        data.x = torch.nan_to_num((cleaned - self.mean) / self.std)
        return data


def _ranking_metrics(
    node_scores: torch.Tensor,
    node_counts: torch.Tensor,
    labels: torch.Tensor,
    topk_list: list[int],
) -> dict[str, float]:
    metrics = {
        "candidate_coverage": 0.0,
        "mean_best_rank": 0.0,
    }
    for k in topk_list:
        metrics[f"hit@{k}"] = 0.0
        metrics[f"recall@{k}"] = 0.0
        metrics[f"precision@{k}"] = 0.0
    offsets = torch.cat(
        [torch.zeros(1, device=node_counts.device, dtype=torch.long), torch.cumsum(node_counts.long(), dim=0)]
    )
    query_count = max(int(node_counts.shape[0]), 1)
    for idx in range(int(node_counts.shape[0])):
        start = int(offsets[idx].item())
        end = int(offsets[idx + 1].item())
        scores = node_scores[start:end]
        row_labels = labels[start:end]
        positives = torch.nonzero(row_labels > 0.5, as_tuple=False).view(-1)
        if positives.numel() > 0:
            metrics["candidate_coverage"] += 1.0
        order = torch.argsort(scores, descending=True)
        if positives.numel() > 0:
            pos_ranks = [int((order == pos).nonzero(as_tuple=False)[0].item()) + 1 for pos in positives]
            metrics["mean_best_rank"] += float(min(pos_ranks))
        else:
            metrics["mean_best_rank"] += float(scores.numel() + 1)
        for k in topk_list:
            top_n = min(int(k), int(order.numel()))
            if top_n <= 0:
                continue
            top_idx = order[:top_n]
            tp = float(row_labels[top_idx].sum().item())
            metrics[f"hit@{k}"] += float(tp > 0.0)
            metrics[f"recall@{k}"] += tp / max(float(row_labels.sum().item()), 1.0)
            metrics[f"precision@{k}"] += tp / float(top_n)
    metrics["candidate_coverage"] /= float(query_count)
    metrics["mean_best_rank"] /= float(query_count)
    for k in topk_list:
        metrics[f"hit@{k}"] /= float(query_count)
        metrics[f"recall@{k}"] /= float(query_count)
        metrics[f"precision@{k}"] /= float(query_count)
    return metrics


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_failure_publication_pipeline_layout(args.modeling_root)
    horizons = parse_horizon_csv(args.horizons) if args.horizons else list(DEFAULT_FAILURE_PUB_HORIZONS)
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
        "source_root": str(args.source_root),
        "source_tag": args.source_tag,
        "tag": args.tag,
        "pipeline_kind": pipeline_kind,
        "description": _description(args, pipeline_kind),
        "config": vars(args),
        "run_dir": str(run_dir),
    }
    write_json(run_dir / "run_manifest.json", manifest)
    if args.plan_only:
        print(json.dumps(manifest, indent=2, default=str))
        return 0

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topk_list = [1, 5, 10]
    summary_rows = []

    for horizon in horizons:
        # Training mixes oracle and predicted local graphs, while validation and
        # test stay on predicted data to preserve the deployed pipeline semantics.
        oracle_dir = source_oracle_fine_dataset_dir(args.source_root, horizon)
        pred_dir = predicted_fine_dir(layout, tag=args.source_tag, pipeline_kind=pipeline_kind, horizon_days=horizon)
        oracle_dataset = FineEventDataset(oracle_dir)
        pred_dataset = FineEventDataset(pred_dir)
        train_refs, val_refs, test_refs = _train_refs(oracle_dataset, pred_dataset, args.max_events)
        if not train_refs or not val_refs or not test_refs:
            raise RuntimeError(
                f"Failure publication node training has empty split for horizon={horizon}, pipeline={pipeline_kind}"
            )

        cleanup = _compute_cleanup(
            train_refs,
            variance_threshold=args.feature_variance_threshold,
            corr_threshold=args.feature_corr_threshold,
            sample_events=args.cleanup_sample_events,
        )
        keep_indices = list(cleanup["keep_indices"])
        x_mean, x_std = _compute_scalers(train_refs, keep_indices)
        train_ds = _RefSubset(train_refs, keep_indices, x_mean, x_std)
        val_ds = _RefSubset(val_refs, keep_indices, x_mean, x_std)
        test_ds = _RefSubset(test_refs, keep_indices, x_mean, x_std)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        probe_dataset, probe_idx = train_refs[0]
        probe_graph = probe_dataset[probe_idx]
        model = MultiPositiveFineReranker(
            in_dim=len(keep_indices),
            hidden_dim=args.hidden_dim,
            num_layers=args.layers,
            num_heads=args.heads,
            dropout=args.dropout,
            edge_dim=int(probe_dataset.edge_dim),
        ).to(device)
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
        def evaluate(loader):
            model.eval()
            scores_all = []
            counts_all = []
            labels_all = []
            with torch.no_grad():
                for batch in loader:
                    batch = batch.to(device)
                    scores = model(batch)
                    scores_all.append(scores.detach())
                    counts_all.append(torch.bincount(batch.batch, minlength=batch.num_graphs))
                    labels_all.append(batch.y.float())
            scores = torch.cat(scores_all, dim=0) if scores_all else torch.empty(0, device=device)
            counts = torch.cat(counts_all, dim=0) if counts_all else torch.empty(0, device=device)
            labels = torch.cat(labels_all, dim=0).to(device) if labels_all else torch.empty(0, device=device)
            return _ranking_metrics(scores, counts, labels, topk_list)

        best = None
        best_value = (-float("inf"), -float("inf"), -float("inf"))
        no_improve = 0
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_loss = 0.0
            graph_count = 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                scores = model(batch)
                labels = batch.y.float()
                weights = torch.ones_like(labels)
                weights[labels > 0.5] = float(args.positive_weight)
                loss = F.binary_cross_entropy_with_logits(scores, labels, weight=weights)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * int(batch.num_graphs)
                graph_count += int(batch.num_graphs)
            row = {"epoch": epoch, "train_loss": epoch_loss / max(graph_count, 1), "lr": optimizer.param_groups[0]["lr"]}
            if epoch == 1 or epoch % args.val_every == 0:
                val_metrics = evaluate(val_loader)
                test_metrics = evaluate(test_loader)
                row.update({f"val_{k}": v for k, v in val_metrics.items()})
                row.update({f"test_{k}": v for k, v in test_metrics.items()})
                selection = (
                    float(val_metrics.get(args.selection_metric, 0.0)),
                    float(val_metrics.get("hit@1", 0.0)),
                    -float(val_metrics.get("mean_best_rank", float("inf"))),
                )
                scheduler.step(selection[0])
                if selection > best_value:
                    best_value = selection
                    best = {
                        "epoch": int(epoch),
                        "selection_metric": str(args.selection_metric),
                        "selection_value": float(selection[0]),
                        "val_metrics": val_metrics,
                        "test_metrics": test_metrics,
                        "model_config": {
                            "in_dim": int(len(keep_indices)),
                            "hidden_dim": int(args.hidden_dim),
                            "num_layers": int(args.layers),
                            "num_heads": int(args.heads),
                            "dropout": float(args.dropout),
                            "edge_dim": int(probe_dataset.edge_dim),
                        },
                        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "keep_indices": keep_indices,
                        "x_mean": x_mean.cpu(),
                        "x_std": x_std.cpu(),
                    }
                    no_improve = 0
                else:
                    no_improve += 1
                if no_improve >= args.patience:
                    history.append(row)
                    break
            history.append(row)

        if best is None:
            raise RuntimeError(f"No validation metrics produced for failure publication horizon={horizon}")

        horizon_dir = stage_horizon_dir(run_dir, horizon)
        horizon_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best, horizon_dir / "model_checkpoint.pt")
        write_json(
            horizon_dir / "metrics_summary.json",
            {
                "script": str(Path(__file__).resolve()),
                "pipeline_kind": pipeline_kind,
                "horizon_days": int(horizon),
                "source_tag": args.source_tag,
                "split_sizes": {"train": len(train_refs), "val": len(val_refs), "test": len(test_refs)},
                "feature_cleanup": cleanup,
                "best_epoch": int(best["epoch"]),
                "selection_metric": str(best["selection_metric"]),
                "selection_value": float(best["selection_value"]),
                "val_metrics": best["val_metrics"],
                "test_metrics": best["test_metrics"],
                "history": history,
            },
        )
        summary_rows.append(
            {
                "pipeline_kind": pipeline_kind,
                "horizon_days": int(horizon),
                "split_sizes": {"train": len(train_refs), "val": len(val_refs), "test": len(test_refs)},
                "val_metrics": best["val_metrics"],
                "test_metrics": best["test_metrics"],
                "best_epoch": int(best["epoch"]),
                "selection_metric": str(best["selection_metric"]),
                "selection_value": float(best["selection_value"]),
            }
        )

    write_json(
        run_dir / "curriculum_summary.json",
        {
            "script": str(Path(__file__).resolve()),
            "source_tag": args.source_tag,
            "tag": args.tag,
            "pipeline_kind": pipeline_kind,
            "description": _description(args, pipeline_kind),
            "horizons": horizons,
            "summary_rows": summary_rows,
        },
    )
    print(json.dumps({"run_dir": str(run_dir), "horizons": horizons, "pipeline_kind": pipeline_kind}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
