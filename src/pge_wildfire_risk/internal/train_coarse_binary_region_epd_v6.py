from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataListLoader, DataLoader
from torch_geometric.nn import BatchNorm, DataParallel as GeoDataParallel, GATv2Conv, global_mean_pool

from hierarchical_v5_utils import (
    apply_feature_cleanup_tensor,
    build_part_distance_matrix,
    compute_feature_cleanup_manifest,
    default_hierarchical_layout_v5,
    load_coarse_feature_names,
    load_event_rows_from_adapter,
    maybe_write_manifest,
    prepare_run_dir,
    rank_of_target,
    set_seed,
    time_sorted_split,
    topk_hit,
)
from prepare_hierarchical_dataset_v4 import safe_torch_load
from train_coarse_binary_region_gnn_v5 import (
    BinaryRegionDataset,
    _parse_topk_list,
    _resolve_adapter_root,
    apply_feature_cleanup_and_scale,
    batch_targets,
    build_soft_targets,
    compute_feature_scaler,
    finalize_eval_metrics,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a v6 encoder-processor-decoder hybrid coarse binary region model."
    )
    parser.add_argument("--coarse-dir", type=Path, required=True)
    parser.add_argument("--adapter-root", type=Path, default=None)
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--suite-name", default="hierarchical_v6")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--processor-layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--positive-hops", type=int, default=1)
    parser.add_argument("--neighbor-target", type=float, default=0.35)
    parser.add_argument("--positive-weight", type=float, default=4.0)
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--threshold-strategy", choices=("fixed", "val_f1"), default="val_f1")
    parser.add_argument("--topk", default="1,3,5")
    parser.add_argument("--feature-corr-threshold", type=float, default=0.95)
    parser.add_argument("--feature-variance-threshold", type=float, default=1e-8)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--data-parallel", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    return parser


class EPDRegionProposalModel(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        processor_layers: int,
        heads: int,
        dropout: float,
        edge_dim: int,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.encoder_norm = BatchNorm(hidden_dim)
        self.processors = nn.ModuleList()
        self.processor_norms = nn.ModuleList()
        for _ in range(processor_layers):
            self.processors.append(
                GATv2Conv(
                    hidden_dim,
                    hidden_dim,
                    heads=heads,
                    concat=False,
                    dropout=dropout,
                    edge_dim=edge_dim if edge_dim > 0 else None,
                )
            )
            self.processor_norms.append(BatchNorm(hidden_dim))
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data):
        x = self.encoder(data.x)
        x = self.encoder_norm(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        encoded = x
        edge_attr = getattr(data, "edge_attr", None)

        for conv, norm in zip(self.processors, self.processor_norms):
            residual = x
            x = conv(x, data.edge_index, edge_attr)
            x = norm(x)
            x = F.relu(x + residual)
            x = F.dropout(x, p=self.dropout, training=self.training)

        pooled = global_mean_pool(x, data.batch)
        pooled = pooled[data.batch]
        decoded = torch.cat([encoded, x, pooled], dim=-1)
        logits = self.decoder(decoded).squeeze(-1)
        batch_size = int(data.num_graphs)
        num_parts = int(logits.shape[0] // batch_size)
        return logits.view(batch_size, num_parts)


def _binary_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(np.int64)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    auc = math.nan
    try:
        from sklearn.metrics import roc_auc_score

        if np.unique(labels).size > 1:
            auc = float(roc_auc_score(labels, probs))
    except Exception:
        auc = math.nan
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
    }


def _select_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    strategy: str,
    fixed_threshold: float,
) -> float:
    if strategy == "fixed" or labels.size == 0 or np.unique(labels).size <= 1:
        return float(fixed_threshold)

    best_threshold = float(fixed_threshold)
    best_score = (-1.0, -1.0, -1.0)
    for threshold in np.linspace(0.05, 0.95, 37):
        metrics = _binary_metrics(labels, probs, float(threshold))
        score = (metrics["f1"], metrics["recall"], metrics["precision"])
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def _region_topk_hit(scores: torch.Tensor, positive_mask: torch.Tensor, k: int) -> float:
    k = min(int(k), int(scores.numel()))
    topk = scores.topk(k).indices
    return float(positive_mask[topk].any().item())


def evaluate(
    model,
    loader,
    device: torch.device,
    dist_matrix: torch.Tensor,
    *,
    positive_hops: int,
    neighbor_target: float,
    positive_weight: float,
    threshold: float,
    topk_list: list[int],
    use_data_parallel: bool,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_graphs = 0
    topk_hits = {k: 0.0 for k in topk_list}
    region_topk_hits = {k: 0.0 for k in topk_list}
    ranks = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            targets = batch_targets(batch, device)
            if not use_data_parallel:
                batch = batch.to(device)
            logits = model(batch)
            soft_targets = build_soft_targets(
                targets,
                dist_matrix,
                positive_hops=positive_hops,
                neighbor_target=neighbor_target,
            )
            weights = torch.ones_like(soft_targets)
            weights[soft_targets > 0] = float(positive_weight)
            loss = F.binary_cross_entropy_with_logits(logits, soft_targets, weight=weights)
            probs = torch.sigmoid(logits)
            total_loss += float(loss.item()) * targets.shape[0]
            total_graphs += int(targets.shape[0])
            for row_probs, target in zip(probs, targets):
                target_idx = int(target.item())
                region_labels = (dist_matrix[target_idx] <= positive_hops).to(dtype=torch.int64)
                all_labels.append(region_labels.cpu().numpy())
                all_probs.append(row_probs.cpu().numpy())
                for k in topk_list:
                    topk_hits[k] += topk_hit(row_probs, target_idx, k)
                    region_topk_hits[k] += _region_topk_hit(row_probs, region_labels.bool(), k)
                ranks.append(rank_of_target(row_probs, target_idx))

    flat_labels = np.concatenate(all_labels) if all_labels else np.empty((0,), dtype=np.int64)
    flat_probs = np.concatenate(all_probs) if all_probs else np.empty((0,), dtype=np.float32)
    metrics = {
        "loss": total_loss / max(total_graphs, 1),
        "mean_rank": float(np.mean(ranks)) if ranks else math.nan,
    }
    for k in topk_list:
        metrics[f"top{k}"] = topk_hits[k] / max(total_graphs, 1)
        metrics[f"region_top{k}"] = region_topk_hits[k] / max(total_graphs, 1)
    metrics["labels_flat"] = flat_labels
    metrics["probs_flat"] = flat_probs
    metrics["_threshold_hint"] = float(threshold)
    return metrics


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_hierarchical_layout_v5(args.modeling_root)
    dataset_name = args.dataset_name or Path(args.coarse_dir).name
    run_dir = prepare_run_dir(layout, args.suite_name, dataset_name, "coarse_binary_region_epd_v6", args.tag)
    topk_list = _parse_topk_list(args.topk)
    adapter_root = _resolve_adapter_root(args.coarse_dir, args.adapter_root)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "coarse_dir": str(args.coarse_dir),
        "adapter_root": str(adapter_root),
        "run_dir": str(run_dir),
        "config": vars(args),
    }
    maybe_write_manifest(run_dir / "run_manifest.json", manifest)
    print(f"[PLAN] coarse_dir={args.coarse_dir}")
    print(f"[PLAN] adapter_root={adapter_root}")
    print(f"[PLAN] run_dir={run_dir}")
    if args.plan_only:
        return 0

    set_seed(args.seed)
    dataset = BinaryRegionDataset(args.coarse_dir)
    event_rows_full = {row["graph_idx"]: row for row in load_event_rows_from_adapter(adapter_root)}
    event_rows = [event_rows_full[idx] for idx in dataset.graph_indices]
    if args.max_events is not None:
        event_rows = event_rows[: args.max_events]
        dataset.data_list = dataset.data_list[: args.max_events]
        dataset.graph_indices = dataset.graph_indices[: args.max_events]
        dataset.event_paths = dataset.event_paths[: args.max_events]
    train_idx, val_idx, test_idx = time_sorted_split(event_rows, seed=args.seed)
    train_data = dataset.subset(train_idx)
    val_data = dataset.subset(val_idx)
    test_data = dataset.subset(test_idx)

    feature_names = load_coarse_feature_names(args.coarse_dir, fallback_dim=dataset.num_features)
    train_x = np.concatenate([data.x.cpu().numpy() for data in train_data], axis=0)
    feature_cleanup = compute_feature_cleanup_manifest(
        train_x,
        feature_names,
        variance_threshold=args.feature_variance_threshold,
        corr_threshold=args.feature_corr_threshold,
    )
    maybe_write_manifest(run_dir / "feature_cleanup_manifest.json", feature_cleanup)
    keep_indices = list(feature_cleanup["keep_indices"])
    x_mean, x_std = compute_feature_scaler(train_data, keep_indices)
    train_data = apply_feature_cleanup_and_scale(train_data, keep_indices, x_mean, x_std)
    val_data = apply_feature_cleanup_and_scale(val_data, keep_indices, x_mean, x_std)
    test_data = apply_feature_cleanup_and_scale(test_data, keep_indices, x_mean, x_std)

    use_data_parallel = bool(args.data_parallel and torch.cuda.is_available() and torch.cuda.device_count() > 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader_cls = DataListLoader if use_data_parallel else DataLoader
    train_loader = loader_cls(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = loader_cls(val_data, batch_size=args.batch_size, shuffle=False)
    test_loader = loader_cls(test_data, batch_size=args.batch_size, shuffle=False)

    model = EPDRegionProposalModel(
        in_dim=len(keep_indices),
        hidden_dim=args.hidden_dim,
        processor_layers=args.processor_layers,
        heads=args.heads,
        dropout=args.dropout,
        edge_dim=dataset.edge_dim,
    )
    if use_data_parallel:
        model = GeoDataParallel(model)
    else:
        model = model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    edge_index = train_data[0].edge_index
    dist_matrix = torch.from_numpy(
        build_part_distance_matrix(edge_index.cpu().numpy(), dataset.num_parts)
    ).to(device)

    best_metric = -float("inf")
    best_test_metrics: dict[str, float] | None = None
    epochs_without_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_graphs = 0
        for batch in train_loader:
            targets = batch_targets(batch, device)
            optimizer.zero_grad(set_to_none=True)
            if not use_data_parallel:
                batch = batch.to(device)
            soft_targets = build_soft_targets(
                targets,
                dist_matrix,
                positive_hops=args.positive_hops,
                neighbor_target=args.neighbor_target,
            )
            weights = torch.ones_like(soft_targets)
            weights[soft_targets > 0] = float(args.positive_weight)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(batch)
                loss = F.binary_cross_entropy_with_logits(logits, soft_targets, weight=weights)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += float(loss.item()) * targets.shape[0]
            epoch_graphs += int(targets.shape[0])

        row = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(epoch_graphs, 1),
            "lr": optimizer.param_groups[0]["lr"],
        }

        if epoch == 1 or epoch % args.val_every == 0:
            val_metrics = evaluate(
                model,
                val_loader,
                device,
                dist_matrix,
                positive_hops=args.positive_hops,
                neighbor_target=args.neighbor_target,
                positive_weight=args.positive_weight,
                threshold=args.decision_threshold,
                topk_list=topk_list,
                use_data_parallel=use_data_parallel,
            )
            val_metrics = finalize_eval_metrics(
                val_metrics,
                strategy=args.threshold_strategy,
                fixed_threshold=args.decision_threshold,
            )
            test_metrics = evaluate(
                model,
                test_loader,
                device,
                dist_matrix,
                positive_hops=args.positive_hops,
                neighbor_target=args.neighbor_target,
                positive_weight=args.positive_weight,
                threshold=args.decision_threshold,
                topk_list=topk_list,
                use_data_parallel=use_data_parallel,
            )
            test_metrics = finalize_eval_metrics(
                test_metrics,
                strategy="fixed",
                fixed_threshold=float(val_metrics["decision_threshold"]),
            )
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            row.update({f"test_{k}": v for k, v in test_metrics.items()})
            selection_metric = val_metrics.get("region_top5", val_metrics.get("top5", val_metrics.get("top1", -float("inf"))))
            scheduler.step(selection_metric)
            if selection_metric > best_metric:
                best_metric = float(selection_metric)
                best_test_metrics = test_metrics
                epochs_without_improve = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "config": vars(args),
                        "best_metric": best_metric,
                        "best_epoch": epoch,
                        "best_test_metrics": best_test_metrics,
                        "best_decision_threshold": float(val_metrics["decision_threshold"]),
                        "x_mean": x_mean.cpu(),
                        "x_std": x_std.cpu(),
                        "keep_indices": keep_indices,
                        "keep_names": feature_cleanup["keep_names"],
                    },
                    run_dir / "best_model.pt",
                )
            else:
                epochs_without_improve += 1
            if epochs_without_improve >= args.patience:
                print(f"[EARLY_STOP] epoch={epoch} no improvement for {epochs_without_improve} validations")
                history.append(row)
                print(row)
                break

        history.append(row)
        print(row, flush=True)

    summary = {
        "best_selection_metric": best_metric,
        "best_test_metrics": best_test_metrics or {},
        "history": history,
        "split_sizes": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "feature_cleanup": feature_cleanup,
        "data_parallel": use_data_parallel,
        "num_devices": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    maybe_write_manifest(run_dir / "metrics_summary.json", summary)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
