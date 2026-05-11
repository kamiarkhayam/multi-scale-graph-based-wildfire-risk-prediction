from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataListLoader, DataLoader
from torch_geometric.nn import BatchNorm, DataParallel as GeoDataParallel, GATv2Conv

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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a v5 recall-first binary coarse region proposal GNN on line-aware coarse datasets."
    )
    parser.add_argument("--coarse-dir", type=Path, required=True)
    parser.add_argument("--adapter-root", type=Path, default=None)
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--suite-name", default="hierarchical_v5")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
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


def _parse_topk_list(text: str) -> list[int]:
    return [int(chunk.strip()) for chunk in text.split(",") if chunk.strip()]


def _resolve_adapter_root(coarse_dir: Path, adapter_root: Path | None) -> Path:
    if adapter_root is not None:
        return Path(adapter_root)
    manifest_path = Path(coarse_dir) / "adapter_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing adapter manifest in {coarse_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return Path(manifest["adapter_root"])


class BinaryRegionDataset:
    def __init__(self, coarse_dir: Path) -> None:
        self.coarse_dir = Path(coarse_dir)
        self.event_paths = sorted((self.coarse_dir / "events").glob("graph_*.pt"))
        if not self.event_paths:
            raise RuntimeError(f"No coarse events found in {self.coarse_dir / 'events'}")
        self.data_list = [safe_torch_load(path) for path in self.event_paths]
        probe = self.data_list[0]
        self.num_parts = int(probe.x.shape[0])
        self.num_features = int(probe.x.shape[1])
        self.edge_dim = int(probe.edge_attr.shape[1]) if getattr(probe, "edge_attr", None) is not None else 0
        self.graph_indices = [int(path.stem.split("_")[-1]) for path in self.event_paths]

    def subset(self, indices: list[int]) -> list:
        return [self.data_list[idx] for idx in indices]


def compute_feature_scaler(data_list: list, keep_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.cat([apply_feature_cleanup_tensor(data.x, keep_indices) for data in data_list], dim=0)
    mean = x.mean(dim=0)
    std = x.std(dim=0).clamp_min(1e-6)
    return mean, std


def apply_feature_cleanup_and_scale(data_list: list, keep_indices: list[int], mean: torch.Tensor, std: torch.Tensor) -> list:
    scaled = []
    for data in data_list:
        cloned = data.clone()
        cleaned = apply_feature_cleanup_tensor(cloned.x, keep_indices)
        cloned.x = torch.nan_to_num((cleaned - mean) / std)
        scaled.append(cloned)
    return scaled


def batch_targets(batch, device: torch.device) -> torch.Tensor:
    if isinstance(batch, list):
        return torch.tensor([int(data.y.view(-1)[0]) for data in batch], dtype=torch.long, device=device)
    return batch.y.view(-1).long().to(device)


def build_soft_targets(
    targets: torch.Tensor,
    dist_matrix: torch.Tensor,
    *,
    positive_hops: int,
    neighbor_target: float,
) -> torch.Tensor:
    dist = dist_matrix[targets]
    soft_targets = torch.zeros_like(dist)
    soft_targets[dist == 0] = 1.0
    if positive_hops > 0 and neighbor_target > 0:
        soft_targets[(dist > 0) & (dist <= positive_hops)] = float(neighbor_target)
    return soft_targets


class BinaryRegionProposalGNN(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        edge_dim: int,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        last_dim = in_dim
        for _ in range(num_layers):
            conv = GATv2Conv(
                last_dim,
                hidden_dim,
                heads=num_heads,
                concat=False,
                dropout=dropout,
                edge_dim=edge_dim if edge_dim > 0 else None,
            )
            self.layers.append(conv)
            self.norms.append(BatchNorm(hidden_dim))
            last_dim = hidden_dim
        self.dropout = dropout
        self.node_head = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        x = data.x
        edge_attr = getattr(data, "edge_attr", None)
        for conv, norm in zip(self.layers, self.norms):
            x = conv(x, data.edge_index, edge_attr)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        logits = self.node_head(x).squeeze(-1)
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
    best_score = (-1.0, -1.0, -1.0)  # f1, recall, precision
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


def finalize_eval_metrics(
    raw_metrics: dict[str, float | np.ndarray],
    *,
    strategy: str,
    fixed_threshold: float,
) -> dict[str, float]:
    labels = np.asarray(raw_metrics.pop("labels_flat"))
    probs = np.asarray(raw_metrics.pop("probs_flat"))
    raw_metrics.pop("_threshold_hint", None)
    threshold = _select_threshold(
        labels,
        probs,
        strategy=strategy,
        fixed_threshold=fixed_threshold,
    )
    metrics = dict(raw_metrics)
    metrics.update(_binary_metrics(labels, probs, threshold))
    metrics["decision_threshold"] = float(threshold)
    return metrics


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_hierarchical_layout_v5(args.modeling_root)
    dataset_name = args.dataset_name or Path(args.coarse_dir).name
    run_dir = prepare_run_dir(layout, args.suite_name, dataset_name, "coarse_binary_region_gnn_v5", args.tag)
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

    model = BinaryRegionProposalGNN(
        in_dim=len(keep_indices),
        hidden_dim=args.hidden_dim,
        num_layers=args.layers,
        num_heads=args.heads,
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
