from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader
from torch_geometric.nn import BatchNorm, GATv2Conv

from hierarchical_v5_utils import apply_feature_cleanup_tensor, compute_feature_cleanup_manifest
from prepare_hierarchical_dataset_v4 import safe_torch_load
from regional_benchmark_utils import default_temporal_benchmark_v10_layout, maybe_write_manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a temporal multi-positive fine reranker on oracle K50 local subgraphs."
    )
    parser.add_argument("--fine-dir", type=Path, required=True)
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--suite-name", default="temporal_benchmark_v10")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--tag", default=None)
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
    parser.add_argument("--topk", default="1,5,10")
    parser.add_argument("--feature-corr-threshold", type=float, default=0.95)
    parser.add_argument("--feature-variance-threshold", type=float, default=1e-8)
    parser.add_argument("--feature-cleanup-max-events", type=int, default=32)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def parse_topk(text: str) -> list[int]:
    return [int(chunk.strip()) for chunk in text.split(",") if chunk.strip()]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FineEventDataset(torch.utils.data.Dataset):
    def __init__(self, fine_dir: Path, max_events: int | None = None) -> None:
        self.fine_dir = Path(fine_dir)
        self.event_paths = sorted((self.fine_dir / "events").glob("graph_*.pt"))
        if max_events is not None:
            self.event_paths = self.event_paths[: int(max_events)]
        self.event_index = [json.loads(line) for line in (self.fine_dir / "event_index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.split_manifest = json.loads((self.fine_dir / "split_manifest.json").read_text(encoding="utf-8"))
        probe = safe_torch_load(self.event_paths[0])
        self.num_features = int(probe.x.shape[1])
        self.edge_dim = int(probe.edge_attr.shape[1]) if getattr(probe, "edge_attr", None) is not None else 0

    def __len__(self) -> int:
        return len(self.event_paths)

    def __getitem__(self, index: int):
        return safe_torch_load(self.event_paths[index])


class MultiPositiveFineReranker(nn.Module):
    def __init__(self, *, in_dim: int, hidden_dim: int, num_layers: int, num_heads: int, dropout: float, edge_dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        last_dim = in_dim
        for _ in range(num_layers):
            self.layers.append(
                GATv2Conv(
                    last_dim,
                    hidden_dim,
                    heads=num_heads,
                    concat=False,
                    dropout=dropout,
                    edge_dim=edge_dim if edge_dim > 0 else None,
                )
            )
            self.norms.append(BatchNorm(hidden_dim))
            last_dim = hidden_dim
        self.dropout = dropout
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        x = data.x
        edge_attr = getattr(data, "edge_attr", None)
        for conv, norm in zip(self.layers, self.norms):
            x = conv(x, data.edge_index, edge_attr)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(x).squeeze(-1)


def compute_cleanup(dataset: FineEventDataset, train_idx: list[int], *, variance_threshold: float, corr_threshold: float, max_events: int) -> dict:
    chunks = []
    for idx in train_idx[: max(1, max_events)]:
        chunks.append(dataset[idx].x.cpu().numpy())
    sample_x = np.concatenate(chunks, axis=0)
    feature_names = [f"node_feat_{idx:03d}" for idx in range(sample_x.shape[1])]
    return compute_feature_cleanup_manifest(
        sample_x,
        feature_names,
        variance_threshold=variance_threshold,
        corr_threshold=corr_threshold,
    )


def compute_scalers(dataset: FineEventDataset, train_idx: list[int], keep_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.cat([apply_feature_cleanup_tensor(dataset[idx].x, keep_indices) for idx in train_idx], dim=0)
    return x.mean(dim=0), x.std(dim=0).clamp_min(1e-6)


def make_scaled_subset(dataset: FineEventDataset, indices: list[int], keep_indices: list[int], mean: torch.Tensor, std: torch.Tensor):
    class _Subset(torch.utils.data.Dataset):
        def __init__(self, dataset, indices, keep_indices, mean, std):
            self.dataset = dataset
            self.indices = indices
            self.keep_indices = keep_indices
            self.mean = mean
            self.std = std

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, item):
            data = self.dataset[self.indices[item]].clone()
            cleaned = apply_feature_cleanup_tensor(data.x, self.keep_indices)
            data.x = torch.nan_to_num((cleaned - self.mean) / self.std)
            return data

    return _Subset(dataset, indices, keep_indices, mean, std)


def segmented_metrics(node_scores: torch.Tensor, node_counts: torch.Tensor, labels: torch.Tensor, topk_list: list[int]) -> dict[str, float]:
    metrics = {"mean_best_rank": 0.0}
    for k in topk_list:
        metrics[f"hit@{k}"] = 0.0
        metrics[f"recall@{k}"] = 0.0
    offsets = torch.cat([torch.zeros(1, device=node_counts.device, dtype=torch.long), torch.cumsum(node_counts.long(), dim=0)])
    for idx in range(int(node_counts.shape[0])):
        start = int(offsets[idx].item())
        end = int(offsets[idx + 1].item())
        scores = node_scores[start:end]
        row_labels = labels[start:end]
        positives = torch.nonzero(row_labels > 0.5, as_tuple=False).view(-1)
        if positives.numel() == 0:
            metrics["mean_best_rank"] += float(scores.numel() + 1)
            continue
        order = torch.argsort(scores, descending=True)
        pos_ranks = [int((order == pos).nonzero(as_tuple=False)[0].item()) + 1 for pos in positives]
        metrics["mean_best_rank"] += float(min(pos_ranks))
        for k in topk_list:
            top_idx = order[: min(k, order.numel())]
            tp = float(row_labels[top_idx].sum().item())
            metrics[f"hit@{k}"] += float(tp > 0)
            metrics[f"recall@{k}"] += tp / max(float(row_labels.sum().item()), 1.0)
    denom = max(int(node_counts.shape[0]), 1)
    metrics["mean_best_rank"] /= denom
    for k in topk_list:
        metrics[f"hit@{k}"] /= denom
        metrics[f"recall@{k}"] /= denom
    return metrics


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_temporal_benchmark_v10_layout(args.modeling_root)
    dataset_name = args.dataset_name or Path(args.fine_dir).name
    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = layout.runs_root / args.suite_name / dataset_name / f"{stamp}__fine_reranker_v10__{args.tag or 'run'}"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"script": str(Path(__file__).resolve()), "mode": "plan" if args.plan_only else "execute", "config": vars(args), "run_dir": str(run_dir)}
    maybe_write_manifest(run_dir / "run_manifest.json", manifest)
    print(f"[PLAN] fine_dir={args.fine_dir}")
    print(f"[PLAN] run_dir={run_dir}")
    if args.plan_only:
        return 0

    set_seed(args.seed)
    dataset = FineEventDataset(args.fine_dir, max_events=args.max_events)
    split_manifest = dataset.split_manifest
    train_idx = [idx for idx in split_manifest["train_indices"] if idx < len(dataset)]
    val_idx = [idx for idx in split_manifest["val_indices"] if idx < len(dataset)]
    test_idx = [idx for idx in split_manifest["test_indices"] if idx < len(dataset)]
    cleanup = compute_cleanup(
        dataset,
        train_idx,
        variance_threshold=args.feature_variance_threshold,
        corr_threshold=args.feature_corr_threshold,
        max_events=args.feature_cleanup_max_events,
    )
    keep_indices = list(cleanup["keep_indices"])
    maybe_write_manifest(run_dir / "feature_cleanup_manifest.json", cleanup)
    x_mean, x_std = compute_scalers(dataset, train_idx, keep_indices)
    train_ds = make_scaled_subset(dataset, train_idx, keep_indices, x_mean, x_std)
    val_ds = make_scaled_subset(dataset, val_idx, keep_indices, x_mean, x_std)
    test_ds = make_scaled_subset(dataset, test_idx, keep_indices, x_mean, x_std)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    model = MultiPositiveFineReranker(
        in_dim=len(keep_indices),
        hidden_dim=args.hidden_dim,
        num_layers=args.layers,
        num_heads=args.heads,
        dropout=args.dropout,
        edge_dim=dataset.edge_dim,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    topk_list = parse_topk(args.topk)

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
        return segmented_metrics(scores, counts, labels, topk_list)

    best = None
    best_metric = -float("inf")
    no_improve = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        graph_count = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                scores = model(batch)
                labels = batch.y.float()
                weights = torch.ones_like(labels)
                weights[labels > 0.5] = float(args.positive_weight)
                loss = F.binary_cross_entropy_with_logits(scores, labels, weight=weights)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += float(loss.item()) * int(batch.num_graphs)
            graph_count += int(batch.num_graphs)
        row = {"epoch": epoch, "train_loss": epoch_loss / max(graph_count, 1), "lr": optimizer.param_groups[0]["lr"]}
        if epoch == 1 or epoch % args.val_every == 0:
            val_metrics = evaluate(val_loader)
            test_metrics = evaluate(test_loader)
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            row.update({f"test_{k}": v for k, v in test_metrics.items()})
            selection_metric = float(val_metrics.get("hit@10", 0.0))
            scheduler.step(selection_metric)
            if selection_metric > best_metric:
                best_metric = selection_metric
                best = {
                    "epoch": int(epoch),
                    "selection_metric": float(selection_metric),
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "model_config": {
                        "in_dim": int(len(keep_indices)),
                        "hidden_dim": int(args.hidden_dim),
                        "num_layers": int(args.layers),
                        "num_heads": int(args.heads),
                        "dropout": float(args.dropout),
                        "edge_dim": int(dataset.edge_dim),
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
        raise RuntimeError("Fine training never produced validation metrics")
    torch.save(best, run_dir / "model_checkpoint.pt")
    summary = {
        "script": str(Path(__file__).resolve()),
        "fine_dir": str(args.fine_dir),
        "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "feature_cleanup": cleanup,
        "best_epoch": int(best["epoch"]),
        "selection_metric": float(best["selection_metric"]),
        "val_metrics": best["val_metrics"],
        "test_metrics": best["test_metrics"],
        "history": history,
    }
    maybe_write_manifest(run_dir / "metrics_summary.json", summary)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
