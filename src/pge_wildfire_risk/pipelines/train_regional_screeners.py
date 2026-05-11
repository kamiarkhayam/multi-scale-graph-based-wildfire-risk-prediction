"""Train the paper's Stage A regional screeners.

These models operate on the materialized coarse datasets and provide the shared
regional shortlist used later by the local refinement stages. The same driver
supports both graph models and non-graph baselines so the paper comparison
stays aligned at the dataset and split level.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader

from regional_benchmark_utils import (
    TemporalCoarseDataset,
    apply_feature_cleanup_and_scale,
    compute_feature_cleanup_manifest,
    compute_feature_scaler,
    default_temporal_benchmark_v10_layout,
    flatten_part_rows,
    maybe_write_manifest,
    predict_child_to_parent,
    select_threshold,
    summarize_prob_matrix,
)
from train_coarse_binary_region_epd_v6 import EPDRegionProposalModel
from train_coarse_binary_region_gnn_v5 import BinaryRegionProposalGNN


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a temporal coarse multi-label benchmark model on horizon-specific datasets."
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--model-kind",
        required=True,
        choices=("mgnn", "mlp", "cnn", "xgboost", "catboost", "ngboost", "balanced_rf"),
    )
    parser.add_argument("--parent-dataset-dir", type=Path, default=None)
    parser.add_argument("--modeling-root", type=Path, default=None)
    parser.add_argument("--suite-name", default="temporal_benchmark_v10")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--member-seeds", default="42,43")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--processor-layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--positive-weight", type=float, default=4.0)
    parser.add_argument("--selection-metric", default="pr_auc")
    parser.add_argument("--threshold-strategy", choices=("fixed", "val_f1", "val_f05", "val_pr_auc"), default="val_f05")
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--topk", default="1,3,5,10")
    parser.add_argument("--feature-corr-threshold", type=float, default=0.95)
    parser.add_argument("--feature-variance-threshold", type=float, default=1e-8)
    parser.add_argument("--cleanup-sample-events", type=int, default=64)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true")
    return parser


def parse_csv_ints(text: str) -> list[int]:
    return [int(chunk.strip()) for chunk in text.split(",") if chunk.strip()]


def parse_topk(text: str) -> list[int]:
    return [int(chunk.strip()) for chunk in text.split(",") if chunk.strip()]


def prepare_run_dir(layout, suite_name: str, dataset_name: str, model_kind: str, tag: str | None) -> Path:
    """Create a timestamped run directory inside the Stage A workspace."""
    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"__{model_kind}__{tag}" if tag else f"__{model_kind}"
    run_dir = layout.runs_root / suite_name / dataset_name / f"{stamp}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _event_labels_matrix(dataset: TemporalCoarseDataset, rows: list[int]) -> np.ndarray:
    return np.stack([dataset.data_list[idx].y.cpu().numpy().astype(np.float32) for idx in rows], axis=0)


def _event_row_lookup(dataset: TemporalCoarseDataset, rows: list[int]) -> dict[int, int]:
    return {
        int(getattr(dataset.data_list[idx], "event_id", dataset.event_ids[idx])): pos
        for pos, idx in enumerate(rows)
    }


def _selection_metric(metrics: dict[str, float], metric_name: str) -> float:
    if metric_name in metrics:
        value = metrics[metric_name]
        return float(value if value == value else -1.0)
    for fallback in ("pr_auc", "f1", "recall@5", "hit@5", "precision@5"):
        if fallback in metrics:
            value = metrics[fallback]
            return float(value if value == value else -1.0)
    return 0.0


def _reshape_batch_y(batch, num_parts: int, device: torch.device) -> torch.Tensor:
    if isinstance(batch, list):
        rows = [data.y.view(-1).float() for data in batch]
        return torch.stack(rows, dim=0).to(device)
    return batch.y.view(batch.num_graphs, num_parts).float().to(device)


def _batch_event_ids(batch, device: torch.device) -> torch.Tensor:
    if isinstance(batch, list):
        return torch.tensor([int(data.event_id) for data in batch], dtype=torch.long, device=device)
    return getattr(batch, "event_id").view(-1).long().to(device)


class PartwiseMLP(nn.Module):
    def __init__(self, *, in_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        layers = []
        last_dim = in_dim
        for _ in range(max(1, num_layers)):
            layers.extend([nn.Linear(last_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, data):
        logits = self.net(data.x).squeeze(-1)
        batch_size = int(data.num_graphs)
        num_parts = int(logits.shape[0] // batch_size)
        return logits.view(batch_size, num_parts)


class CoarseCNN1D(nn.Module):
    def __init__(self, *, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(self, data):
        batch_size = int(data.num_graphs)
        num_parts = int(data.x.shape[0] // batch_size)
        x = data.x.view(batch_size, num_parts, data.x.shape[1]).transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = self.dropout(x)
        x = F.relu(self.conv2(x))
        x = self.dropout(x)
        return self.head(x).squeeze(1)


def _make_allowed_mask(
    event_ids: torch.Tensor,
    child_to_parent: np.ndarray | None,
    parent_labels: np.ndarray | None,
    parent_row_lookup: dict[int, int] | None,
    num_parts: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Restrict child-part predictions to the parents allowed by a higher level."""
    if child_to_parent is None or parent_labels is None or parent_row_lookup is None:
        return None
    event_ids_np = event_ids.detach().cpu().numpy().astype(np.int64)
    parent_rows_idx = np.asarray(
        [parent_row_lookup.get(int(event_id), -1) for event_id in event_ids_np],
        dtype=np.int64,
    )
    if np.any(parent_rows_idx < 0):
        missing = [int(event_id) for event_id, row_idx in zip(event_ids_np, parent_rows_idx) if row_idx < 0]
        raise RuntimeError(
            f"Parent masking is missing event ids in the current split: {missing[:10]}"
            + ("..." if len(missing) > 10 else "")
        )
    parent_rows = torch.from_numpy(parent_labels[parent_rows_idx]).to(device=device, dtype=torch.float32)
    child_to_parent_t = torch.from_numpy(child_to_parent).to(device=device, dtype=torch.long)
    allowed = parent_rows[:, child_to_parent_t] > 0.5
    if allowed.shape[1] != num_parts:
        raise RuntimeError("Parent masking produced incorrect num_parts")
    return allowed


def _apply_mask(logits: torch.Tensor, allowed_mask: torch.Tensor | None) -> torch.Tensor:
    if allowed_mask is None:
        return logits
    fill = torch.full_like(logits, -1e4)
    return torch.where(allowed_mask, logits, fill)


def _loss_with_mask(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    positive_weight: float,
    allowed_mask: torch.Tensor | None,
) -> torch.Tensor:
    weights = torch.ones_like(labels)
    weights[labels > 0.5] = float(positive_weight)
    if allowed_mask is not None:
        allowed_mask = allowed_mask | (labels > 0.5)
        weights = weights * allowed_mask.float()
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    loss = loss * weights
    return loss.sum() / torch.clamp(weights.sum(), min=1.0)


def _predict_probs(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    child_to_parent: np.ndarray | None,
    parent_labels: np.ndarray | None,
    parent_row_lookup: dict[int, int] | None,
    num_parts: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_rows = []
    label_rows = []
    with torch.no_grad():
        for batch in loader:
            labels = _reshape_batch_y(batch, num_parts, device)
            event_ids = _batch_event_ids(batch, device)
            batch = batch.to(device)
            logits = model(batch)
            allowed_mask = _make_allowed_mask(
                event_ids,
                child_to_parent,
                parent_labels,
                parent_row_lookup,
                num_parts,
                device,
            )
            logits = _apply_mask(logits, allowed_mask)
            probs_rows.append(torch.sigmoid(logits).detach().cpu().numpy())
            label_rows.append(labels.detach().cpu().numpy())
    probs = np.concatenate(probs_rows, axis=0) if probs_rows else np.empty((0, num_parts), dtype=np.float32)
    labels = np.concatenate(label_rows, axis=0) if label_rows else np.empty((0, num_parts), dtype=np.float32)
    return probs, labels


def train_single_neural(
    *,
    model: nn.Module,
    model_kind: str,
    model_config: dict[str, Any],
    train_graphs: list,
    val_graphs: list,
    test_graphs: list,
    train_parent_labels: np.ndarray | None,
    val_parent_labels: np.ndarray | None,
    test_parent_labels: np.ndarray | None,
    train_parent_row_lookup: dict[int, int] | None,
    val_parent_row_lookup: dict[int, int] | None,
    test_parent_row_lookup: dict[int, int] | None,
    child_to_parent: np.ndarray | None,
    batch_size: int,
    epochs: int,
    val_every: int,
    patience: int,
    lr: float,
    weight_decay: float,
    positive_weight: float,
    threshold_strategy: str,
    decision_threshold: float,
    topk_list: list[int],
    selection_metric_name: str,
    device: torch.device,
    num_parts: int,
) -> dict[str, Any]:
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best = None
    best_metric = -float("inf")
    no_improve = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_graphs = 0
        for batch in train_loader:
            labels = _reshape_batch_y(batch, num_parts, device)
            event_ids = _batch_event_ids(batch, device)
            optimizer.zero_grad(set_to_none=True)
            batch = batch.to(device)
            allowed_mask = _make_allowed_mask(
                event_ids,
                child_to_parent,
                train_parent_labels,
                train_parent_row_lookup,
                num_parts,
                device,
            )
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(batch)
                loss = _loss_with_mask(
                    logits,
                    labels,
                    positive_weight=positive_weight,
                    allowed_mask=allowed_mask,
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += float(loss.item()) * int(labels.shape[0])
            epoch_graphs += int(labels.shape[0])

        row = {"epoch": epoch, "train_loss": epoch_loss / max(epoch_graphs, 1), "lr": optimizer.param_groups[0]["lr"]}
        if epoch == 1 or epoch % val_every == 0:
            val_probs, val_labels = _predict_probs(
                model,
                val_loader,
                device=device,
                child_to_parent=child_to_parent,
                parent_labels=val_parent_labels,
                parent_row_lookup=val_parent_row_lookup,
                num_parts=num_parts,
            )
            test_probs, test_labels = _predict_probs(
                model,
                test_loader,
                device=device,
                child_to_parent=child_to_parent,
                parent_labels=test_parent_labels,
                parent_row_lookup=test_parent_row_lookup,
                num_parts=num_parts,
            )
            threshold = select_threshold(
                val_labels.reshape(-1),
                val_probs.reshape(-1),
                strategy=threshold_strategy,
                fixed_threshold=decision_threshold,
            )
            val_metrics = summarize_prob_matrix(val_probs, val_labels, threshold=threshold, topk_list=topk_list)
            test_metrics = summarize_prob_matrix(test_probs, test_labels, threshold=threshold, topk_list=topk_list)
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            row.update({f"test_{k}": v for k, v in test_metrics.items()})
            selection_metric = _selection_metric(val_metrics, selection_metric_name)
            scheduler.step(selection_metric)
            if selection_metric > best_metric:
                best_metric = selection_metric
                best = {
                    "kind": model_kind,
                    "config": dict(model_config),
                    "epoch": int(epoch),
                    "selection_metric": float(selection_metric),
                    "threshold": float(threshold),
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                }
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                history.append(row)
                break
        history.append(row)

    if best is None:
        raise RuntimeError("Training never produced validation metrics")
    best["history"] = history
    return best


def build_neural_model(
    model_kind: str,
    *,
    in_dim: int,
    edge_dim: int,
    hidden_dim: int,
    layers: int,
    heads: int,
    dropout: float,
    processor_layers: int,
) -> tuple[nn.Module, dict[str, Any]]:
    if model_kind == "gnn":
        config = {
            "in_dim": in_dim,
            "hidden_dim": hidden_dim,
            "num_layers": layers,
            "num_heads": heads,
            "dropout": dropout,
            "edge_dim": edge_dim,
        }
        return BinaryRegionProposalGNN(**config), config
    if model_kind == "epd":
        config = {
            "in_dim": in_dim,
            "hidden_dim": hidden_dim,
            "processor_layers": processor_layers,
            "heads": heads,
            "dropout": dropout,
            "edge_dim": edge_dim,
        }
        return EPDRegionProposalModel(**config), config
    if model_kind == "mlp":
        config = {"in_dim": in_dim, "hidden_dim": hidden_dim, "num_layers": layers, "dropout": dropout}
        return PartwiseMLP(**config), config
    if model_kind == "cnn":
        config = {"in_dim": in_dim, "hidden_dim": hidden_dim, "dropout": dropout}
        return CoarseCNN1D(**config), config
    raise ValueError(f"Unsupported neural model kind: {model_kind}")


def fit_tree_model(model_kind: str, X_train: np.ndarray, y_train: np.ndarray, seed: int):
    if model_kind == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=8,
        ).fit(X_train, y_train)
    if model_kind == "catboost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            iterations=250,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=seed,
            verbose=False,
        )
        model.fit(X_train, y_train)
        return model
    if model_kind == "ngboost":
        from ngboost import NGBClassifier
        from ngboost.distns import k_categorical

        model = NGBClassifier(
            Dist=k_categorical(2),
            n_estimators=200,
            learning_rate=0.05,
            random_state=seed,
            verbose=False,
        )
        model.fit(X_train, y_train)
        return model
    if model_kind == "balanced_rf":
        from imblearn.ensemble import BalancedRandomForestClassifier

        model = BalancedRandomForestClassifier(
            n_estimators=300,
            random_state=seed,
            n_jobs=8,
        )
        model.fit(X_train, y_train)
        return model
    raise ValueError(f"Unsupported tree model kind: {model_kind}")


def predict_tree_probs(model, model_kind: str, X: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(X)
    probs = np.asarray(probs)
    if probs.ndim == 2:
        return probs[:, 1]
    return probs[..., 1]


def reshape_flat_probs(probs_flat: np.ndarray, data_list: list) -> np.ndarray:
    rows = []
    offset = 0
    for data in data_list:
        count = int(data.x.shape[0])
        rows.append(probs_flat[offset : offset + count])
        offset += count
    return np.stack(rows, axis=0)


def main() -> int:
    args = build_arg_parser().parse_args()
    layout = default_temporal_benchmark_v10_layout(args.modeling_root)
    try:
        dataset_rel = Path(args.dataset_dir).relative_to(layout.coarse_datasets_root)
        dataset_name = args.dataset_name or str(dataset_rel)
    except ValueError:
        dataset_name = args.dataset_name or args.dataset_dir.name
    run_dir = prepare_run_dir(layout, args.suite_name, dataset_name.replace("\\", "/"), args.model_kind, args.tag)
    manifest = {
        "script": str(Path(__file__).resolve()),
        "mode": "plan" if args.plan_only else "execute",
        "config": vars(args),
        "run_dir": str(run_dir),
    }
    maybe_write_manifest(run_dir / "run_manifest.json", manifest)
    print(f"[PLAN] dataset_dir={args.dataset_dir}")
    print(f"[PLAN] model_kind={args.model_kind} | run_dir={run_dir}")
    if args.plan_only:
        return 0

    set_seed(args.seed)
    dataset = TemporalCoarseDataset(args.dataset_dir)
    split_manifest = dataset.split_manifest
    train_idx = list(split_manifest["train_indices"])
    val_idx = list(split_manifest["val_indices"])
    test_idx = list(split_manifest["test_indices"])
    if args.max_events is not None:
        cutoff = int(args.max_events)
        keep = set(range(min(cutoff, len(dataset.data_list))))
        train_idx = [idx for idx in train_idx if idx in keep]
        val_idx = [idx for idx in val_idx if idx in keep]
        test_idx = [idx for idx in test_idx if idx in keep]
        dataset.data_list = dataset.data_list[:cutoff]
        dataset.event_ids = dataset.event_ids[:cutoff]

    dataset_manifest = json.loads((args.dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    feature_names = dataset_manifest.get(
        "feature_names",
        [f"node_feat_{idx:03d}" for idx in range(dataset.num_features)],
    )
    # Feature cleanup is fit once on the training split so graph and baseline
    # models see the same cleaned/co-normalized coarse feature space.
    sample_rows = train_idx[: max(1, min(args.cleanup_sample_events, len(train_idx)))]
    sample_x = np.concatenate([dataset.data_list[idx].x.cpu().numpy() for idx in sample_rows], axis=0)
    feature_cleanup = compute_feature_cleanup_manifest(
        sample_x,
        feature_names,
        variance_threshold=args.feature_variance_threshold,
        corr_threshold=args.feature_corr_threshold,
    )
    keep_indices = list(feature_cleanup["keep_indices"])
    maybe_write_manifest(run_dir / "feature_cleanup_manifest.json", feature_cleanup)

    x_mean, x_std = compute_feature_scaler([dataset.data_list[idx] for idx in train_idx], keep_indices)
    train_graphs = apply_feature_cleanup_and_scale([dataset.data_list[idx] for idx in train_idx], keep_indices, x_mean, x_std)
    val_graphs = apply_feature_cleanup_and_scale([dataset.data_list[idx] for idx in val_idx], keep_indices, x_mean, x_std)
    test_graphs = apply_feature_cleanup_and_scale([dataset.data_list[idx] for idx in test_idx], keep_indices, x_mean, x_std)
    val_labels = _event_labels_matrix(dataset, val_idx)
    test_labels = _event_labels_matrix(dataset, test_idx)
    topk_list = parse_topk(args.topk)

    child_to_parent = None
    parent_train = parent_val = parent_test = None
    parent_train_lookup = parent_val_lookup = parent_test_lookup = None
    parent_manifest = None
    if args.parent_dataset_dir is not None:
        # Parent masking is how ignition-style hierarchical screeners keep a
        # child partition aligned with an upstream coarse shortlist.
        parent_dataset = TemporalCoarseDataset(args.parent_dataset_dir)
        child_to_parent, parent_manifest = predict_child_to_parent(args.dataset_dir, args.parent_dataset_dir)
        parent_train = _event_labels_matrix(parent_dataset, train_idx)
        parent_val = _event_labels_matrix(parent_dataset, val_idx)
        parent_test = _event_labels_matrix(parent_dataset, test_idx)
        parent_train_lookup = _event_row_lookup(parent_dataset, train_idx)
        parent_val_lookup = _event_row_lookup(parent_dataset, val_idx)
        parent_test_lookup = _event_row_lookup(parent_dataset, test_idx)
        maybe_write_manifest(run_dir / "parent_mask_manifest.json", parent_manifest)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {
        "script": str(Path(__file__).resolve()),
        "dataset_dir": str(args.dataset_dir),
        "model_kind": args.model_kind,
        "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "feature_cleanup": feature_cleanup,
        "parent_manifest": parent_manifest,
    }

    if args.model_kind in {"mgnn", "mlp", "cnn"}:
        member_results: dict[str, Any] = {}
        if args.model_kind == "mgnn":
            # The released graph family is an ensemble of coarse graph members,
            # paired with the EPD variant used in the paper comparison.
            for seed in parse_csv_ints(args.member_seeds):
                set_seed(seed)
                model, config = build_neural_model(
                    "gnn",
                    in_dim=len(keep_indices),
                    edge_dim=dataset.edge_dim,
                    hidden_dim=args.hidden_dim,
                    layers=args.layers,
                    heads=args.heads,
                    dropout=args.dropout,
                    processor_layers=args.processor_layers,
                )
                member_results[f"gat_seed{seed}"] = train_single_neural(
                    model=model,
                    model_kind="gat",
                    model_config=config,
                    train_graphs=train_graphs,
                    val_graphs=val_graphs,
                    test_graphs=test_graphs,
                    train_parent_labels=parent_train,
                    val_parent_labels=parent_val,
                    test_parent_labels=parent_test,
                    train_parent_row_lookup=parent_train_lookup,
                    val_parent_row_lookup=parent_val_lookup,
                    test_parent_row_lookup=parent_test_lookup,
                    child_to_parent=child_to_parent,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    val_every=args.val_every,
                    patience=args.patience,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    positive_weight=args.positive_weight,
                    threshold_strategy=args.threshold_strategy,
                    decision_threshold=args.decision_threshold,
                    topk_list=topk_list,
                    selection_metric_name=args.selection_metric,
                    device=device,
                    num_parts=dataset.num_parts,
                )
            set_seed(args.seed)
            epd_model, epd_config = build_neural_model(
                "epd",
                in_dim=len(keep_indices),
                edge_dim=dataset.edge_dim,
                hidden_dim=args.hidden_dim,
                layers=args.layers,
                heads=args.heads,
                dropout=args.dropout,
                processor_layers=args.processor_layers,
            )
            member_results["epd_v6"] = train_single_neural(
                model=epd_model,
                model_kind="epd",
                model_config=epd_config,
                train_graphs=train_graphs,
                val_graphs=val_graphs,
                test_graphs=test_graphs,
                train_parent_labels=parent_train,
                val_parent_labels=parent_val,
                test_parent_labels=parent_test,
                train_parent_row_lookup=parent_train_lookup,
                val_parent_row_lookup=parent_val_lookup,
                test_parent_row_lookup=parent_test_lookup,
                child_to_parent=child_to_parent,
                batch_size=args.batch_size,
                epochs=args.epochs,
                val_every=args.val_every,
                patience=args.patience,
                lr=args.lr,
                weight_decay=args.weight_decay,
                positive_weight=args.positive_weight,
                threshold_strategy=args.threshold_strategy,
                decision_threshold=args.decision_threshold,
                topk_list=topk_list,
                selection_metric_name=args.selection_metric,
                device=device,
                num_parts=dataset.num_parts,
            )

            reduced_members = []
            val_probs_members = []
            test_probs_members = []
            for name, result in member_results.items():
                model_type = "epd" if result["kind"] == "epd" else "gnn"
                model, _ = build_neural_model(
                    model_type,
                    in_dim=len(keep_indices),
                    edge_dim=dataset.edge_dim,
                    hidden_dim=args.hidden_dim,
                    layers=args.layers,
                    heads=args.heads,
                    dropout=args.dropout,
                    processor_layers=args.processor_layers,
                )
                model.load_state_dict(result["state_dict"])
                model = model.to(device)
                val_probs, _ = _predict_probs(
                    model,
                    DataLoader(val_graphs, batch_size=args.batch_size, shuffle=False),
                    device=device,
                    child_to_parent=child_to_parent,
                    parent_labels=parent_val,
                    parent_row_lookup=parent_val_lookup,
                    num_parts=dataset.num_parts,
                )
                test_probs, _ = _predict_probs(
                    model,
                    DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False),
                    device=device,
                    child_to_parent=child_to_parent,
                    parent_labels=parent_test,
                    parent_row_lookup=parent_test_lookup,
                    num_parts=dataset.num_parts,
                )
                val_probs_members.append(val_probs)
                test_probs_members.append(test_probs)
                member_payload = {
                    "name": name,
                    "kind": result["kind"],
                    "config": result["config"],
                    "state_dict": result["state_dict"],
                    "epoch": int(result["epoch"]),
                    "threshold": float(result["threshold"]),
                    "selection_metric": float(result["selection_metric"]),
                    "val_metrics": result["val_metrics"],
                    "test_metrics": result["test_metrics"],
                }
                reduced_members.append(member_payload)
                torch.save(member_payload, run_dir / f"{name}_best.pt")

            val_probs = np.mean(np.stack(val_probs_members, axis=0), axis=0)
            test_probs = np.mean(np.stack(test_probs_members, axis=0), axis=0)
            threshold = select_threshold(
                val_labels.reshape(-1),
                val_probs.reshape(-1),
                strategy=args.threshold_strategy,
                fixed_threshold=args.decision_threshold,
            )
            val_metrics = summarize_prob_matrix(val_probs, val_labels, threshold=threshold, topk_list=topk_list)
            test_metrics = summarize_prob_matrix(test_probs, test_labels, threshold=threshold, topk_list=topk_list)
            checkpoint = {
                "script": str(Path(__file__).resolve()),
                "model_kind": "mgnn",
                "config": vars(args),
                "dataset_dir": str(args.dataset_dir),
                "keep_indices": keep_indices,
                "x_mean": x_mean.cpu(),
                "x_std": x_std.cpu(),
                "num_parts": int(dataset.num_parts),
                "edge_dim": int(dataset.edge_dim),
                "members": reduced_members,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "threshold": float(threshold),
                "parent_manifest": parent_manifest,
            }
            torch.save(checkpoint, run_dir / "model_checkpoint.pt")
            summary.update(
                {
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "threshold": float(threshold),
                    "member_results": {
                        name: {
                            "kind": result["kind"],
                            "epoch": int(result["epoch"]),
                            "selection_metric": float(result["selection_metric"]),
                            "val_metrics": result["val_metrics"],
                            "test_metrics": result["test_metrics"],
                        }
                        for name, result in member_results.items()
                    },
                }
            )
        else:
            set_seed(args.seed)
            model, config = build_neural_model(
                args.model_kind,
                in_dim=len(keep_indices),
                edge_dim=dataset.edge_dim,
                hidden_dim=args.hidden_dim,
                layers=args.layers,
                heads=args.heads,
                dropout=args.dropout,
                processor_layers=args.processor_layers,
            )
            result = train_single_neural(
                model=model,
                model_kind=args.model_kind,
                model_config=config,
                train_graphs=train_graphs,
                val_graphs=val_graphs,
                test_graphs=test_graphs,
                train_parent_labels=parent_train,
                val_parent_labels=parent_val,
                test_parent_labels=parent_test,
                train_parent_row_lookup=parent_train_lookup,
                val_parent_row_lookup=parent_val_lookup,
                test_parent_row_lookup=parent_test_lookup,
                child_to_parent=child_to_parent,
                batch_size=args.batch_size,
                epochs=args.epochs,
                val_every=args.val_every,
                patience=args.patience,
                lr=args.lr,
                weight_decay=args.weight_decay,
                positive_weight=args.positive_weight,
                threshold_strategy=args.threshold_strategy,
                decision_threshold=args.decision_threshold,
                topk_list=topk_list,
                selection_metric_name=args.selection_metric,
                device=device,
                num_parts=dataset.num_parts,
            )
            checkpoint = {
                "script": str(Path(__file__).resolve()),
                "model_kind": args.model_kind,
                "config": vars(args),
                "dataset_dir": str(args.dataset_dir),
                "keep_indices": keep_indices,
                "x_mean": x_mean.cpu(),
                "x_std": x_std.cpu(),
                "num_parts": int(dataset.num_parts),
                "edge_dim": int(dataset.edge_dim),
                "model_config": result["config"],
                "state_dict": result["state_dict"],
                "val_metrics": result["val_metrics"],
                "test_metrics": result["test_metrics"],
                "threshold": float(result["threshold"]),
                "parent_manifest": parent_manifest,
            }
            torch.save(checkpoint, run_dir / "model_checkpoint.pt")
            summary.update(
                {
                    "val_metrics": result["val_metrics"],
                    "test_metrics": result["test_metrics"],
                    "threshold": float(result["threshold"]),
                }
            )
    else:
        X_train, y_train, _ = flatten_part_rows(train_graphs)
        X_val, y_val, _ = flatten_part_rows(val_graphs)
        X_test, y_test, _ = flatten_part_rows(test_graphs)
        model = fit_tree_model(args.model_kind, X_train, y_train.astype(int), args.seed)
        val_probs_flat = predict_tree_probs(model, args.model_kind, X_val)
        test_probs_flat = predict_tree_probs(model, args.model_kind, X_test)
        val_probs = reshape_flat_probs(val_probs_flat, val_graphs)
        test_probs = reshape_flat_probs(test_probs_flat, test_graphs)
        threshold = select_threshold(
            val_labels.reshape(-1),
            val_probs.reshape(-1),
            strategy=args.threshold_strategy,
            fixed_threshold=args.decision_threshold,
        )
        val_metrics = summarize_prob_matrix(val_probs, val_labels, threshold=threshold, topk_list=topk_list)
        test_metrics = summarize_prob_matrix(test_probs, test_labels, threshold=threshold, topk_list=topk_list)
        with open(run_dir / "model.pkl", "wb") as handle:
            pickle.dump(model, handle)
        summary.update(
            {
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "threshold": float(threshold),
            }
        )

    maybe_write_manifest(run_dir / "metrics_summary.json", summary)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
