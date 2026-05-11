"""Summarize the ignition feature-engineering comparison reported in the paper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ignition_common import coarse_key, horizon_dirname, write_json


SUITE_NAME = "ignition_feature_engineered_compare_v1"
CPU_MODELS = ("xgboost", "catboost", "ngboost", "balanced_rf")
GPU_MODELS = ("mlp", "cnn", "mgnn")
ALL_MODEL_LABELS = ("mlp", "cnn", "xgboost", "catboost", "ngboost", "balanced_rf", "mgnn", "mgnn_hier")
LOWER_IS_BETTER = {"mean_best_rank"}
DEFAULT_HORIZONS = (1, 3, 7, 14, 30)
DEFAULT_K_VALUES = (10, 50, 150)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare original vs engineered ignition coarse benchmark runs."
    )
    parser.add_argument("--modeling-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--horizons", default=",".join(str(v) for v in DEFAULT_HORIZONS))
    parser.add_argument("--k-values", default=",".join(str(v) for v in DEFAULT_K_VALUES))
    parser.add_argument("--allow-missing", action="store_true")
    return parser


def parse_int_csv(text: str) -> list[int]:
    return [int(chunk.strip()) for chunk in str(text).replace("|", ",").split(",") if chunk.strip()]


def _candidate_metrics_dir(
    modeling_root: Path,
    horizon_days: int,
    k_value: int,
    variant: str,
) -> Path:
    modeling_root = Path(modeling_root)
    flat_dir = (
        modeling_root
        / "runs"
        / SUITE_NAME
        / f"h{int(horizon_days):02d}d_k{int(k_value):03d}_{str(variant).strip().lower()}"
    )
    if flat_dir.exists():
        return flat_dir
    return (
        modeling_root
        / "runs"
        / SUITE_NAME
        / horizon_dirname(horizon_days)
        / f"coarse_{coarse_key(k_value)}"
        / f"{str(variant).strip().lower()}_matched"
    )


def _load_matching_summaries(
    metrics_root: Path,
    *,
    model_kind: str,
    require_parent: bool | None,
) -> list[tuple[Path, dict]]:
    matches: list[tuple[Path, dict]] = []
    for metrics_path in sorted(metrics_root.glob("*/metrics_summary.json")):
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(payload.get("model_kind")) != str(model_kind):
            continue
        parent_manifest = payload.get("parent_manifest")
        # Older or rerun hierarchical mGNN jobs do not always populate
        # ``parent_manifest`` in metrics_summary.json, but they do retain the
        # hierarchical tag in the run directory name.
        has_parent = bool(parent_manifest) or "mgnn_hier" in str(metrics_path.parent).lower()
        if require_parent is True and not has_parent:
            continue
        if require_parent is False and has_parent:
            continue
        matches.append((metrics_path, payload))
    return matches


def _pick_single_summary(
    metrics_root: Path,
    *,
    model_label: str,
) -> tuple[Path, dict] | None:
    if model_label == "mgnn_hier":
        matches = _load_matching_summaries(metrics_root, model_kind="mgnn", require_parent=True)
    elif model_label == "mgnn":
        matches = _load_matching_summaries(metrics_root, model_kind="mgnn", require_parent=False)
    else:
        matches = _load_matching_summaries(metrics_root, model_kind=model_label, require_parent=None)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]

    def score(item: tuple[Path, dict]) -> float:
        payload = item[1]
        val_metrics = payload.get("val_metrics") or {}
        for key in ("recall@5", "hit@5", "pr_auc", "f1"):
            value = val_metrics.get(key)
            if value is not None:
                try:
                    return float(value)
                except Exception:
                    pass
        return float("-inf")

    return sorted(matches, key=score, reverse=True)[0]


def _winner(metric_name: str, delta: float) -> str:
    if pd.isna(delta):
        return "unknown"
    if metric_name in LOWER_IS_BETTER:
        if delta < 0:
            return "augmented"
        if delta > 0:
            return "original"
        return "tie"
    if delta > 0:
        return "augmented"
    if delta < 0:
        return "original"
    return "tie"


def main() -> None:
    args = build_arg_parser().parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    compare_rows: list[dict] = []

    for horizon_days in parse_int_csv(args.horizons):
        for k_value in parse_int_csv(args.k_values):
            for model_label in ALL_MODEL_LABELS:
                original_dir = _candidate_metrics_dir(args.modeling_root, horizon_days, k_value, "original")
                augmented_dir = _candidate_metrics_dir(args.modeling_root, horizon_days, k_value, "augmented")
                original_match = _pick_single_summary(original_dir, model_label=model_label)
                augmented_match = _pick_single_summary(augmented_dir, model_label=model_label)
                if original_match is None or augmented_match is None:
                    if args.allow_missing:
                        continue
                    raise FileNotFoundError(
                        f"Missing summary for horizon={horizon_days}, k={k_value}, model={model_label}: "
                        f"original={original_match is not None}, augmented={augmented_match is not None}"
                    )

                orig_path, orig_payload = original_match
                aug_path, aug_payload = augmented_match
                orig_metrics = dict(orig_payload.get("test_metrics") or {})
                aug_metrics = dict(aug_payload.get("test_metrics") or {})
                metric_names = sorted(
                    key
                    for key in set(orig_metrics.keys()) | set(aug_metrics.keys())
                    if key != "threshold"
                )

                row = {
                    "horizon_days": int(horizon_days),
                    "k_value": int(k_value),
                    "model_label": model_label,
                    "original_metrics_path": str(orig_path),
                    "augmented_metrics_path": str(aug_path),
                }
                for metric_name in metric_names:
                    row[f"{metric_name}_original"] = float(orig_metrics.get(metric_name, float("nan")))
                    row[f"{metric_name}_augmented"] = float(aug_metrics.get(metric_name, float("nan")))
                    delta = row[f"{metric_name}_augmented"] - row[f"{metric_name}_original"]
                    row[f"{metric_name}_delta_augmented_minus_original"] = delta
                    row[f"{metric_name}_winner"] = _winner(metric_name, delta)
                    compare_rows.append(
                        {
                            "horizon_days": int(horizon_days),
                            "k_value": int(k_value),
                            "model_label": model_label,
                            "metric": metric_name,
                            "original": row[f"{metric_name}_original"],
                            "augmented": row[f"{metric_name}_augmented"],
                            "delta_augmented_minus_original": delta,
                            "winner": row[f"{metric_name}_winner"],
                        }
                    )
                summary_rows.append(row)

    wide_df = pd.DataFrame(summary_rows)
    long_df = pd.DataFrame(compare_rows)
    wide_path = out_root / "ignition_feature_engineered_compare_wide.csv"
    long_path = out_root / "ignition_feature_engineered_compare_long.csv"
    md_path = out_root / "ignition_feature_engineered_compare_summary.md"
    json_path = out_root / "ignition_feature_engineered_compare_summary.json"

    wide_df.to_csv(wide_path, index=False)
    long_df.to_csv(long_path, index=False)

    md_lines = [
        "# Ignition Feature-Engineered Benchmark Compare",
        "",
        "- Comparison: original ignition coarse benchmark vs engineered hourly + attack-angle augmentation",
        "- Spatial scales: `K=10`, `K=50`, `K=150`",
        "- Horizons: `1d`, `3d`, `7d`, `14d`, `30d`",
        "- Models: `mlp`, `cnn`, `xgboost`, `catboost`, `ngboost`, `balanced_rf`, `mgnn`, `mgnn_hier`",
        "",
    ]
    for k_value in sorted(long_df["k_value"].unique().tolist()):
        md_lines.append(f"## K={int(k_value)}")
        md_lines.append("")
        subset_k = long_df[long_df["k_value"] == k_value]
        for horizon_days in sorted(subset_k["horizon_days"].unique().tolist(), reverse=True):
            subset_h = subset_k[subset_k["horizon_days"] == horizon_days]
            md_lines.append(f"### Horizon {int(horizon_days)}d")
            md_lines.append("")
            for model_label in ALL_MODEL_LABELS:
                model_rows = subset_h[subset_h["model_label"] == model_label]
                if model_rows.empty:
                    continue
                hit5 = model_rows[model_rows["metric"] == "hit@5"]
                recall5 = model_rows[model_rows["metric"] == "recall@5"]
                precision5 = model_rows[model_rows["metric"] == "precision@5"]
                mean_rank = model_rows[model_rows["metric"] == "mean_best_rank"]
                parts = [f"- `{model_label}`"]
                if not hit5.empty:
                    row = hit5.iloc[0]
                    parts.append(f"Hit@5 `{row['original']:.4f} -> {row['augmented']:.4f}`")
                if not recall5.empty:
                    row = recall5.iloc[0]
                    parts.append(f"Recall@5 `{row['original']:.4f} -> {row['augmented']:.4f}`")
                if not precision5.empty:
                    row = precision5.iloc[0]
                    parts.append(f"Precision@5 `{row['original']:.4f} -> {row['augmented']:.4f}`")
                if not mean_rank.empty:
                    row = mean_rank.iloc[0]
                    parts.append(f"Mean Best Rank `{row['original']:.2f} -> {row['augmented']:.2f}`")
                md_lines.append(", ".join(parts))
            md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    payload = {
        "script": str(Path(__file__).resolve()),
        "modeling_root": str(args.modeling_root),
        "out_root": str(out_root),
        "wide_csv": str(wide_path),
        "long_csv": str(long_path),
        "markdown": str(md_path),
        "row_count": int(len(wide_df)),
        "compare_row_count": int(len(long_df)),
    }
    write_json(json_path, payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
