"""Summarize the ignition hourly-augmentation comparison reported in the paper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ignition_hourly_paths import (
    DEFAULT_IGNITION_PUBLICATION_HOURLY_BASE_ROOT,
    default_ignition_publication_hourly_pipeline_layout,
    ensure_dir,
)


KEY_COLS = ["pipeline_kind", "horizon_days"]

COMPARE_METRICS = [
    "stage_a_hit@1",
    "stage_a_hit@5",
    "stage_a_hit@10",
    "stage_a_recall@5",
    "stage_a_precision@5",
    "stage_a_mean_best_rank",
    "stage_b_hit@1",
    "stage_b_hit@5",
    "stage_b_hit@10",
    "stage_b_recall@5",
    "stage_b_precision@5",
    "stage_b_mean_best_rank",
    "stage_b_stage_a_survival_rate",
]
LOWER_IS_BETTER = {"stage_a_mean_best_rank", "stage_b_mean_best_rank"}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare original vs hourly-augmented ignition publication pipeline outputs."
    )
    parser.add_argument("--modeling-root", type=Path, default=DEFAULT_IGNITION_PUBLICATION_HOURLY_BASE_ROOT)
    parser.add_argument("--tag", required=True, help="Output tag for the compare summary.")
    parser.add_argument("--original-tag", default=None, help="Eval tag for the original pipeline variant.")
    parser.add_argument("--augmented-tag", default=None, help="Eval tag for the augmented pipeline variant.")
    parser.add_argument("--eval-stage-name", default="eval_publication_pipeline")
    return parser


def _load_eval_csv(modeling_root: Path, eval_stage_name: str, tag: str) -> pd.DataFrame:
    path = Path(modeling_root) / "evals" / str(eval_stage_name) / str(tag) / "publication_pipeline_summary.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    frame["pipeline_kind"] = frame["pipeline_kind"].astype(str)
    frame["horizon_days"] = frame["horizon_days"].astype(int)
    return frame


def _winner(metric: str, delta: float) -> str:
    if pd.isna(delta):
        return "unknown"
    if metric in LOWER_IS_BETTER:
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
    layout = default_ignition_publication_hourly_pipeline_layout(args.modeling_root)
    ensure_dir(layout.summaries_root)
    original_tag = str(args.original_tag or f"{args.tag}__original")
    augmented_tag = str(args.augmented_tag or f"{args.tag}__augmented")

    original_df = _load_eval_csv(layout.modeling_root, args.eval_stage_name, original_tag)
    augmented_df = _load_eval_csv(layout.modeling_root, args.eval_stage_name, augmented_tag)

    merged = original_df.merge(
        augmented_df,
        on=KEY_COLS,
        suffixes=("_original", "_augmented"),
        how="inner",
        validate="one_to_one",
    )

    long_rows: list[dict] = []
    for _, row in merged.iterrows():
        base = {key: row[key] for key in KEY_COLS}
        for metric in COMPARE_METRICS:
            original_value = float(row[f"{metric}_original"])
            augmented_value = float(row[f"{metric}_augmented"])
            delta = float(augmented_value - original_value)
            long_rows.append(
                {
                    **base,
                    "metric": metric,
                    "original": original_value,
                    "augmented": augmented_value,
                    "delta_augmented_minus_original": delta,
                    "winner": _winner(metric, delta),
                }
            )

    long_df = pd.DataFrame(long_rows)
    wide_df = merged.copy()
    for metric in COMPARE_METRICS:
        wide_df[f"{metric}_delta_augmented_minus_original"] = (
            wide_df[f"{metric}_augmented"] - wide_df[f"{metric}_original"]
        )
        wide_df[f"{metric}_winner"] = wide_df[f"{metric}_delta_augmented_minus_original"].apply(
            lambda delta, metric_name=metric: _winner(metric_name, float(delta))
        )

    summary_root = layout.summaries_root / str(args.tag)
    ensure_dir(summary_root)
    long_path = summary_root / "ignition_publication_hourly_pipeline_compare_long.csv"
    wide_path = summary_root / "ignition_publication_hourly_pipeline_compare_wide.csv"
    md_path = summary_root / "ignition_publication_hourly_pipeline_compare_summary.md"
    json_path = summary_root / "ignition_publication_hourly_pipeline_compare_summary.json"
    long_df.to_csv(long_path, index=False)
    wide_df.to_csv(wide_path, index=False)

    md_lines = [
        "# Ignition Publication Hourly Pipeline Compare",
        "",
        "- Comparison: original frozen ignition publication pipeline vs hourly-augmented Stage A pipeline",
        "- Stage A metrics: `hit@1`, `hit@5`, `hit@10`, `recall@5`, `precision@5`, `mean_best_rank`",
        "- Stage B metrics: same family plus `stage_a_survival_rate`",
        "",
    ]
    for pipeline_kind in sorted(long_df["pipeline_kind"].unique().tolist()):
        subset = long_df[long_df["pipeline_kind"] == pipeline_kind]
        md_lines.append(f"## {pipeline_kind.title()} pipeline")
        md_lines.append("")
        for horizon in sorted(subset["horizon_days"].unique().tolist(), reverse=True):
            md_lines.append(f"### Horizon {int(horizon)}d")
            md_lines.append("")
            horizon_df = subset[subset["horizon_days"] == horizon]
            for metric in COMPARE_METRICS:
                row = horizon_df[horizon_df["metric"] == metric].iloc[0]
                md_lines.append(
                    "- `{metric}`: original `{orig}`, augmented `{aug}`, delta `{delta}`, winner `{winner}`".format(
                        metric=metric,
                        orig=row["original"],
                        aug=row["augmented"],
                        delta=row["delta_augmented_minus_original"],
                        winner=row["winner"],
                    )
                )
            md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    payload = {
        "script": str(Path(__file__).resolve()),
        "modeling_root": str(layout.modeling_root),
        "tag": str(args.tag),
        "original_tag": original_tag,
        "augmented_tag": augmented_tag,
        "long_csv": str(long_path),
        "wide_csv": str(wide_path),
        "markdown": str(md_path),
        "rows": int(len(long_df)),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
