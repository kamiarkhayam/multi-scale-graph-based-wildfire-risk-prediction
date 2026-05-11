"""Build the feature-engineered failure baseline datasets reported in the paper."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from build_failure_feature_profile_datasets import build_one_dataset
from failure_feature_profiles import profile_names_csv
from failure_feature_engineering_paths import (
    DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_DAILY_ROOT,
    DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_HORIZONS,
    DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_K_VALUES,
    DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_ROOT,
    DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_SIDECAR_ROOT,
    DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_SOURCE_ROOT,
    default_failure_publication_feature_engineered_pipeline_layout,
    ensure_dir,
    variant_stagea_root,
)
from regional_benchmark_utils import coarse_key, horizon_dirname, write_json
from workspace_utils import link_or_copy, remove_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build original/feature-engineered Stage A dataset roots for the failure publication pipeline."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_SOURCE_ROOT / "coarse_datasets",
    )
    parser.add_argument("--daily-root", type=Path, default=DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_DAILY_ROOT)
    parser.add_argument(
        "--sidecar-root",
        type=Path,
        default=DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_SIDECAR_ROOT,
    )
    parser.add_argument("--modeling-root", type=Path, default=DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_ROOT)
    parser.add_argument("--feature-profile", default="speed_gust", help=f"One of: {profile_names_csv()}")
    parser.add_argument(
        "--horizons",
        default=",".join(str(value) for value in DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_HORIZONS),
    )
    parser.add_argument(
        "--k-values",
        default=",".join(str(value) for value in DEFAULT_FAILURE_PUBLICATION_FEATURE_ENGINEERED_K_VALUES),
    )
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--link-mode", choices=("auto", "symlink", "hardlink", "copy"), default="auto")
    return parser


def _parse_csv_or_pipe_ints(text: str) -> list[int]:
    return [int(chunk.strip()) for chunk in re.split(r"[\s,|:;]+", str(text)) if chunk.strip()]


def _replace_target(target: Path, *, overwrite: bool) -> None:
    if overwrite and (target.exists() or target.is_symlink()):
        remove_path(target)


def _link_dataset(src: Path, dst: Path, *, link_mode: str, overwrite: bool) -> str:
    _replace_target(dst, overwrite=overwrite)
    return link_or_copy(src, dst, mode=link_mode, overwrite=overwrite)


def _link_aux_file(src: Path, dst: Path, *, link_mode: str, overwrite: bool) -> str:
    if not src.exists():
        return "missing"
    _replace_target(dst, overwrite=overwrite)
    return link_or_copy(src, dst, mode=link_mode, overwrite=overwrite)


def main() -> None:
    args = build_arg_parser().parse_args()
    layout = default_failure_publication_feature_engineered_pipeline_layout(args.modeling_root)
    ensure_dir(layout.modeling_root)
    ensure_dir(layout.compare_workspace_root)
    ensure_dir(layout.stagea_original_root)
    ensure_dir(layout.stagea_augmented_root)

    rows = []
    for horizon_days in _parse_csv_or_pipe_ints(args.horizons):
        for k_value in _parse_csv_or_pipe_ints(args.k_values):
            source_dir = Path(args.source_root) / horizon_dirname(horizon_days) / f"coarse_{coarse_key(k_value)}"
            compare_root = layout.compare_workspace_root / horizon_dirname(horizon_days) / f"coarse_{coarse_key(k_value)}"
            summary = build_one_dataset(
                source_dir=source_dir,
                daily_root=args.daily_root.resolve(),
                sidecar_root=args.sidecar_root.resolve(),
                compare_root=compare_root,
                feature_profile=str(args.feature_profile),
                max_events=int(args.max_events),
                overwrite=bool(args.overwrite),
                link_mode=str(args.link_mode),
            )
            original_src = compare_root / "original_matched"
            augmented_src = compare_root / "augmented_matched"
            source_node_to_part = source_dir / "node_to_part.npy"
            _link_aux_file(
                source_node_to_part,
                original_src / "node_to_part.npy",
                link_mode=str(args.link_mode),
                overwrite=bool(args.overwrite),
            )
            _link_aux_file(
                source_node_to_part,
                augmented_src / "node_to_part.npy",
                link_mode=str(args.link_mode),
                overwrite=bool(args.overwrite),
            )
            original_dst = (
                variant_stagea_root(layout, "original")
                / "coarse_datasets"
                / horizon_dirname(horizon_days)
                / f"coarse_{coarse_key(k_value)}"
            )
            augmented_dst = (
                variant_stagea_root(layout, "augmented")
                / "coarse_datasets"
                / horizon_dirname(horizon_days)
                / f"coarse_{coarse_key(k_value)}"
            )
            original_action = _link_dataset(
                original_src,
                original_dst,
                link_mode=str(args.link_mode),
                overwrite=bool(args.overwrite),
            )
            augmented_action = _link_dataset(
                augmented_src,
                augmented_dst,
                link_mode=str(args.link_mode),
                overwrite=bool(args.overwrite),
            )

            original_manifest = json.loads((original_src / "dataset_manifest.json").read_text(encoding="utf-8"))
            augmented_manifest = json.loads((augmented_src / "dataset_manifest.json").read_text(encoding="utf-8"))
            original_events = list((original_src / "events").glob("graph_*.pt"))
            augmented_events = list((augmented_src / "events").glob("graph_*.pt"))
            if not original_events or not augmented_events:
                raise RuntimeError(
                    f"Expected non-empty original/augmented events for horizon={horizon_days}, k={k_value}"
                )

            rows.append(
                {
                    "horizon_days": int(horizon_days),
                    "k_value": int(k_value),
                    "matched_event_count": int(summary["matched_event_count"]),
                    "train_count": int(summary["train_count"]),
                    "val_count": int(summary["val_count"]),
                    "test_count": int(summary["test_count"]),
                    "feature_profile": str(args.feature_profile),
                    "original_dataset_dir": str(original_dst),
                    "augmented_dataset_dir": str(augmented_dst),
                    "original_link_action": original_action,
                    "augmented_link_action": augmented_action,
                    "original_num_features": int(original_manifest["num_features"]),
                    "augmented_num_features": int(augmented_manifest["num_features"]),
                }
            )

    root_summary = {
        "script": str(Path(__file__).resolve()),
        "modeling_root": str(layout.modeling_root),
        "source_root": str(Path(args.source_root).resolve()),
        "daily_root": str(Path(args.daily_root).resolve()),
        "sidecar_root": str(Path(args.sidecar_root).resolve()),
        "feature_profile": str(args.feature_profile),
        "compare_workspace_root": str(layout.compare_workspace_root),
        "stagea_original_root": str(layout.stagea_original_root),
        "stagea_augmented_root": str(layout.stagea_augmented_root),
        "rows": rows,
    }
    write_json(layout.modeling_root / "dataset_build_summary.json", root_summary)
    pd.DataFrame(rows).to_csv(layout.modeling_root / "dataset_build_summary.csv", index=False)
    print(json.dumps(root_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
