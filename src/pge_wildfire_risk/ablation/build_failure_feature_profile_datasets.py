"""Build compact failure feature-profile datasets for the reported ablation study."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from repo_paths import artifacts_root, scratch_root
from regional_benchmark_utils import coarse_key, ensure_dir, horizon_dirname, load_json, load_jsonl, write_json, write_jsonl
from workspace_utils import link_or_copy

from failure_feature_profiles import TEMPORAL_ALL_FEATURE_NAMES, feature_names_for_profile, select_profile_columns

ARTIFACTS_ROOT = artifacts_root()
SCRATCH_ROOT = Path(os.environ.get("PGE_SCRATCH_ROOT", str(scratch_root())))

DEFAULT_SOURCE_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_FEATURE_PROFILE_SOURCE_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_regional" / "coarse_datasets"),
    )
)
DEFAULT_DAILY_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_FEATURE_PROFILE_DAILY_ROOT",
        str(ARTIFACTS_ROOT / "graph_corpora" / "failure_benchmark"),
    )
)
DEFAULT_SIDECAR_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_FEATURE_PROFILE_SIDECAR_ROOT",
        str(ARTIFACTS_ROOT / "feature_store" / "hourly_failure_sidecars"),
    )
)
DEFAULT_OUT_ROOT = Path(
    os.environ.get(
        "PGE_FAILURE_FEATURE_PROFILE_OUT_ROOT",
        str(ARTIFACTS_ROOT / "workspaces" / "failure_feature_profiles" / "coarse_datasets"),
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build additive temporal hourly feature-profile compare datasets."
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--daily-root", type=Path, default=DEFAULT_DAILY_ROOT)
    parser.add_argument("--sidecar-root", type=Path, default=DEFAULT_SIDECAR_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--feature-profile", required=True)
    parser.add_argument("--horizons", default="1,3,7,14,30")
    parser.add_argument("--k-values", default="10,50,150")
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--link-mode", choices=("auto", "symlink", "hardlink", "copy"), default="auto")
    return parser.parse_args()


def parse_int_csv(text: str) -> list[int]:
    return [int(chunk.strip()) for chunk in str(text).split(",") if chunk.strip()]


def _remove_existing(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    for child in path.iterdir():
        _remove_existing(child)
    path.rmdir()


def _sidecar_path(sidecar_root: Path, daily_root: Path, graph_file: str) -> Path:
    graph_path = Path(graph_file)
    try:
        relpath = graph_path.relative_to(daily_root)
        return sidecar_root / relpath
    except Exception:
        parts = list(graph_path.parts)
        marker = daily_root.name
        if marker in parts:
            marker_idx = parts.index(marker)
            relpath = Path(*parts[marker_idx + 1 :])
            return sidecar_root / relpath
        raise


def _subset_positions(rows: list[dict[str, Any]], daily_root: Path, sidecar_root: Path, max_events: int) -> list[int]:
    kept = []
    for pos, row in enumerate(rows):
        if _sidecar_path(sidecar_root, daily_root, row["graph_file"]).exists():
            kept.append(pos)
    if max_events > 0 and len(kept) > max_events:
        pick_idx = np.linspace(0, len(kept) - 1, num=max_events, dtype=int)
        kept = [kept[idx] for idx in pick_idx]
    return kept


def _remap_split_indices(split_manifest: dict[str, Any], kept_positions: list[int]) -> dict[str, Any]:
    pos_to_new = {old_pos: new_pos for new_pos, old_pos in enumerate(kept_positions)}
    remapped = dict(split_manifest)
    for key in ("train_indices", "val_indices", "test_indices"):
        old_rows = split_manifest.get(key, [])
        remapped[key] = [pos_to_new[idx] for idx in old_rows if idx in pos_to_new]
    for key in ("train_anchor_dates", "val_anchor_dates", "test_anchor_dates"):
        if key in remapped:
            source_indices_key = key.replace("_anchor_dates", "_indices")
            old_rows = split_manifest.get(source_indices_key, [])
            old_dates = split_manifest.get(key, [])
            remapped[key] = [date for idx, date in zip(old_rows, old_dates) if idx in pos_to_new]
    remapped["train_size"] = int(len(remapped.get("train_indices", [])))
    remapped["val_size"] = int(len(remapped.get("val_indices", [])))
    remapped["test_size"] = int(len(remapped.get("test_indices", [])))
    return remapped


def _maybe_update_manifest_features(
    dataset_manifest: dict[str, Any],
    source_graph: Any,
    *,
    augmented: bool,
    feature_profile: str,
) -> dict[str, Any]:
    updated = dict(dataset_manifest)
    profile_feature_names = feature_names_for_profile(feature_profile, temporal=True)
    if augmented:
        updated["feature_profile"] = feature_profile
        updated["added_feature_names"] = list(profile_feature_names)
        updated["all_hourly_feature_names"] = list(TEMPORAL_ALL_FEATURE_NAMES)
        updated["num_features"] = int(source_graph.x.shape[1]) + len(profile_feature_names)
    else:
        updated["num_features"] = int(source_graph.x.shape[1])
    if isinstance(updated.get("feature_names"), list) and augmented:
        updated["feature_names"] = list(updated["feature_names"]) + list(profile_feature_names)
    return updated


def build_one_dataset(
    *,
    source_dir: Path,
    daily_root: Path,
    sidecar_root: Path,
    compare_root: Path,
    feature_profile: str,
    max_events: int,
    overwrite: bool,
    link_mode: str,
) -> dict[str, Any]:
    event_index = load_jsonl(source_dir / "event_index.jsonl")
    split_manifest = load_json(source_dir / "split_manifest.json")
    dataset_manifest = load_json(source_dir / "dataset_manifest.json")
    event_paths = sorted((source_dir / "events").glob("graph_*.pt"))
    if len(event_paths) != len(event_index):
        raise RuntimeError(f"Event path count mismatch in {source_dir}")

    kept_positions = _subset_positions(event_index, daily_root, sidecar_root, max_events)
    if not kept_positions:
        raise RuntimeError(f"No sidecar-covered events found for {source_dir}")

    original_root = compare_root / "original_matched"
    augmented_root = compare_root / "augmented_matched"
    if overwrite:
        for path in (original_root, augmented_root):
            if path.exists():
                _remove_existing(path)
    ensure_dir(original_root / "events")
    ensure_dir(augmented_root / "events")

    coarse_source_dir = Path(dataset_manifest["coarse_source_dir"])
    node_to_part = np.load(coarse_source_dir / "node_to_part.npy").astype(np.int64)

    subset_rows = [event_index[pos] for pos in kept_positions]
    remapped_split = _remap_split_indices(split_manifest, kept_positions)

    profile_feature_names = feature_names_for_profile(feature_profile, temporal=True)
    preview_rows = []
    first_graph = None
    for new_pos, old_pos in enumerate(kept_positions, start=1):
        row = event_index[old_pos]
        src_event_path = event_paths[old_pos]
        sidecar_path = _sidecar_path(sidecar_root, daily_root, row["graph_file"])
        event_name = src_event_path.name
        link_or_copy(src_event_path, original_root / "events" / event_name, mode=link_mode, overwrite=False)

        graph_data = torch.load(src_event_path, map_location="cpu", weights_only=False)
        if first_graph is None:
            first_graph = graph_data
        sidecar = np.load(sidecar_path, allow_pickle=True).item()
        intraday_full = np.asarray(sidecar["node_features_intraday"], dtype=np.float32)
        intraday_selected = select_profile_columns(intraday_full, feature_profile).astype(np.float32, copy=False)
        counts = np.bincount(node_to_part, minlength=int(graph_data.x.shape[0])).astype(np.float32)
        safe_counts = np.where(counts > 0, counts, 1.0)
        coarse_cols = []
        for col_idx in range(intraday_selected.shape[1]):
            coarse_cols.append(
                np.bincount(node_to_part, weights=intraday_selected[:, col_idx], minlength=int(graph_data.x.shape[0]))
                / safe_counts
            )
        coarse_intraday = np.stack(coarse_cols, axis=1).astype(np.float32, copy=False)
        aug_block = torch.from_numpy(coarse_intraday).to(dtype=graph_data.x.dtype)
        graph_data.x = torch.cat([graph_data.x, aug_block], dim=1)
        torch.save(graph_data, augmented_root / "events" / event_name)

        preview_rows.append(
            {
                "event_name": event_name,
                "event_id": int(row["event_id"]),
                "anchor_date": row["anchor_date"],
                "sidecar_path": str(sidecar_path),
            }
        )
        if new_pos % 200 == 0 or new_pos == len(kept_positions):
            print(
                f"[profile={feature_profile} {source_dir.name}] {new_pos}/{len(kept_positions)} {event_name}",
                flush=True,
            )

    if first_graph is None:
        raise RuntimeError(f"No graphs were processed for {source_dir}")

    original_manifest = dict(dataset_manifest)
    original_manifest["base_dataset_dir"] = str(source_dir)
    original_manifest["matched_event_count"] = int(len(kept_positions))
    original_manifest["compare_variant"] = "original_matched"
    original_manifest = _maybe_update_manifest_features(
        original_manifest,
        first_graph,
        augmented=False,
        feature_profile=feature_profile,
    )

    augmented_manifest = dict(dataset_manifest)
    augmented_manifest["base_dataset_dir"] = str(source_dir)
    augmented_manifest["matched_event_count"] = int(len(kept_positions))
    augmented_manifest["compare_variant"] = "augmented_matched"
    augmented_manifest = _maybe_update_manifest_features(
        augmented_manifest,
        first_graph,
        augmented=True,
        feature_profile=feature_profile,
    )

    for root, manifest in ((original_root, original_manifest), (augmented_root, augmented_manifest)):
        write_json(root / "dataset_manifest.json", manifest)
        write_json(root / "split_manifest.json", remapped_split)
        write_jsonl(root / "event_index.jsonl", subset_rows)
        write_json(
            root / "subset_manifest.json",
            {
                "base_dataset_dir": str(source_dir),
                "matched_event_count": int(len(kept_positions)),
                "rows_preview": preview_rows[:5],
                "feature_profile": feature_profile if root == augmented_root else "",
                "added_feature_names": list(profile_feature_names) if root == augmented_root else [],
                "all_hourly_feature_names": list(TEMPORAL_ALL_FEATURE_NAMES) if root == augmented_root else [],
            },
        )

    summary = {
        "source_dir": str(source_dir),
        "compare_root": str(compare_root),
        "matched_event_count": int(len(kept_positions)),
        "train_count": int(len(remapped_split["train_indices"])),
        "val_count": int(len(remapped_split["val_indices"])),
        "test_count": int(len(remapped_split["test_indices"])),
        "feature_profile": feature_profile,
        "added_feature_names": list(profile_feature_names),
    }
    write_json(compare_root / "build_summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    daily_root = args.daily_root.resolve()
    sidecar_root = args.sidecar_root.resolve()
    out_root = args.out_root.resolve()
    ensure_dir(out_root)

    rows = []
    for horizon_days in parse_int_csv(args.horizons):
        for k_value in parse_int_csv(args.k_values):
            source_dir = source_root / horizon_dirname(horizon_days) / f"coarse_{coarse_key(k_value)}"
            compare_root = out_root / horizon_dirname(horizon_days) / f"coarse_{coarse_key(k_value)}"
            summary = build_one_dataset(
                source_dir=source_dir,
                daily_root=daily_root,
                sidecar_root=sidecar_root,
                compare_root=compare_root,
                feature_profile=str(args.feature_profile),
                max_events=args.max_events,
                overwrite=args.overwrite,
                link_mode=args.link_mode,
            )
            rows.append({"horizon_days": int(horizon_days), "k_value": int(k_value), **summary})

    root_summary = {
        "created_at_utc": pd.Timestamp.utcnow().isoformat(),
        "source_root": str(source_root),
        "daily_root": str(daily_root),
        "sidecar_root": str(sidecar_root),
        "out_root": str(out_root),
        "feature_profile": str(args.feature_profile),
        "rows": rows,
    }
    write_json(out_root / "build_summary.json", root_summary)
    pd.DataFrame(rows).to_csv(out_root / "build_summary.csv", index=False)
    print(json.dumps(root_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
