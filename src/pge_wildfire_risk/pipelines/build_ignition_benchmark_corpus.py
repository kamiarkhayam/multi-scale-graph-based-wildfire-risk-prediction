"""Build the ignition daily-anchor benchmark corpus described in the paper.

This mirrors the failure corpus builder but swaps in ignition-specific labels:

- ``prepare`` builds shared assets and the ignition anchor plan
- ``run-shard`` and ``run-many`` materialize anchor-level graph snapshots
- ``materialize-views`` converts the shard outputs into per-horizon Stage A views
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from repo_paths import artifacts_root, data_root, repo_root, scratch_root

from graph_builder_temporal_benchmark_ignition_v1 import (
    DEFAULT_HORIZONS,
    PGEGraphBuilderTemporalBenchmarkIgnitionV1,
    bootstrap_shared_dir,
    ensure_dir,
    load_json,
    materialize_shared_assets_temporal_benchmark_ignition_v1,
    write_json,
    write_jsonl,
)


REPO_ROOT = repo_root()
SCRATCH_ROOT = Path(os.environ.get("PGE_SCRATCH_ROOT", str(scratch_root())))
DATA_DIR = Path(os.environ.get("PGE_DATA_DIR", str(data_root())))
DATA_PROCESSING_ROOT = Path(os.environ.get("PGE_DATA_PROCESSING_ROOT", str(artifacts_root())))
FEATURE_ROOT = Path(os.environ.get("PGE_FEATURE_ROOT", str(artifacts_root() / "feature_store")))
OUTPUT_ROOT = Path(
    os.environ.get(
        "PGE_IGNITION_DAILY_OUTPUT_ROOT",
        os.environ.get(
            "PGE_V5_DAILY_OUTPUT_ROOT",
            str(artifacts_root() / "graph_corpora" / "ignition_benchmark"),
        ),
    )
)
SHARED_DIR = OUTPUT_ROOT / "shared"
SHARDS_ROOT = OUTPUT_ROOT / "shards"
LOGS_DIR = OUTPUT_ROOT / "logs"
VIEWS_DIR = OUTPUT_ROOT / "views"
PLAN_PATH = OUTPUT_ROOT / "anchor_plan.json"
DEFAULT_SHARD_SIZE = int(os.environ.get("PGE_V5_DAILY_SHARD_SIZE", "32"))

DEFAULT_COARSE_DIRS = {
    "k010": Path(
        os.environ.get(
            "PGE_COARSE_DIR_K010",
            str(artifacts_root() / "coarse_datasets" / "coarse_line_etl_k010"),
        )
    ),
    "k050": Path(
        os.environ.get(
            "PGE_COARSE_DIR_K050",
            str(artifacts_root() / "coarse_datasets" / "coarse_line_etl_k050"),
        )
    ),
    "k150": Path(
        os.environ.get(
            "PGE_COARSE_DIR_K150",
            str(artifacts_root() / "coarse_datasets" / "coarse_line_etl_k150"),
        )
    ),
}


def ensure_layout() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    SHARDS_ROOT.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    VIEWS_DIR.mkdir(parents=True, exist_ok=True)


def parse_horizons(spec: str | None) -> list[int]:
    if not spec:
        return list(DEFAULT_HORIZONS)
    values = [int(chunk.strip()) for chunk in spec.split(",") if chunk.strip()]
    if not values:
        return list(DEFAULT_HORIZONS)
    return sorted({int(v) for v in values})


def load_node_to_part_maps(coarse_dirs: dict[str, Path]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for k_tag, coarse_dir in coarse_dirs.items():
        node_to_part_path = coarse_dir / "node_to_part.npy"
        if not node_to_part_path.exists():
            raise FileNotFoundError(f"Missing node_to_part.npy for {k_tag}: {node_to_part_path}")
        result[k_tag] = np.load(node_to_part_path)
    return result


def make_builder(output_dir: Path, max_events: int | None = None) -> PGEGraphBuilderTemporalBenchmarkIgnitionV1:
    builder = PGEGraphBuilderTemporalBenchmarkIgnitionV1(
        data_dir=str(DATA_DIR),
        output_dir=str(output_dir),
        max_events=max_events,
        feature_root=str(FEATURE_ROOT),
    )
    builder.shared_assets_dir = SHARED_DIR
    return builder


def hydrate_builder(builder: PGEGraphBuilderTemporalBenchmarkIgnitionV1) -> None:
    """Load shared graph state and rebuild the ignition target event table."""
    loaded_runtime = builder.load_shared_runtime_state()
    builder.load_data()
    if not loaded_runtime:
        builder.preprocess_structures()
        builder.aggregate_insulator_features()
        builder.process_span_features()
        builder.build_edge_index_and_features()
        builder.prepare_node_features()
    # Always rebuild the target event table from raw data so ignition labels do
    # not inherit failure rows from a bootstrapped shared runtime state.
    builder.process_failure_events()


def build_anchor_plan(anchor_dates: list[pd.Timestamp], shard_size: int, horizons: list[int]) -> dict:
    shard_size = max(1, int(shard_size))
    total = int(len(anchor_dates))
    shards = []
    anchor_dates_text = [str(pd.Timestamp(d).date()) for d in anchor_dates]

    for shard_id, start in enumerate(range(0, total, shard_size)):
        stop = min(start + shard_size, total)
        shard_dates = anchor_dates_text[start:stop]
        shards.append(
            {
                "shard_id": int(shard_id),
                "anchor_start": int(start),
                "anchor_stop": int(stop),
                "anchor_count": int(stop - start),
                "first_anchor_date": shard_dates[0] if shard_dates else None,
                "last_anchor_date": shard_dates[-1] if shard_dates else None,
            }
        )

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "repo_root": str(REPO_ROOT),
        "scratch_root": str(SCRATCH_ROOT),
        "data_dir": str(DATA_DIR),
        "data_processing_root": str(DATA_PROCESSING_ROOT),
        "feature_root": str(FEATURE_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "shared_dir": str(SHARED_DIR),
        "shards_root": str(SHARDS_ROOT),
        "logs_dir": str(LOGS_DIR),
        "views_dir": str(VIEWS_DIR),
        "shard_size": int(shard_size),
        "shard_count": int(len(shards)),
        "anchor_count": int(total),
        "horizons": list(horizons),
        "coarse_dirs": {k: str(v) for k, v in DEFAULT_COARSE_DIRS.items()},
        "anchor_dates": anchor_dates_text,
        "shards": shards,
    }


def write_plan(plan: dict, plan_path: Path) -> None:
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)


def get_shard_record(plan: dict, shard_id: int) -> dict:
    for shard in plan.get("shards", []):
        if int(shard["shard_id"]) == int(shard_id):
            return shard
    raise KeyError(f"Shard id {shard_id} not found in plan {PLAN_PATH}")


def parse_shard_spec(spec: str, shard_count: int) -> list[int]:
    if spec.strip().lower() in {"all", "*"}:
        return list(range(shard_count))
    shard_ids: set[int] = set()
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_s, end_s = chunk.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if end < start:
                raise ValueError(f"Invalid shard range: {chunk}")
            shard_ids.update(range(start, end + 1))
        else:
            shard_ids.add(int(chunk))
    bad = sorted(s for s in shard_ids if s < 0 or s >= shard_count)
    if bad:
        raise ValueError(f"Shard ids out of range 0..{shard_count - 1}: {bad}")
    return sorted(shard_ids)


def cmd_prepare(args) -> int:
    ensure_layout()
    horizons = parse_horizons(args.horizons)
    builder = make_builder(output_dir=SHARED_DIR, max_events=args.max_events)

    if args.bootstrap_shared_from:
        copied = bootstrap_shared_dir(args.bootstrap_shared_from, SHARED_DIR)
        print(f"[IGD][PREP] bootstrapped shared assets from {args.bootstrap_shared_from} | copied={len(copied)}")
        if not builder.load_shared_runtime_state():
            raise FileNotFoundError(f"Bootstrapped shared dir missing shared_runtime_state.pkl: {SHARED_DIR}")
    elif args.reuse_shared:
        if not builder.load_shared_runtime_state():
            raise FileNotFoundError(f"No shared runtime state found in {SHARED_DIR}; run prepare first.")
        print(f"[IGD][PREP] reusing shared assets in {SHARED_DIR}")
    else:
        builder.prepare_shared_assets(SHARED_DIR)

    hydrate_builder(builder)

    # The matched ignition catalog is the event-level inventory that later
    # horizon views and regional screening datasets are built from.
    matched_catalog = builder.build_matched_ignition_catalog()
    matched_catalog.to_csv(SHARED_DIR / "matched_ignition_catalog.csv.gz", index=False)

    anchors = builder.build_anchor_dates(
        cadence_days=args.cadence_days,
        start_date=args.start_date,
        end_date=args.end_date,
        max_anchors=args.max_anchors,
    )

    config = {
        "script": str(Path(__file__).resolve()),
        "builder_version": "graph_builder_temporal_benchmark_ignition_v1",
        "cadence_days": int(args.cadence_days),
        "start_date": args.start_date,
        "end_date": args.end_date,
        "max_anchors": args.max_anchors,
        "horizons": horizons,
        "matched_ignition_count": int(len(matched_catalog)),
        "anchor_count": int(len(anchors)),
        "anchor_start_date": str(anchors[0].date()),
        "anchor_end_date": str(anchors[-1].date()),
        "coarse_dirs": {k: str(v) for k, v in DEFAULT_COARSE_DIRS.items()},
    }
    write_json(SHARED_DIR / "daily_anchor_config.json", config)

    plan = build_anchor_plan(anchors, args.shard_size, horizons)
    write_plan(plan, args.plan)

    print(
        f"[IGD][PREP] matched_ignitions={len(matched_catalog)} | "
        f"anchors={plan['anchor_count']} | shard_count={plan['shard_count']} | horizons={horizons}"
    )
    print(f"[IGD][PREP] plan={args.plan}")
    return 0


def run_one_shard(shard_id: int, plan: dict) -> dict:
    shard = get_shard_record(plan, shard_id)
    shard_dir = SHARDS_ROOT / f"shard_{shard_id:04d}"
    copied = materialize_shared_assets_temporal_benchmark_ignition_v1(SHARED_DIR, shard_dir)
    if copied:
        print(f"[IGD][SHARD {shard_id:04d}] copied shared assets: {copied}")

    builder = make_builder(output_dir=shard_dir)
    hydrate_builder(builder)

    matched_catalog = pd.read_csv(shard_dir / "matched_ignition_catalog.csv.gz", parse_dates=["event_ts", "event_date"])
    coarse_dirs = {k: Path(v) for k, v in plan["coarse_dirs"].items()}
    node_to_part_by_k = load_node_to_part_maps(coarse_dirs)
    horizons = [int(h) for h in plan["horizons"]]
    anchor_dates = [pd.Timestamp(d).normalize() for d in plan["anchor_dates"][int(shard["anchor_start"]): int(shard["anchor_stop"])]]

    manifest = builder.build_daily_anchor_graphs(
        anchor_dates=anchor_dates,
        matched_catalog=matched_catalog,
        horizons=horizons,
        node_to_part_by_k=node_to_part_by_k,
        existing_output_dir=shard_dir,
    )
    print(
        f"[IGD][SHARD {shard_id:04d}] complete | built_anchors={manifest['built_anchor_count']} "
        f"| skipped={manifest['skipped_anchor_count']} | output_dir={shard_dir}"
    )
    return manifest


def run_one_shard_subprocess(shard_id: int, plan_path: Path) -> tuple[int, int, str]:
    log_path = LOGS_DIR / f"shard_{shard_id:04d}.log"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run-shard",
        "--shard-id",
        str(shard_id),
        "--plan",
        str(plan_path),
    ]
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== shard {shard_id:04d} started {datetime.now().isoformat(timespec='seconds')} ===\n")
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
        log.write(
            f"=== shard {shard_id:04d} finished rc={result.returncode} "
            f"{datetime.now().isoformat(timespec='seconds')} ===\n"
        )
    return shard_id, int(result.returncode), str(log_path)


def cmd_run_shard(args) -> int:
    ensure_layout()
    plan = load_json(args.plan)
    shard_count = int(plan["shard_count"])
    if int(args.shard_id) < 0 or int(args.shard_id) >= shard_count:
        print(
            f"[IGD][SHARD {int(args.shard_id):04d}] outside plan shard range "
            f"0..{shard_count - 1}; skipping cleanly"
        )
        return 0
    run_one_shard(args.shard_id, plan)
    return 0


def cmd_run_many(args) -> int:
    ensure_layout()
    plan = load_json(args.plan)
    shard_ids = parse_shard_spec(args.shards, int(plan["shard_count"]))
    print(f"[IGD][RUN_MANY] shards={shard_ids} | workers={args.workers}")

    failures: list[tuple[int, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futures = [ex.submit(run_one_shard_subprocess, shard_id, Path(args.plan)) for shard_id in shard_ids]
        for fut in as_completed(futures):
            shard_id, returncode, log_path = fut.result()
            if returncode == 0:
                print(f"[IGD][RUN_MANY] shard {shard_id:04d} completed | log={log_path}")
            else:
                print(f"[IGD][RUN_MANY] shard {shard_id:04d} failed rc={returncode} | log={log_path}")
                failures.append((shard_id, log_path))

    if failures:
        print(f"[IGD][RUN_MANY] failures={failures}")
        return 1
    print("[IGD][RUN_MANY] all shards completed")
    return 0


def cmd_materialize_views(args) -> int:
    ensure_layout()
    plan = load_json(args.plan)
    horizons = [int(h) for h in plan["horizons"]]

    anchor_rows: list[dict] = []
    for shard in plan["shards"]:
        shard_dir = SHARDS_ROOT / f"shard_{int(shard['shard_id']):04d}"
        index_path = shard_dir / "anchor_index.jsonl"
        if not index_path.exists():
            continue
        with open(index_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    anchor_rows.append(json.loads(line))

    if not anchor_rows:
        raise RuntimeError("No anchor_index.jsonl files found; build some shards first.")

    master_index = OUTPUT_ROOT / "anchor_index_all.jsonl"
    anchor_rows = sorted(anchor_rows, key=lambda row: row["anchor_date"])
    write_jsonl(master_index, anchor_rows)

    # Collapse shard-local indices into the simple horizon/K views that the
    # public Stage A materializer reads later on.
    for horizon in horizons:
        h_tag = f"h{int(horizon):02d}d"
        for k_tag in ("k010", "k050", "k150"):
            view_rows = []
            for row in anchor_rows:
                if not bool(row.get(f"{h_tag}_available", False)):
                    continue
                view_rows.append(
                    {
                        "anchor_date": row["anchor_date"],
                        "graph_file": row["graph_file"],
                        "label_file": row["label_file"],
                        "meta_file": row["meta_file"],
                        "num_nodes": int(row["num_nodes"]),
                        "num_features": int(row["num_features"]),
                        "positive_node_count": int(row.get(f"{h_tag}_positive_node_count", 0)),
                        "positive_part_count": int(row.get(f"{h_tag}_positive_parts_{k_tag}", 0)),
                        "event_count": int(row.get(f"{h_tag}_event_count", 0)),
                    }
                )
            view_dir = ensure_dir(VIEWS_DIR / f"horizon_{int(horizon):02d}d" / f"coarse_{k_tag}")
            write_jsonl(view_dir / "index.jsonl", view_rows)
            write_json(
                view_dir / "view_manifest.json",
                {
                    "script": str(Path(__file__).resolve()),
                    "horizon_days": int(horizon),
                    "coarse_key": k_tag,
                    "record_count": int(len(view_rows)),
                    "master_index": str(master_index),
                },
            )

    write_json(
        OUTPUT_ROOT / "views_manifest.json",
        {
            "script": str(Path(__file__).resolve()),
            "master_index": str(master_index),
            "anchor_count": int(len(anchor_rows)),
            "horizons": horizons,
            "views_root": str(VIEWS_DIR),
        },
    )
    print(f"[IGD][VIEWS] materialized master_index={master_index} | anchors={len(anchor_rows)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ignition daily-anchor temporal benchmark builder")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--plan", type=Path, default=PLAN_PATH)
    prepare.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    prepare.add_argument("--cadence-days", type=int, default=1)
    prepare.add_argument("--start-date", type=str, default=None)
    prepare.add_argument("--end-date", type=str, default=None)
    prepare.add_argument("--max-anchors", type=int, default=None)
    prepare.add_argument("--max-events", type=int, default=None)
    prepare.add_argument("--horizons", type=str, default="1,3,7,14,30")
    prepare.add_argument("--reuse-shared", action="store_true")
    prepare.add_argument("--bootstrap-shared-from", type=Path, default=None)
    prepare.set_defaults(func=cmd_prepare)

    run_shard = subparsers.add_parser("run-shard")
    run_shard.add_argument("--plan", type=Path, default=PLAN_PATH)
    run_shard.add_argument("--shard-id", type=int, required=True)
    run_shard.set_defaults(func=cmd_run_shard)

    run_many = subparsers.add_parser("run-many")
    run_many.add_argument("--plan", type=Path, default=PLAN_PATH)
    run_many.add_argument("--shards", type=str, required=True)
    run_many.add_argument("--workers", type=int, default=2)
    run_many.set_defaults(func=cmd_run_many)

    views = subparsers.add_parser("materialize-views")
    views.add_argument("--plan", type=Path, default=PLAN_PATH)
    views.set_defaults(func=cmd_materialize_views)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
