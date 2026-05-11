"""Build the shared temporal event graph corpus used by both paper tasks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from repo_paths import artifacts_root, data_root, repo_root, scratch_root
from graph_builder_temporal_v4 import (
    PGEGraphBuilderTemporalV4,
    bootstrap_shared_dir,
    load_json,
    materialize_shared_assets_temporal_v4,
)


REPO_ROOT = repo_root()
SCRATCH_ROOT = Path(os.environ.get("PGE_SCRATCH_ROOT", str(scratch_root())))
DATA_DIR = Path(os.environ.get("PGE_DATA_DIR", str(data_root())))
DATA_PROCESSING_ROOT = Path(os.environ.get("PGE_DATA_PROCESSING_ROOT", str(artifacts_root())))
FEATURE_ROOT = Path(os.environ.get("PGE_FEATURE_ROOT", str(artifacts_root() / "feature_store")))
OUTPUT_ROOT = Path(
    os.environ.get(
        "PGE_V4_TEMPORAL_OUTPUT_ROOT",
        str(artifacts_root() / "graph_corpora" / "temporal"),
    )
)
SHARED_DIR = OUTPUT_ROOT / "shared"
SHARDS_ROOT = OUTPUT_ROOT / "shards"
LOGS_DIR = OUTPUT_ROOT / "logs"
PLAN_PATH = OUTPUT_ROOT / "shard_plan.json"
DEFAULT_SHARD_SIZE = int(os.environ.get("PGE_V4_TEMPORAL_SHARD_SIZE", "250"))


def ensure_layout() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    SHARDS_ROOT.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def make_builder(
    output_dir: Path,
    shard_id: int | None = None,
    event_start: int | None = None,
    event_stop: int | None = None,
    max_events: int | None = None,
    shared_assets_dir: Path | None = None,
) -> PGEGraphBuilderTemporalV4:
    builder = PGEGraphBuilderTemporalV4(
        data_dir=str(DATA_DIR),
        output_dir=str(output_dir),
        max_events=max_events,
        feature_root=str(FEATURE_ROOT),
        shard_id=shard_id,
        event_start=event_start,
        event_stop=event_stop,
    )
    builder.shared_assets_dir = shared_assets_dir
    return builder


def build_shard_plan(events_df, shard_size: int) -> dict:
    shard_size = max(1, int(shard_size))
    total = int(len(events_df))
    shards = []

    for shard_id, start in enumerate(range(0, total, shard_size)):
        stop = min(start + shard_size, total)
        shard_events = events_df.iloc[start:stop]
        shards.append(
            {
                "shard_id": int(shard_id),
                "event_start": int(start),
                "event_stop": int(stop),
                "event_count": int(stop - start),
                "first_timestamp": str(shard_events["__ts"].min()) if len(shard_events) else None,
                "last_timestamp": str(shard_events["__ts"].max()) if len(shard_events) else None,
                "source_row_min": int(shard_events["__row_idx"].min()) if len(shard_events) else None,
                "source_row_max": int(shard_events["__row_idx"].max()) if len(shard_events) else None,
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
        "shard_size": int(shard_size),
        "shard_count": int(len(shards)),
        "valid_event_count": total,
        "shards": shards,
    }


def write_shard_plan(plan: dict, plan_path: Path) -> None:
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)


def load_plan(plan_path: Path) -> dict:
    if not plan_path.exists():
        raise FileNotFoundError(
            f"Shard plan not found: {plan_path}. Run `prepare` first to create the plan."
        )
    return load_json(plan_path)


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


def run_one_shard(shard_id: int, plan: dict, max_events: int | None = None) -> int:
    shard = get_shard_record(plan, shard_id)
    shard_dir = SHARDS_ROOT / f"shard_{shard_id:04d}"
    copied = materialize_shared_assets_temporal_v4(SHARED_DIR, shard_dir)
    if copied:
        print(f"[V4T][SHARD {shard_id:04d}] copied shared assets: {copied}")

    builder = make_builder(
        output_dir=shard_dir,
        shard_id=shard_id,
        event_start=int(shard["event_start"]),
        event_stop=int(shard["event_stop"]),
        max_events=max_events,
        shared_assets_dir=SHARED_DIR,
    )
    count = builder.build_all()
    print(
        f"[V4T][SHARD {shard_id:04d}] complete | "
        f"graphs_available={count} output_dir={shard_dir}"
    )
    return count


def run_one_shard_subprocess(shard_id: int, plan_path: Path, max_events: int | None = None) -> tuple[int, int, str]:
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
    if max_events is not None:
        cmd.extend(["--max-events", str(max_events)])

    with open(log_path, "a", encoding="utf-8") as log:
        log.write(
            f"\n=== shard {shard_id:04d} started {datetime.now().isoformat(timespec='seconds')} ===\n"
        )
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
        log.write(
            f"=== shard {shard_id:04d} finished rc={result.returncode} "
            f"{datetime.now().isoformat(timespec='seconds')} ===\n"
        )
    return shard_id, int(result.returncode), str(log_path)


def cmd_prepare(args) -> int:
    ensure_layout()
    print(f"[V4T][PATHS] repo_root={REPO_ROOT}")
    print(f"[V4T][PATHS] data_dir={DATA_DIR}")
    print(f"[V4T][PATHS] data_processing_root={DATA_PROCESSING_ROOT}")
    print(f"[V4T][PATHS] feature_root={FEATURE_ROOT}")
    print(f"[V4T][PATHS] output_root={OUTPUT_ROOT}")

    builder = make_builder(output_dir=SHARED_DIR, shared_assets_dir=SHARED_DIR)

    if args.bootstrap_shared_from:
        copied = bootstrap_shared_dir(args.bootstrap_shared_from, SHARED_DIR)
        print(f"[V4T][PREP] bootstrapped shared assets from {args.bootstrap_shared_from} | copied={len(copied)}")
        if not builder.load_shared_runtime_state():
            raise FileNotFoundError(
                f"Bootstrapped shared dir does not contain shared_runtime_state.pkl: {SHARED_DIR}"
            )
        shared_manifest_path = SHARED_DIR / "shared_manifest.json"
        shared_manifest = load_json(shared_manifest_path) if shared_manifest_path.exists() else {
            "shared_dir": str(SHARED_DIR),
            "data_dir": str(DATA_DIR),
            "data_processing_root": str(DATA_PROCESSING_ROOT),
            "feature_root": str(FEATURE_ROOT),
            "num_valid_events": int(len(builder.failures_processed)),
        }
        shared_manifest["temporal_multirange"] = builder._write_temporal_multirange_manifest(SHARED_DIR)
        with open(shared_manifest_path, "w", encoding="utf-8") as f:
            json.dump(shared_manifest, f, indent=2)
    elif args.reuse_shared:
        if not builder.load_shared_runtime_state():
            raise FileNotFoundError(
                f"No shared runtime state found in {SHARED_DIR}. Run prepare without --reuse-shared first."
            )
        shared_manifest_path = SHARED_DIR / "shared_manifest.json"
        shared_manifest = load_json(shared_manifest_path) if shared_manifest_path.exists() else {
            "shared_dir": str(SHARED_DIR),
            "data_dir": str(DATA_DIR),
            "data_processing_root": str(DATA_PROCESSING_ROOT),
            "feature_root": str(FEATURE_ROOT),
            "num_valid_events": int(len(builder.failures_processed)),
        }
        shared_manifest["temporal_multirange"] = builder._write_temporal_multirange_manifest(SHARED_DIR)
        with open(shared_manifest_path, "w", encoding="utf-8") as f:
            json.dump(shared_manifest, f, indent=2)
        print(f"[V4T][PREP] reusing shared assets in {SHARED_DIR}")
    else:
        shared_manifest = builder.prepare_shared_assets(SHARED_DIR)

    plan = build_shard_plan(builder.failures_processed, args.shard_size)
    plan["shared_manifest"] = shared_manifest
    write_shard_plan(plan, args.plan)

    print(
        f"[V4T][PREP] valid_events={plan['valid_event_count']} | "
        f"shard_size={plan['shard_size']} | shard_count={plan['shard_count']}"
    )
    print(f"[V4T][PREP] shard_plan={args.plan}")
    print(f"[V4T][PREP] shared_dir={SHARED_DIR}")
    return 0


def cmd_show_plan(args) -> int:
    plan = load_plan(args.plan)
    print(
        f"[V4T][PLAN] valid_events={plan['valid_event_count']} | "
        f"shard_count={plan['shard_count']} | shard_size={plan['shard_size']}"
    )
    for shard in plan["shards"][: args.limit]:
        print(
            f"  shard={shard['shard_id']:04d} "
            f"events={shard['event_start']}:{shard['event_stop']} "
            f"count={shard['event_count']} "
            f"first={shard['first_timestamp']} "
            f"last={shard['last_timestamp']}"
        )
    return 0


def cmd_run_shard(args) -> int:
    ensure_layout()
    plan = load_plan(args.plan)
    run_one_shard(args.shard_id, plan, max_events=args.max_events)
    return 0


def cmd_run_many(args) -> int:
    ensure_layout()
    plan = load_plan(args.plan)
    shard_ids = parse_shard_spec(args.shards, int(plan["shard_count"]))
    workers = max(1, int(args.workers))
    print(f"[V4T][RUN-MANY] shards={shard_ids} workers={workers} max_events_per_shard={args.max_events_per_shard}")

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(run_one_shard_subprocess, shard_id, args.plan, args.max_events_per_shard): shard_id
            for shard_id in shard_ids
        }
        for future in as_completed(future_map):
            shard_id, rc, log_path = future.result()
            status = "ok" if rc == 0 else "failed"
            print(f"[V4T][RUN-MANY] shard={shard_id:04d} rc={rc} status={status} log={log_path}")
            if rc != 0:
                failures.append((shard_id, rc, log_path))

    if failures:
        print(f"[V4T][RUN-MANY] failures={failures}")
        return 1
    print("[V4T][RUN-MANY] all shards completed successfully")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the shared temporal event graph corpus with shard-based execution.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prepare = sub.add_parser("prepare", help="Build or bootstrap shared assets and write shard plan.")
    p_prepare.add_argument("--plan", type=Path, default=PLAN_PATH)
    p_prepare.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    p_prepare.add_argument("--reuse-shared", action="store_true")
    p_prepare.add_argument("--bootstrap-shared-from", type=Path, default=None)
    p_prepare.set_defaults(func=cmd_prepare)

    p_show = sub.add_parser("show-plan", help="Print the current shard plan.")
    p_show.add_argument("--plan", type=Path, default=PLAN_PATH)
    p_show.add_argument("--limit", type=int, default=10)
    p_show.set_defaults(func=cmd_show_plan)

    p_shard = sub.add_parser("run-shard", help="Run one shard.")
    p_shard.add_argument("--plan", type=Path, default=PLAN_PATH)
    p_shard.add_argument("--shard-id", type=int, required=True)
    p_shard.add_argument("--max-events", type=int, default=None)
    p_shard.set_defaults(func=cmd_run_shard)

    p_many = sub.add_parser("run-many", help="Run multiple shards via subprocess workers.")
    p_many.add_argument("--plan", type=Path, default=PLAN_PATH)
    p_many.add_argument("--shards", type=str, required=True)
    p_many.add_argument("--workers", type=int, default=2)
    p_many.add_argument("--max-events-per-shard", type=int, default=None)
    p_many.set_defaults(func=cmd_run_many)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
