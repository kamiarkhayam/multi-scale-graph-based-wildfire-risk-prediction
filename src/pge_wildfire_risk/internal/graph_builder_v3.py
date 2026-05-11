from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

from graph_builder_v2 import PGEGraphBuilderV2


SHARED_ASSET_FILES = (
    "edge_index_shared.npy",
    "edge_features_shared.npy",
    "edge_index_augmented.npy",
    "edge_features_augmented.npy",
    "edge_is_inferred.npy",
    "edge_inferred_kind.npy",
    "edge_features_schema.json",
    "metadata_connectivity_v2.pkl",
    "node_features_baseline.npy",
    "shared_manifest.json",
)


class PGEGraphBuilderV3(PGEGraphBuilderV2):
    """
    Thin shard-aware wrapper around the working v2 builder.

    The heavy graph construction logic stays in v2/base code. V3 adds only:
    - deterministic event slicing by filtered-event index
    - shard metadata for resumable per-shard outputs
    """

    def __init__(
        self,
        data_dir: str,
        output_dir: str,
        max_events: Optional[int] = None,
        feature_root: Optional[str] = None,
        shard_id: Optional[int] = None,
        event_start: Optional[int] = None,
        event_stop: Optional[int] = None,
    ):
        super().__init__(
            data_dir=data_dir,
            output_dir=output_dir,
            max_events=max_events,
            feature_root=feature_root,
        )
        self.shard_id = shard_id
        self.event_start = event_start
        self.event_stop = event_stop
        self.full_valid_event_count: Optional[int] = None

    def _apply_shard_slice(self) -> None:
        if self.failures_processed is None:
            raise RuntimeError("failures_processed must be available before shard slicing.")

        full_count = len(self.failures_processed)
        self.full_valid_event_count = full_count

        start = 0 if self.event_start is None else int(self.event_start)
        stop = full_count if self.event_stop is None else int(self.event_stop)

        if start < 0 or stop < 0:
            raise ValueError(f"Shard bounds must be non-negative, got start={start}, stop={stop}")
        if stop < start:
            raise ValueError(f"Shard stop must be >= start, got start={start}, stop={stop}")

        start = min(start, full_count)
        stop = min(stop, full_count)

        selected = self.failures_processed.iloc[start:stop].copy()
        self.failures_processed = selected.reset_index(drop=True)

        self.shard_info = {
            "shard_id": self.shard_id,
            "event_start": start,
            "event_stop": stop,
            "event_count": int(len(self.failures_processed)),
            "full_valid_event_count": int(full_count),
            "output_dir": str(self.output_dir),
        }
        if len(self.failures_processed):
            self.shard_info["first_timestamp"] = str(self.failures_processed["__ts"].min())
            self.shard_info["last_timestamp"] = str(self.failures_processed["__ts"].max())
            self.shard_info["source_row_min"] = int(self.failures_processed["__row_idx"].min())
            self.shard_info["source_row_max"] = int(self.failures_processed["__row_idx"].max())

        if start != 0 or stop != full_count:
            print(
                f"[SHARD] id={self.shard_id} event_slice={start}:{stop} "
                f"-> {len(self.failures_processed)} events"
            )
        else:
            print(f"[SHARD] using full valid event set ({full_count} events)")

    def postload_failure_events(self) -> None:
        self._apply_shard_slice()

    def process_failure_events(self):
        super().process_failure_events()
        self._apply_shard_slice()


def _copy_if_needed(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    if dst.exists():
        try:
            if dst.stat().st_size == src.stat().st_size:
                return False
        except OSError:
            pass
    shutil.copy2(src, dst)
    return True


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def materialize_shared_assets(shared_dir: str | Path, shard_dir: str | Path) -> list[str]:
    """
    Copy the small shared edge/connectivity artifacts into one shard directory.

    Copies are used instead of symlinks so each shard can safely update its own
    metadata without concurrent writers touching the same files.
    """
    shared_dir = Path(shared_dir)
    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for name in SHARED_ASSET_FILES:
        if _copy_if_needed(shared_dir / name, shard_dir / name):
            copied.append(name)
    return copied
