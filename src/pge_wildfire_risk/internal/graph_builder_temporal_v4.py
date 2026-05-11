from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

from graph_builder_v3 import PGEGraphBuilderV3, SHARED_ASSET_FILES as V3_SHARED_ASSET_FILES
from graph_builder.temporal_registry import REGISTRY as TEMPORAL_REGISTRY
from graph_builder.feature_manager_temporal import FeatureManagerTemporalV4


TEMPORAL_SHARED_ASSET_FILES = tuple(
    list(V3_SHARED_ASSET_FILES)
    + [
        "temporal_multirange_manifest.json",
    ]
)


class PGEGraphBuilderTemporalV4(PGEGraphBuilderV3):
    """
    Shard-aware temporal graph builder with richer multi-window event features.
    """

    def _ensure_temporal_feature_manager(self) -> None:
        if self.feature_manager is not None:
            return
        if not self.feature_root.exists():
            try:
                self.feature_root.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        self.feature_manager = FeatureManagerTemporalV4(
            str(self.feature_root.parent),
            registry=TEMPORAL_REGISTRY,
        )

    def _write_temporal_multirange_manifest(self, output_dir: str | Path) -> dict:
        self._ensure_temporal_feature_manager()
        manifest = self.feature_manager.get_temporal_multirange_manifest()
        manifest["output_dir"] = str(Path(output_dir))
        manifest["baseline_builder"] = "graph_builder_fixed -> graph_builder_v2 -> graph_builder_v3"
        manifest["builder_version"] = "graph_builder_temporal_v4"
        path = Path(output_dir) / "temporal_multirange_manifest.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    def build_failure_graphs(self, existing_state: Optional[dict] = None):
        self._ensure_temporal_feature_manager()
        return super().build_failure_graphs(existing_state=existing_state)

    def prepare_shared_assets(self, shared_dir: str | Path) -> dict:
        self._ensure_temporal_feature_manager()
        manifest = super().prepare_shared_assets(shared_dir)
        manifest["temporal_multirange"] = self._write_temporal_multirange_manifest(shared_dir)
        with open(Path(shared_dir) / "shared_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    def save_data(self, num_graphs: int):
        super().save_data(num_graphs)
        self._write_temporal_multirange_manifest(self.output_dir)


def _copy_if_needed(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    if src.is_dir():
        if dst.exists():
            return False
        shutil.copytree(src, dst)
        return True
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


def materialize_shared_assets_temporal_v4(shared_dir: str | Path, shard_dir: str | Path) -> list[str]:
    shared_dir = Path(shared_dir)
    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for name in TEMPORAL_SHARED_ASSET_FILES:
        if _copy_if_needed(shared_dir / name, shard_dir / name):
            copied.append(name)
    return copied


def bootstrap_shared_dir(source_dir: str | Path, target_dir: str | Path) -> list[str]:
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for item in source_dir.iterdir():
        dst = target_dir / item.name
        if _copy_if_needed(item, dst):
            copied.append(item.name)
    return copied
