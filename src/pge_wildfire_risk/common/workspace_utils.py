"""Generic workspace and file-link helpers used across the public release."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator


DATA_PROCESSING_ROOT = Path(__file__).resolve().parent
DEFAULT_V3_GRAPH_ROOT = Path(
    os.environ.get(
        "PGE_V3_GRAPH_ROOT",
        str(DATA_PROCESSING_ROOT / "graph_data_v3_connected_sharded"),
    )
)
DEFAULT_MODELING_ROOT = Path(
    os.environ.get(
        "PGE_MODELING_V3_ROOT",
        str(DATA_PROCESSING_ROOT / "modeling_v3"),
    )
)


@dataclass(frozen=True)
class ExperimentLayout:
    modeling_root: Path
    adapters_root: Path
    coarse_root: Path
    runs_root: Path
    suites_root: Path
    generated_root: Path


def default_layout(root: Path | None = None) -> ExperimentLayout:
    modeling_root = Path(root or DEFAULT_MODELING_ROOT)
    return ExperimentLayout(
        modeling_root=modeling_root,
        adapters_root=modeling_root / "adapters",
        coarse_root=modeling_root / "coarse_datasets",
        runs_root=modeling_root / "runs",
        suites_root=modeling_root / "suites",
        generated_root=modeling_root / "_generated",
    )


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False, default=str)


def timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def sanitize_name(value: str) -> str:
    cleaned = []
    for char in value.strip():
        if char.isalnum() or char in {"-", "_"}:
            cleaned.append(char)
        else:
            cleaned.append("_")
    return "".join(cleaned).strip("_") or "run"


def remove_path(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    shutil.rmtree(path)


def link_or_copy(src: Path, dst: Path, mode: str = "auto", overwrite: bool = False) -> str:
    src = Path(src)
    dst = Path(dst)
    if not src.exists():
        raise FileNotFoundError(src)

    if overwrite:
        remove_path(dst)
    elif dst.exists() or dst.is_symlink():
        return "existing"

    ensure_dir(dst.parent)

    strategies: list[str] = []
    if mode == "auto":
        strategies = ["symlink", "hardlink", "copy"]
    elif mode == "symlink":
        strategies = ["symlink", "copy"]
    elif mode == "hardlink":
        strategies = ["hardlink", "copy"]
    elif mode == "copy":
        strategies = ["copy"]
    else:
        raise ValueError(f"Unsupported link mode: {mode}")

    last_error: Exception | None = None
    for strategy in strategies:
        try:
            if strategy == "symlink":
                os.symlink(src, dst, target_is_directory=src.is_dir())
                return "symlink"
            if strategy == "hardlink":
                if src.is_dir():
                    raise OSError("Cannot hardlink directories")
                os.link(src, dst)
                return "hardlink"
            if strategy == "copy":
                if src.is_dir():
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)
                return "copy"
        except Exception as exc:  # pragma: no cover - fallback path
            last_error = exc
            continue

    raise RuntimeError(f"Unable to link or copy {src} -> {dst}: {last_error}") from last_error


def sync_overlay(source_dir: Path, target_dir: Path, names: Iterable[str], mode: str = "auto") -> list[dict[str, str]]:
    ops: list[dict[str, str]] = []
    ensure_dir(target_dir)
    for name in names:
        src = source_dir / name
        if not src.exists():
            continue
        dst = target_dir / name
        action = link_or_copy(src, dst, mode=mode, overwrite=False)
        ops.append({"name": name, "source": str(src), "target": str(dst), "action": action})
    return ops


def import_module_from_path(path: Path, module_name: str | None = None):
    module_name = module_name or f"v3_legacy_{sanitize_name(path.stem)}_{timestamp_tag()}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to import module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_run_dir(
    runs_root: Path,
    suite_name: str,
    dataset_name: str,
    model_name: str,
    tag: str | None = None,
) -> Path:
    suite_name = sanitize_name(suite_name)
    dataset_name = sanitize_name(dataset_name)
    model_name = sanitize_name(model_name)
    pieces = [timestamp_tag(), model_name]
    if tag:
        pieces.append(sanitize_name(tag))
    run_dir = runs_root / suite_name / dataset_name / "__".join(pieces)
    ensure_dir(run_dir)
    return run_dir


class _TeeWriter:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


@contextlib.contextmanager
def tee_output(log_path: Path) -> Iterator[None]:
    ensure_dir(log_path.parent)
    with open(log_path, "a", encoding="utf-8") as log_handle:
        stdout_tee = _TeeWriter(sys.stdout, log_handle)
        stderr_tee = _TeeWriter(sys.stderr, log_handle)
        with contextlib.redirect_stdout(stdout_tee), contextlib.redirect_stderr(stderr_tee):
            yield


def write_run_manifest(run_dir: Path, payload: dict[str, Any]) -> Path:
    manifest_path = run_dir / "run_manifest.json"
    write_json(manifest_path, payload)
    return manifest_path
