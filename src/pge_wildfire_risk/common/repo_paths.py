"""Repo-relative path helpers for the public release."""

from __future__ import annotations

import os
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[3]


def repo_root() -> Path:
    return _REPO_ROOT


def _resolve_env_path(env_name: str, default: Path) -> Path:
    raw_value = os.environ.get(env_name)
    if raw_value:
        return Path(raw_value).expanduser().resolve()
    return Path(default).expanduser().resolve()


def data_root() -> Path:
    path = _resolve_env_path("PGE_PUBLIC_DATA_ROOT", repo_root() / "data" / "private")
    path.mkdir(parents=True, exist_ok=True)
    return path


def data_dir(*parts: str) -> Path:
    path = data_root().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def data_file(*parts: str) -> Path:
    return data_root().joinpath(*parts)


def artifacts_root() -> Path:
    path = _resolve_env_path("PGE_PUBLIC_ARTIFACT_ROOT", repo_root() / "artifacts")
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifact_dir(*parts: str) -> Path:
    path = artifacts_root().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def analysis_root() -> Path:
    return artifact_dir("analysis_output")


def scratch_root() -> Path:
    path = _resolve_env_path("PGE_SCRATCH_ROOT", artifacts_root() / "scratch")
    path.mkdir(parents=True, exist_ok=True)
    return path


__all__ = [
    "analysis_root",
    "artifact_dir",
    "artifacts_root",
    "data_dir",
    "data_file",
    "data_root",
    "repo_root",
    "scratch_root",
]
