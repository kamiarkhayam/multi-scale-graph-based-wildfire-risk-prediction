from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from workflow_runner import dispatch_task_group  # noqa: E402


TASKS = {
    "build-failure-feature-engineered": {
        "script": "ablation/build_failure_feature_engineering_baselines.py",
        "description": "Build failure datasets for the paper's feature-engineering comparison.",
    },
    "build-failure-benchmark-hourly-compare": {
        "script": "ablation/build_failure_hourly_comparison_datasets.py",
        "description": "Build failure benchmark datasets for the paper's hourly augmentation study.",
    },
    "build-failure-feature-profile-datasets": {
        "script": "ablation/build_failure_feature_profile_datasets.py",
        "description": "Build failure datasets for compact paper-reported feature-profile studies.",
    },
    "build-failure-hourly": {
        "script": "ablation/build_failure_hourly_baselines.py",
        "description": "Build failure hourly augmentation datasets for the paper ablation.",
    },
    "build-ignition-feature-engineered": {
        "script": "ablation/build_ignition_feature_engineering_baselines.py",
        "description": "Build ignition datasets for the paper's feature-engineering comparison.",
    },
    "build-ignition-benchmark-hourly-compare": {
        "script": "ablation/build_ignition_feature_engineering_regional_datasets.py",
        "description": "Build ignition regional compare datasets for the paper ablation studies.",
    },
    "build-ignition-hourly": {
        "script": "ablation/build_ignition_hourly_baselines.py",
        "description": "Build ignition hourly augmentation datasets for the paper ablation.",
    },
    "summarize-failure-feature-engineering": {
        "script": "ablation/summarize_failure_feature_engineering.py",
        "description": "Summarize engineered-versus-original failure ablation results.",
    },
    "summarize-failure-hourly": {
        "script": "ablation/summarize_failure_hourly.py",
        "description": "Summarize failure hourly augmentation ablation results.",
    },
    "summarize-ignition-feature-engineering": {
        "script": "ablation/summarize_ignition_feature_engineering.py",
        "description": "Summarize engineered-versus-original ignition ablation results.",
    },
    "summarize-ignition-hourly": {
        "script": "ablation/summarize_ignition_hourly.py",
        "description": "Summarize ignition hourly augmentation ablation results.",
    },
}


if __name__ == "__main__":
    dispatch_task_group("Ablation", TASKS)
