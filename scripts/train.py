from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from workflow_runner import dispatch_task_group  # noqa: E402


TASKS = {
    "train-regional-screeners": {
        "script": "pipelines/train_regional_screeners.py",
        "description": "Train graph and non-graph Stage A regional screeners.",
    },
    "train-failure-local-refiner": {
        "script": "pipelines/train_failure_local_refiner.py",
        "description": "Train the failure Stage B local node refiner.",
    },
    "train-ignition-local-refiner": {
        "script": "pipelines/train_ignition_local_refiner.py",
        "description": "Train the ignition Stage B local K150 refiner.",
    },
}


if __name__ == "__main__":
    dispatch_task_group("Train", TASKS)
