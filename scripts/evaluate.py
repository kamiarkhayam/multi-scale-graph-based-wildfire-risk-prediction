from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from workflow_runner import dispatch_task_group  # noqa: E402


TASKS = {
    "evaluate-failure-pipeline": {
        "script": "pipelines/evaluate_failure_pipeline.py",
        "description": "Evaluate the failure regional-to-local publication pipeline.",
    },
    "evaluate-ignition-pipeline": {
        "script": "pipelines/evaluate_ignition_pipeline.py",
        "description": "Evaluate the ignition regional-to-local publication pipeline.",
    },
    "evaluate-final-pipelines": {
        "script": "pipelines/compare_graph_and_baseline_pipelines.py",
        "description": "Assemble final graph-versus-baseline comparison summaries.",
    },
}


if __name__ == "__main__":
    dispatch_task_group("Evaluate", TASKS)
