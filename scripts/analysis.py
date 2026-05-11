from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from workflow_runner import dispatch_task_group  # noqa: E402


TASKS = {
    "generate-benchmark-figures": {
        "script": "figures/generate_paper_figures.py",
        "description": "Generate the benchmark and ablation figures used in the paper.",
    },
    "generate-benchmark-tables": {
        "script": "figures/generate_paper_tables.py",
        "description": "Generate the retained-scale benchmark tables used in the paper.",
    },
    "generate-system-map": {
        "script": "figures/generate_system_map.py",
        "description": "Generate the statewide system footprint figure.",
    },
    "generate-partition-maps": {
        "script": "figures/generate_partition_maps.py",
        "description": "Generate the K=10, 50, and 150 partition figures.",
    },
    "generate-event-maps": {
        "script": "figures/generate_event_maps.py",
        "description": "Generate mapped failure and ignition event distributions.",
    },
}


if __name__ == "__main__":
    dispatch_task_group("Analysis", TASKS)
