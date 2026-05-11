from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from workflow_runner import dispatch_task_group  # noqa: E402


TASKS = {
    "pull-weather": {
        "script": "data_sources/weather_data_pull.py",
        "description": "Download and aggregate URMA/RTMA weather features.",
    },
    "pull-lightning": {
        "script": "data_sources/lightning_data_pull.py",
        "description": "Build NLDN/GLM lightning context features.",
    },
    "pull-drought": {
        "script": "data_sources/drought_data_pull.py",
        "description": "Download and join weekly USDM drought classes.",
    },
    "pull-terrain": {
        "script": "data_sources/terrain_data_pull.py",
        "description": "Sample terrain derivatives from OpenTopography DEM products.",
    },
    "pull-land-cover": {
        "script": "data_sources/land_cover_tree_canopy_data_pull.py",
        "description": "Sample annual NLCD land cover and canopy cover.",
    },
    "pull-fire-fuel": {
        "script": "data_sources/fire_fuel_data_pull.py",
        "description": "Sample LANDFIRE fuel classes for network nodes.",
    },
    "pull-riparian": {
        "script": "data_sources/riparian_proximity_data_pull.py",
        "description": "Compute hydrography and wetland proximity features.",
    },
    "pull-bird-context": {
        "script": "data_sources/bird_data_pull.py",
        "description": "Download and sample eBird Status and Trends context layers.",
    },
    "pull-census-context": {
        "script": "data_sources/census_data_pull.py",
        "description": "Build ACS socioeconomic context features.",
    },
}


if __name__ == "__main__":
    dispatch_task_group("Data", TASKS)
