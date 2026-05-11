"""
Canonical temporal registry for event-time joins and windows.

# Resolution semantics:
# - H: hourly tables; as-of join on hour with optional lag_hours
# - D: daily tables; as-of join on date with optional lag_days
# - W->D: weekly tables pre-resampled to daily via forward-fill; as-of join on date
# - W(ISO): compact weekly keyed by ISO week; exact-week join (no as-of)
# - A: annual tables; as-of by year <= lookup year
# - STEP: slowly-changing dimension; select valid_from <= lookup_date < valid_to | valid_to is null
# - STATIC: time-invariant; direct join by node_id
#
# Windows semantics: closed='left' (exclude the event instant for hourly, and event day for daily).
#
# Column contract: Each SourceSpec.cols list is the canonical set of columns loaded from that
# source. Data pull scripts (e.g. weather_data_pull.py, humidity_percipitation_data_pull.py) must
# write parquets with these exact column names. All columns present in the parquet are merged into
# the graph node features (with spec.prefix). Do not drop columns from these lists; graphs expect
# the full set for consistent feature dimension and interpretability.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import pandas as pd


@dataclass
class SourceSpec:
    name: str
    kind: str           # "hourly" | "daily" | "weekly_daily" | "weekly_iso" | "annual" | "step" | "static"
    path: Path
    pattern: str | None
    cols: list
    prefix: str


# helper for ISO week key (used by weekly_iso providers)
def iso_week_key(dt) -> int:
    return int(pd.Timestamp(dt).isocalendar().week)


DATA_ROOT = Path(
    os.environ.get(
        "PGE_DATA_PROCESSING_ROOT",
        str(Path(__file__).resolve().parents[1]),
    )
)

# All cols listed here are loaded and included in graph node features when the parquet has them.
REGISTRY = [
    # ---------------- Daily monthly shards (true daily: one row per node_id per date) ----------------
    # URMA/RTMA: weather_data_pull.py writes to urma_daily_ca_v2 (true daily)
    SourceSpec(
        name="weather_urma_rtma_daily",
        kind="daily",
        path=DATA_ROOT / "urma_daily_ca_v2",
        pattern="urma_daily_CA_{yyyy}-{mm}.parquet",
        cols=["daily_mean_ws", "daily_max_gust", "daily_mean_t2m", "daily_mean_rh", "daily_precip"],
        prefix="wx_",
    ),

    # NLDAS-NOAH: humidity_percipitation_data_pull.py writes to nldas_noah_daily_ca_v2 (true daily)
    SourceSpec(
        name="nldas_noah_daily",
        kind="daily",
        path=DATA_ROOT / "nldas_noah_daily_ca_v2",
        pattern="nldas_daily_CA_{yyyy}-{mm}.parquet",
        cols=[
            "daily_precip_mm", "daily_evap_mm",
            "sm_0_10cm", "sm_10_40cm", "sm_40_100cm", "sm_100_200cm",
        ],
        prefix="nld_",
    ),

    # Lightning (hourly shards; file names like lightning_hourly_CA_2007-01.parquet)
    SourceSpec(
        name="lightning_hourly",
        kind="hourly",
        path=DATA_ROOT / "lightning_daily_ca",  # directory name unchanged on disk
        pattern="lightning_hourly_CA_{yyyy}-{mm}.parquet",
        # we only need the two inputs that we will coalesce:
        cols=["swdi_tile_cg_count", "glm_flash_count_r10km"],
        prefix="ltg_",
    ),


    # ---------------- Weekly / annual / step / static ----------------
    # USDM (weekly → daily forward-fill; single parquet path updated; columns match your file)
    SourceSpec(
        name="usdm_daily_nodes",
        kind="weekly_daily",
        path=DATA_ROOT / "hazards_usdm",
        pattern="usdm_weekly_nodes.parquet",   # single file
        cols=["dm_severity", "dm_class"],
        prefix="usdm_",
    ),

    # eBird weekly ISO (columns match your file: rel_abundance; 'week' is an ISO week key)
    SourceSpec(
        name="ebird_weekly_nodes",
        kind="weekly_iso",
        path=DATA_ROOT / "ebird_weekly_nodes",
        pattern="ebird_weekly_*.parquet",   # one file per species
        cols=["rel_abundance"],
        prefix="eb_",                        # will yield eb_<species> in FeatureManager
    ),

    # Annual socio-economic (columns exist; file has extra ids which are fine)
    SourceSpec(
        name="acs_annual_nodes",
        kind="annual",
        path=DATA_ROOT / "soc_econ_nodes",
        pattern="soc_econ_nodes_long.parquet",
        cols=["acs_pop_total", "acs_mhi", "acs_poverty_rate"],
        prefix="acs_",
    ),

    # LANDFIRE fuels (step/slowly-changing). Columns updated to what your file actually contains.
    SourceSpec(
        name="landfire_step",
        kind="step",
        path=DATA_ROOT / "landfire_fuels_nodes",
        pattern="fuels_nodes_long.parquet",
        cols=["product", "release", "fuel_code"],
        prefix="lf_",
    ),
    
    # NLCD / Canopy (annual files 2007–2024)
    SourceSpec(
        name="nlcd_annual",
        kind="annual",
        path=DATA_ROOT / "nlcd_static_yearly_ca",
        pattern="nlcd_static_CA_{yyyy}.parquet",
        # leave cols empty to load what's there; FM renames tcc_percent -> nlcd_canopy_pct
        cols=[],
        prefix="nlcd_",
    ),


    # Terrain static (columns updated to the *_300m / *_1km names in your file)
    SourceSpec(
        name="terrain_static",
        kind="static",
        path=DATA_ROOT / "terrain_static_ca",
        pattern="terrain_static_CA.parquet",
        cols=["elev_m", "slope_deg", "aspect_deg", "tpi_300m", "tri_300m", "tpi_1km", "tri_1km", "relief_1km"],
        prefix="",
    ),

    # Riparian proximity / hydro static (point to your riparian file and its columns)
    SourceSpec(
        name="riparian_static",
        kind="static",
        path=DATA_ROOT / "hydro_wetlands",
        pattern="riparian_proximity.parquet",
        cols=[
            "dist_m_to_nhd_flowline", "dist_m_to_nhd_waterbody", "dist_m_to_nwi_wetland",
            "riparian_proximity_m", "within_30m_riparian", "within_100m_riparian",
        ],
        prefix="",
    ),

    # ---------------- Failures (hourly, as per your new dataset) ----------------
    SourceSpec(
        name="failures_hourly",
        kind="hourly",
        path=DATA_ROOT / "feature_store" / "failures_hourly",
        pattern="failures_hourly_CA_{yyyy}.parquet",
        cols=["fail_count_1h", "fail_count_6h", "fail_count_24h", "fail_count_168h"],
        prefix="fail_",
    ),

    # ---------------- Optional static graph-level node features ----------------
    # Keep if you have them; otherwise remove or adjust to your actual schema.
    SourceSpec(
        name="network_static",
        kind="static",
        path=DATA_ROOT / "feature_store" / "network_static",
        pattern=None,
        cols=[
            "node_degree",
            "node_density_500m", "node_density_1km",
            "volt_max_kv", "volt_mean_kv",
            "volt_bin_lt60", "volt_bin_60_115", "volt_bin_115_230",
            "volt_bin_230_500", "volt_bin_gte500",
        ],
        prefix="",
    ),
]

