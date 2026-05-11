# -*- coding: utf-8 -*-
"""
URMA/RTMA pipeline: retrieve hourly GRIB for California nodes, aggregate to daily,
write monthly parquet. Supports AWS (Herbie), NOMADS (Herbie), and NCEI THREDDS (direct).

Output columns per (node_id, date):
  daily_mean_ws, daily_max_gust, daily_mean_t2m, daily_mean_rh, daily_precip,
  source_model, imputed

Retrieval order: 1) AWS via Herbie  2) NOMADS via Herbie  3) NCEI THREDDS direct.
Full GRIB download only (no .idx subsetting). Single cfgrib.open_datasets() per hour.

CLI run instructions:
  2-day test:
    python weather_data_pull.py --start 2024-01-01 --end 2024-01-02
  1-month test:
    python weather_data_pull.py --start 2024-01-01 --end 2024-01-31
  Full run (2011-2025):
    python weather_data_pull.py --start 2011-01-01 --end 2025-04-30
  Self-test known hours only:
    python weather_data_pull.py --self-test
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import shutil
import warnings
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from pathlib import Path
from typing import Optional

# Suppress cfgrib/xarray FutureWarnings so self-test and pipeline output stay readable
warnings.filterwarnings("ignore", message=".*decode the variable 'step' into a timedelta64.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*default value for compat will change.*", category=FutureWarning)

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

try:
    from herbie import Herbie
except ImportError:
    Herbie = None

try:
    import cfgrib
except ImportError:
    cfgrib = None

try:
    import requests
except ImportError:
    requests = None

import tempfile

from repo_paths import artifact_dir, data_file

# --------------- Config (overridden by CLI) ---------------
DEFAULT_START = "2011-01-01"
DEFAULT_END = "2025-04-30"
BBOX = dict(lat=slice(42.5, 32.0), lon=slice(-125.0, -113.5))
NODES_CSV = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Data", "clean_structure.csv")
)
if not os.path.isfile(NODES_CSV):
    NODES_CSV = str(data_file("clean_structure.csv"))

OUT_DIR = str(artifact_dir("urma_daily_ca_v2_historic"))
CFGRIB_LOCK = threading.Lock()
CACHE_DIR = os.path.join(OUT_DIR, "cache")
MIN_HOURS_PER_DAY = 6
MAX_HOURS_PER_DAY = None
URMA_START = pd.Timestamp("2014-01-28 00:00")
PARQUET_COMPRESSION = "zstd"
HOUR_TIMEOUT_SEC = 600
NCEI_THREDDS_BASE = "https://www.ncei.noaa.gov/thredds/fileServer/model-ndgd-file"
NCEI_HISTORICAL_BASE = "https://www.ncei.noaa.gov/thredds/fileServer/model-ndgd-file-old"
NCEI_REQUEST_TIMEOUT = 120
# Historical NCEI variable-specific file codes (verified for 2011+)
NCEI_HIST_CODES = {"u10": "LUIA98", "v10": "LVIA98", "t2m": "LTIA98", "d2m": "LRIA98", "precip": "LEIA98"}
MODERN_CUTOFF = pd.Timestamp("2019-01-01 00:00")
HISTORICAL_START = pd.Timestamp("2011-01-01 00:00")
# Parallelism: number of hours to process at once (download + decode). 6–8 is a good balance.
MAX_WORKERS = 8
FORCE_BACKEND = None
FORCE_MODEL = None
# --------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
logging.getLogger("herbie").setLevel(logging.WARNING)
logging.getLogger("fsspec").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

VALUE_COLS = ["daily_mean_ws", "daily_max_gust", "daily_mean_t2m", "daily_mean_rh", "daily_precip"]
NAN_FRAC_FAIL_THRESHOLD = 0.25


def self_test_known_hours() -> None:
    """Test retrieval for known-good hours: RTMA AWS 2024-01-01 06Z, URMA AWS 2019-10-15 12Z."""
    if Herbie is None or cfgrib is None:
        print("self_test_known_hours: herbie or cfgrib not installed, skip")
        return
    test_cases = [
        ("rtma", pd.Timestamp("2024-01-01 06:00")),
        ("urma", pd.Timestamp("2019-10-15 12:00")),
    ]
    with tempfile.TemporaryDirectory(prefix="pge_weather_test_") as tmpdir:
        for model, ts in test_cases:
            print(f"  Self-test {model} {ts}...", end=" ", flush=True)
            try:
                local_path, source_used = _fetch_grib_herbie(ts, model, "anl", tmpdir, priority=["aws"])
                if local_path and os.path.isfile(local_path):
                    with CFGRIB_LOCK:
                        datasets = cfgrib.open_datasets(local_path, indexpath="")
                    vars_found = _collect_vars_from_cfgrib(datasets, want_precip=False)
                    for ds in datasets:
                        ds.close()
                    print(f"source_used={source_used} local_path={local_path} variables={list(vars_found.keys())}")
                else:
                    print("download returned no path")
            except Exception as e:
                print(f"FAIL: {e}")


def _load_nodes() -> tuple:
    nodes = pd.read_csv(NODES_CSV, low_memory=False)
    cols_lower = {c.lower(): c for c in nodes.columns}
    lat_col = cols_lower.get("latitude")
    lon_col = cols_lower.get("longitude")
    id_col = cols_lower.get("node_id")
    if lat_col is None or lon_col is None:
        raise ValueError("CSV must contain 'latitude' and 'longitude' columns (any case).")
    if id_col is None:
        nodes["node_id"] = np.arange(len(nodes), dtype=np.int64)
        id_col = "node_id"
    nodes[lat_col] = pd.to_numeric(nodes[lat_col], errors="coerce")
    nodes[lon_col] = pd.to_numeric(nodes[lon_col], errors="coerce")
    if nodes[lat_col].isna().any() or nodes[lon_col].isna().any():
        raise ValueError("Latitude/longitude contain non-numeric values after coercion.")
    latv = xr.DataArray(nodes[lat_col].to_numpy(), dims=("points",))
    lonv = xr.DataArray(nodes[lon_col].to_numpy(), dims=("points",))
    return nodes, id_col, latv, lonv


nodes, id_col, latv, lonv = _load_nodes()
node_ids = nodes[id_col].to_numpy()


def _fetch_grib_herbie(ts, model, product, save_dir, priority):
    """Download full GRIB via Herbie. Returns (local_path, source_used) or (None, None)."""
    if Herbie is None:
        return None, None
    try:
        H = Herbie(ts, model=model, product=product, fxx=0, save_dir=save_dir, priority=priority, verbose=False)
        grib_path, grib_src = None, None
        if hasattr(H, "find_grib") and callable(getattr(H, "find_grib")):
            grib_path, grib_src = H.find_grib()
        else:
            grib_path = getattr(H, "grib", None)
            grib_src = getattr(H, "grib_source", None) or priority[0]
        if grib_path is None or (isinstance(grib_path, str) and not grib_path.strip()):
            return None, None
        # Download full GRIB (no searchString / no index subsetting)
        try:
            out = H.download(searchString=None)
        except TypeError:
            out = H.download()
        if out is None:
            return None, grib_src
        local_path = str(Path(out).resolve()) if out else None
        if local_path and os.path.isfile(local_path):
            return local_path, grib_src
        return None, grib_src
    except Exception:
        return None, None


def _ncei_historical_url(ts, code):
    """Verified historical NCEI pattern: model-ndgd-file-old/YYYYMM/YYYYMMDD/<CODE>_KWBR_YYYYMMDDHH00"""
    yyyymm = ts.strftime("%Y%m")
    yyyymmdd = ts.strftime("%Y%m%d")
    hh = ts.hour
    fname = f"{code}_KWBR_{yyyymmdd}{hh:02d}00"
    return f"{NCEI_HISTORICAL_BASE}/{yyyymm}/{yyyymmdd}/{fname}"


def _fetch_ncei_historical_variable(ts, code, save_dir):
    """Download single variable file from NCEI historical archive. Returns local_path or None."""
    if requests is None:
        return None
    url = _ncei_historical_url(ts, code)
    fname = os.path.basename(url)
    local_path = os.path.join(save_dir, fname)
    try:
        r = requests.get(url, timeout=NCEI_REQUEST_TIMEOUT, stream=True)
        r.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)
        return local_path if os.path.isfile(local_path) else None
    except Exception:
        if os.path.isfile(local_path):
            try:
                os.remove(local_path)
            except Exception:
                pass
        return None

def _open_cfgrib_single_variable(local_path, expected_key):
    """
    Open one NCEI historical single-variable GRIB file and return the first data variable
    as a DataArray renamed to expected_key.
    """
    with CFGRIB_LOCK:
        datasets = cfgrib.open_datasets(local_path, indexpath="")
    try:
        for ds in datasets:
            if hasattr(ds, "data_vars") and len(ds.data_vars) >= 1:
                v = list(ds.data_vars)[0]
                da = ds[v].rename(expected_key)
                return da
    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass
    raise ValueError(f"No data variable found in {local_path}")


def _open_hour_historical_ncei(ts, cache_dir):
    """
    Historical branch for 2011-2018 using verified NCEI variable-specific files.
    Returns:
        ds_anl, ds_precip, source_used, analysis_ok, precip_ok
    """
    status_rows = []
    source_used = "ncei_thredds"

    required = {
        "u10": NCEI_HIST_CODES["u10"],
        "v10": NCEI_HIST_CODES["v10"],
        "t2m": NCEI_HIST_CODES["t2m"],
        "d2m": NCEI_HIST_CODES["d2m"],
    }

    optional = {
        "precip_hour": NCEI_HIST_CODES["precip"],
    }

    paths = {}
    for key, code in {**required, **optional}.items():
        p = _fetch_ncei_historical_variable(ts, code, cache_dir)
        if p is not None and os.path.isfile(p):
            paths[key] = p

    missing_required = [k for k in required if k not in paths]
    if missing_required:
        status_rows.append({
            "ts": ts,
            "model": "rtma",
            "source_used": source_used,
            "stage_failed": "fetch_anl",
            "exception_class": "MissingHistoricalFiles",
            "short_message": f"missing required vars: {missing_required}",
            "analysis_ok": False,
            "precip_ok": False,
        })
        return None, None, source_used, False, False, status_rows

    try:
        u10 = _strip_conflicting_coords(_open_cfgrib_single_variable(paths["u10"], "u10"))
        v10 = _strip_conflicting_coords(_open_cfgrib_single_variable(paths["v10"], "v10"))
        t2m = _strip_conflicting_coords(_open_cfgrib_single_variable(paths["t2m"], "t2m"))
        d2m = _strip_conflicting_coords(_open_cfgrib_single_variable(paths["d2m"], "d2m"))

        ds_anl = xr.merge(
            [
                u10.to_dataset(name="u10"),
                v10.to_dataset(name="v10"),
                t2m.to_dataset(name="t2m"),
                d2m.to_dataset(name="d2m"),
            ],
            compat="override",
            join="inner",
        )

        ds_anl = _norm_coords(ds_anl).astype(np.float32)
        # Historical NCEI temp sometimes decodes with Kelvin metadata but Celsius-like values.
        if float(ds_anl["t2m"].median()) < 150:
            ds_anl["t2m"] = ds_anl["t2m"] + 273.15
        
        if float(ds_anl["d2m"].median()) < 150:
            ds_anl["d2m"] = ds_anl["d2m"] + 273.15
    except Exception as e:
        status_rows.append({
            "ts": ts,
            "model": "rtma",
            "source_used": source_used,
            "stage_failed": "decode_anl",
            "exception_class": type(e).__name__,
            "short_message": str(e)[:200],
            "analysis_ok": False,
            "precip_ok": False,
        })
        return None, None, source_used, False, False, status_rows

    # Historical archive does not appear to provide a verified gust field.
    # Use wind-speed fallback as a proxy gust for this branch only.
    gust_fallback = np.hypot(ds_anl["u10"], ds_anl["v10"]).astype(np.float32)
    ds_anl["gust"] = gust_fallback.rename("gust")
    ds_anl["gust"].attrs["note"] = "Historical NCEI fallback: gust set equal to wind speed derived from u10/v10"

    precip_ok = False
    if "precip_hour" in paths:
        try:
            precip_da = _strip_conflicting_coords(
                _open_cfgrib_single_variable(paths["precip_hour"], "precip_hour")
            )
            precip_da = _norm_coords(precip_da.to_dataset(name="precip_hour"))["precip_hour"]

            # Verified historical product is 1h accumulation in kg m^-2 == mm
            precip_da = precip_da.astype(np.float32)
            precip_da = xr.where(np.isfinite(precip_da), precip_da, 0.0)
            precip_da = precip_da.clip(min=0)
            precip_ok = True
        except Exception:
            precip_da = xr.zeros_like(ds_anl["t2m"]).astype(np.float32)
            precip_da.name = "precip_hour"
    else:
        precip_da = xr.zeros_like(ds_anl["t2m"]).astype(np.float32)
        precip_da.name = "precip_hour"

    ds_precip = xr.Dataset({"precip_hour": precip_da})

    status_rows.append({
        "ts": ts,
        "model": "rtma",
        "source_used": source_used,
        "stage_failed": "",
        "exception_class": "",
        "short_message": "",
        "analysis_ok": True,
        "precip_ok": precip_ok,
    })

    return ds_anl, ds_precip, source_used, True, precip_ok, status_rows


def _collect_vars_from_cfgrib(datasets, want_precip=False):
    out = {}

    def _meta(da):
        return {
            "short": str(da.attrs.get("GRIB_shortName", "")).lower(),
            "name": str(da.attrs.get("GRIB_name", "")).lower(),
            "cfvar": str(da.attrs.get("GRIB_cfVarName", "")).lower(),
            "level_type": str(da.attrs.get("GRIB_typeOfLevel", "")).lower(),
        }

    def _has_height(da, target):
        if "heightAboveGround" in da.coords:
            try:
                vals = np.asarray(da.coords["heightAboveGround"]).astype(float).ravel()
                return vals.size == 1 and abs(vals[0] - target) < 1e-6
            except Exception:
                return False
        return False

    for ds in datasets:
        if not hasattr(ds, "data_vars"):
            continue

        for v in ds.data_vars:
            da = ds[v]
            m = _meta(da)

            if out.get("u10") is None:
                if (
                    m["short"] in {"10u", "u10", "ugrd"}
                    or m["cfvar"] == "u10"
                    or "u component of wind" in m["name"]
                ) and _has_height(da, 10):
                    out["u10"] = da
                    continue

            if out.get("v10") is None:
                if (
                    m["short"] in {"10v", "v10", "vgrd"}
                    or m["cfvar"] == "v10"
                    or "v component of wind" in m["name"]
                ) and _has_height(da, 10):
                    out["v10"] = da
                    continue

            if out.get("gust") is None:
                if (
                    m["short"] in {"gust", "i10fg"}
                    or "wind gust" in m["name"]
                ):
                    out["gust"] = da
                    continue

            if out.get("t2m") is None:
                if (
                    m["short"] in {"2t", "t2m", "tmp"}
                    or m["cfvar"] == "t2m"
                    or "2 metre temperature" in m["name"]
                ) and _has_height(da, 2):
                    out["t2m"] = da
                    continue

            if out.get("d2m") is None:
                if (
                    m["short"] in {"2d", "d2m", "dpt"}
                    or m["cfvar"] == "d2m"
                    or "dewpoint" in m["name"]
                    or "dew point" in m["name"]
                ) and _has_height(da, 2):
                    out["d2m"] = da
                    continue

            if want_precip and out.get("precip") is None:
                if (
                    m["short"] in {"tp", "apcp", "prate"}
                    or "precipitation" in m["name"]
                ):
                    out["precip"] = da
                    continue

    return out


def _norm_coords(ds):
    """
    Normalize coords for both regular 1-D lat/lon grids and 2-D projected grids.
    For 2-D lat/lon, crop with a mask instead of .sel().
    """
    # Rename cfgrib coords if needed
    rename_map = {}
    if "latitude" in ds.coords:
        rename_map["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename_map["longitude"] = "lon"
    if rename_map:
        ds = ds.rename(rename_map)

    if "lat" not in ds.coords or "lon" not in ds.coords:
        raise KeyError(f"Expected lat/lon coords, found coords={list(ds.coords)}")

    # Normalize lon to [-180, 180]
    ds = ds.assign_coords(
        lon=xr.where(ds["lon"] > 180, ds["lon"] - 360, ds["lon"])
    )

    # Case 1: 1-D lat/lon
    if ds["lat"].ndim == 1 and ds["lon"].ndim == 1:
        ds = ds.sel(lat=BBOX["lat"], lon=BBOX["lon"])

    # Case 2: 2-D lat/lon
    else:
        mask = (
            (ds["lat"] <= BBOX["lat"].start) &
            (ds["lat"] >= BBOX["lat"].stop) &
            (ds["lon"] >= BBOX["lon"].start) &
            (ds["lon"] <= BBOX["lon"].stop)
        )
        ds = ds.where(mask, drop=True)

    return ds.astype(np.float32)


def _precip_to_mm_per_hour(da):
    try:
        mx = float(da.max())
    except Exception:
        return da.astype(np.float32)
    if mx > 0 and mx < 0.05:
        return (da * 3600.0).astype(np.float32)
    return da.astype(np.float32)


def _open_hour_single_grib(ts, model, cache_dir):
    """
    Modern branch: Herbie AWS/NOMADS
    Historical branch: direct NCEI THREDDS variable-specific files
    """
    # Historical RTMA-like branch
    status_rows = []
    if ts < MODERN_CUTOFF and ts >= HISTORICAL_START:
        return _open_hour_historical_ncei(ts, cache_dir)

    # Modern Herbie branch
    source_used = None
    anl_path = None

    for priority in (["aws"], ["nomads"]):
        try:
            anl_path, source_used = _fetch_grib_herbie(ts, model, "anl", cache_dir, priority=priority)
            if anl_path and os.path.isfile(anl_path):
                break
        except Exception:
            anl_path = None

    if not anl_path or not os.path.isfile(anl_path):
        status_rows.append({
            "ts": ts,
            "model": model,
            "source_used": source_used or "",
            "stage_failed": "fetch_anl",
            "exception_class": "FileNotFound",
            "short_message": "modern anl not found",
            "analysis_ok": False,
            "precip_ok": False,
        })
        return None, None, source_used, False, False, status_rows

    try:
        with CFGRIB_LOCK:
            anl_datasets = cfgrib.open_datasets(anl_path, indexpath="")
        anl_vars = _collect_vars_from_cfgrib(anl_datasets, want_precip=False)
        for d in anl_datasets:
            d.close()
    except Exception as e:
        status_rows.append({
            "ts": ts, "model": model, "source_used": source_used or "", "stage_failed": "decode_anl",
            "exception_class": type(e).__name__, "short_message": str(e)[:200], "analysis_ok": False, "precip_ok": False,
        })
        return None, None, source_used, False, False, status_rows

    required_modern = ["u10", "v10", "t2m", "d2m"]
    if not all(k in anl_vars for k in required_modern):
        status_rows.append({
            "ts": ts, "model": model, "source_used": source_used or "", "stage_failed": "decode_anl",
            "exception_class": "MissingVars", "short_message": f"have {list(anl_vars.keys())}", "analysis_ok": False, "precip_ok": False,
        })
        return None, None, source_used, False, False, status_rows

    u10_da = _strip_conflicting_coords(anl_vars["u10"]).astype(np.float32)
    v10_da = _strip_conflicting_coords(anl_vars["v10"]).astype(np.float32)
    t2m_da = _strip_conflicting_coords(anl_vars["t2m"]).astype(np.float32)
    d2m_da = _strip_conflicting_coords(anl_vars["d2m"]).astype(np.float32)
    
    if "gust" in anl_vars:
        gust_da = _strip_conflicting_coords(anl_vars["gust"]).astype(np.float32)
    else:
        gust_da = np.hypot(u10_da, v10_da).rename("gust").astype(np.float32)
        gust_da.attrs["note"] = "Modern Herbie fallback: gust set equal to wind speed derived from u10/v10"
    
    ds_anl = xr.merge(
        [
            u10_da.to_dataset(name="u10"),
            v10_da.to_dataset(name="v10"),
            t2m_da.to_dataset(name="t2m"),
            d2m_da.to_dataset(name="d2m"),
            gust_da.to_dataset(name="gust"),
        ],
        compat="override",
        join="inner",
    )
    
    ds_anl = _norm_coords(ds_anl).astype(np.float32)

    pcp_path = None
    for priority in (["aws"], ["nomads"]):
        try:
            pcp_path, _ = _fetch_grib_herbie(ts, model, "pcp", cache_dir, priority=priority)
            if pcp_path and os.path.isfile(pcp_path):
                break
        except Exception:
            pcp_path = None

    precip_ok = False
    precip_da = None
    if pcp_path and os.path.isfile(pcp_path):
        try:
            with CFGRIB_LOCK:
                pcp_datasets = cfgrib.open_datasets(pcp_path, indexpath="")
            pcp_vars = _collect_vars_from_cfgrib(pcp_datasets, want_precip=True)
            for d in pcp_datasets:
                d.close()
            if "precip" in pcp_vars:
                precip_da = _norm_coords(pcp_vars["precip"].to_dataset(name="precip"))["precip"]
                precip_da = _precip_to_mm_per_hour(precip_da)
                precip_ok = True
        except Exception:
            precip_da = None

    if precip_da is None:
        precip_da = xr.zeros_like(ds_anl["t2m"]).astype(np.float32)
        precip_da.name = "precip_hour"

    status_rows.append({
        "ts": ts, "model": model, "source_used": source_used or "", "stage_failed": "",
        "exception_class": "", "short_message": "", "analysis_ok": True, "precip_ok": precip_ok,
    })

    ds_precip = xr.Dataset({"precip_hour": precip_da})
    return ds_anl, ds_precip, source_used, True, precip_ok, status_rows

def rh_from_t_td(tk, tdk):
    a, b = 17.625, 243.04
    tc = xr.where(np.isfinite(tk), tk - 273.15, np.nan)
    tdc = xr.where(np.isfinite(tdk), tdk - 273.15, np.nan)

    # clip to physically reasonable range before exponentials
    tc = tc.clip(min=-80.0, max=60.0)
    tdc = tdc.clip(min=-80.0, max=60.0)

    es = 6.1094 * np.exp((a * tc) / (b + tc))
    e = 6.1094 * np.exp((a * tdc) / (b + tdc))
    rh = 100.0 * (e / es)
    return xr.apply_ufunc(np.clip, rh.astype(np.float32), 0.0, 100.0)

def _sample_to_nodes_nearest(ds, latv, lonv, nodes, id_col):
    """
    Sample gridded dataset to nodes.
    Works for both:
      - 1-D lat/lon grids via xarray.interp
      - 2-D lat/lon grids via KDTree nearest-neighbor on flattened lat/lon
    """
    # 1-D grid: normal interpolation
    if ds["lat"].ndim == 1 and ds["lon"].ndim == 1:
        sampled = ds.interp(lat=latv, lon=lonv)
        df = (
            sampled.to_dataframe().reset_index()
            .assign(node_id=lambda d: nodes.loc[d["points"], id_col].to_numpy())
            .drop(columns=["points", "lat", "lon"], errors="ignore")
        )
        return df

    # 2-D grid: KDTree nearest-neighbor
    from scipy.spatial import cKDTree

    lat2 = ds["lat"].values
    lon2 = ds["lon"].values

    valid = np.isfinite(lat2) & np.isfinite(lon2)
    valid_positions = np.argwhere(valid)

    flat_lat = lat2[valid]
    flat_lon = lon2[valid]

    # Build KDTree on valid grid cells
    tree = cKDTree(np.column_stack([flat_lat, flat_lon]))

    node_points = np.column_stack([latv.values, lonv.values])
    _, nearest_flat_idx = tree.query(node_points, k=1)

    nearest_yx = valid_positions[nearest_flat_idx]

    out = {"node_id": nodes[id_col].to_numpy()}
    for var in ds.data_vars:
        arr = ds[var].values
        out[var] = arr[nearest_yx[:, 0], nearest_yx[:, 1]]

    return pd.DataFrame(out)
def _strip_merge_conflict_coords(da):
    """
    Remove scalar/aux coords that cause xarray merge conflicts across variables.
    Keep only the horizontal grid needed for node sampling.
    """
    drop_coords = [
        "time",
        "step",
        "valid_time",
        "heightAboveGround",
        "surface",
        "meanSea",
        "isobaricInhPa",
    ]
    for c in drop_coords:
        if c in da.coords:
            da = da.reset_coords(c, drop=True)
    return da

def _process_one_hour(ts, cache_dir, latv, lonv, nodes, id_col):
    model = "urma" if ts >= URMA_START else "rtma"
    
    hour_cache_dir = os.path.join(
    cache_dir,
    f"{ts:%Y%m%d%H}_{model}"
    )
    os.makedirs(hour_cache_dir, exist_ok=True)

    try:
        ds_anl, ds_precip, _src, analysis_ok, precip_ok, status_rows = _open_hour_single_grib(
            ts, model, hour_cache_dir
        )
    except Exception as e:
        return None, [{
            "ts": ts,
            "model": model,
            "source_used": "",
            "stage_failed": "exception",
            "exception_class": type(e).__name__,
            "short_message": str(e)[:200],
            "analysis_ok": False,
            "precip_ok": False,
        }]

    if not analysis_ok or ds_anl is None:
        return None, status_rows

    # Build analysis-only dataset
    ws = _strip_merge_conflict_coords(
        np.hypot(ds_anl["u10"], ds_anl["v10"]).rename("ws").astype(np.float32)
    )
    rh = _strip_merge_conflict_coords(
        rh_from_t_td(ds_anl["t2m"], ds_anl["d2m"]).rename("rh").astype(np.float32)
    )
    gust_da = _strip_merge_conflict_coords(
        ds_anl["gust"].astype(np.float32)
        if "gust" in ds_anl
        else xr.full_like(ds_anl["t2m"], np.nan, dtype=np.float32)
    )
    t2m_da = _strip_merge_conflict_coords(ds_anl["t2m"].astype(np.float32))

    anl_only = xr.merge(
        [
            ws.to_dataset(name="ws"),
            gust_da.to_dataset(name="gust"),
            t2m_da.to_dataset(name="t2m"),
            rh.to_dataset(name="rh"),
        ],
        compat="override",
        join="inner",
    )

    df_anl = _sample_to_nodes_nearest(anl_only, latv, lonv, nodes, id_col)

    # Sample precip separately
    if ds_precip is not None and "precip_hour" in ds_precip:
        try:
            pcp_only = xr.Dataset({
                "precip_hour": _strip_merge_conflict_coords(
                    ds_precip["precip_hour"].astype(np.float32)
                )
            })
            df_pcp = _sample_to_nodes_nearest(pcp_only, latv, lonv, nodes, id_col)
            df = df_anl.merge(df_pcp[["node_id", "precip_hour"]], on="node_id", how="left")
        except Exception:
            df = df_anl.copy()
            df["precip_hour"] = 0.0
    else:
        df = df_anl.copy()
        df["precip_hour"] = 0.0

    df["precip_hour"] = pd.to_numeric(df["precip_hour"], errors="coerce").fillna(0.0).astype(np.float32)
    df["date"] = ts
    df["source_model"] = "URMA" if ts >= URMA_START else "RTMA"
    return df, status_rows


def process_day(day, cache_dir, month_status_rows, latv, lonv, nodes, id_col, workers=MAX_WORKERS):
    hours = pd.date_range(day, day + pd.Timedelta(hours=23), freq="1h")
    if MAX_HOURS_PER_DAY is not None:
        hours = hours[:MAX_HOURS_PER_DAY]

    results = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        future_to_ts = {
            ex.submit(_process_one_hour, ts, cache_dir, latv, lonv, nodes, id_col): ts
            for ts in hours
        }

        for fut in as_completed(future_to_ts):
            ts = future_to_ts[fut]
            model = "urma" if ts >= URMA_START else "rtma"

            try:
                df_hour, status_rows = fut.result(timeout=HOUR_TIMEOUT_SEC)
                if status_rows:
                    month_status_rows.extend(status_rows)
                if df_hour is not None and not df_hour.empty:
                    results.append(df_hour)

            except FuturesTimeoutError:
                month_status_rows.append({
                    "ts": ts,
                    "model": model,
                    "source_used": "",
                    "stage_failed": "timeout",
                    "exception_class": "TimeoutError",
                    "short_message": f"hour exceeded {HOUR_TIMEOUT_SEC} seconds",
                    "analysis_ok": False,
                    "precip_ok": False,
                })

            except Exception as e:
                month_status_rows.append({
                    "ts": ts,
                    "model": model,
                    "source_used": "",
                    "stage_failed": "exception",
                    "exception_class": type(e).__name__,
                    "short_message": str(e)[:200],
                    "analysis_ok": False,
                    "precip_ok": False,
                })

    if not results:
        return pd.DataFrame()

    hourly_df = pd.concat(results, ignore_index=True)
    del results
    gc.collect()

    try:
        n_total = int(hourly_df.select_dtypes(include=[np.number]).size)
        n_nan = int(hourly_df.select_dtypes(include=[np.number]).isna().sum().sum())
        nan_frac = (n_nan / n_total) if n_total else 1.0
    except Exception:
        nan_frac = 1.0

    if nan_frac > NAN_FRAC_FAIL_THRESHOLD:
        return pd.DataFrame()

    return hourly_df


def aggregate_day_to_daily(hourly_df):
    if hourly_df.empty:
        return pd.DataFrame(columns=["date", "node_id"] + VALUE_COLS + ["source_model"])

    hourly_df = hourly_df.copy()
    hourly_df["date_only"] = pd.to_datetime(hourly_df["date"]).dt.normalize()

    count = hourly_df.groupby(["node_id", "date_only"], as_index=False).size()
    count = count[count["size"] >= MIN_HOURS_PER_DAY][["node_id", "date_only"]]
    hourly_df = hourly_df.merge(count, on=["node_id", "date_only"], how="inner")

    agg = hourly_df.groupby(["node_id", "date_only"], as_index=False).agg(
        daily_mean_ws=("ws", "mean"),
        daily_mean_t2m=("t2m", "mean"),
        daily_mean_rh=("rh", "mean"),
        daily_precip=("precip_hour", "sum"),
        source_model=("source_model", "first"),
    )

    gust_max = (
        hourly_df.groupby(["node_id", "date_only"])["gust"]
        .max()
        .reset_index(name="daily_max_gust")
    )

    agg = agg.merge(gust_max, on=["node_id", "date_only"], how="left")
    agg = agg.rename(columns={"date_only": "date"})
    return agg


def purge_cache():
    if os.path.isdir(CACHE_DIR):
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
    os.makedirs(CACHE_DIR, exist_ok=True)


global_medians = {c: None for c in VALUE_COLS}
last_node_medians = None


def _update_medians(df_month_real):
    global global_medians, last_node_medians
    if df_month_real.empty:
        return
    for c in VALUE_COLS:
        med = pd.to_numeric(df_month_real[c], errors="coerce").median(skipna=True)
        if not np.isnan(med):
            global_medians[c] = float(med)
    node_med = (
        df_month_real.assign(**{c: pd.to_numeric(df_month_real[c], errors="coerce") for c in VALUE_COLS})
        .groupby("node_id")[VALUE_COLS].median()
    )
    last_node_medians = node_med


def _logical_clips(df):
    df["daily_mean_ws"] = df["daily_mean_ws"].clip(lower=0)
    df["daily_max_gust"] = df["daily_max_gust"].clip(lower=0)
    df["daily_precip"] = df["daily_precip"].clip(lower=0)
    df["daily_mean_rh"] = df["daily_mean_rh"].clip(lower=0, upper=100)
    df["daily_mean_t2m"] = df["daily_mean_t2m"].clip(lower=230, upper=330)
    return df


def impute_month(scaffold, month_real):
    df = scaffold.merge(month_real, on=["date", "node_id"], how="left")
    for c in VALUE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    df["imputed"] = df[VALUE_COLS].isna().any(axis=1)
    df = df.set_index(["node_id", "date"]).sort_index()

    def _interp_one(s):
        s = s.reset_index(level=0, drop=True)
        s = s.sort_index()
        s = s.interpolate(method="time", limit_direction="both")
        s = s.ffill().bfill()
        return s

    fallback = {"daily_mean_ws": 2.0, "daily_max_gust": 8.0, "daily_mean_t2m": 290.0, "daily_mean_rh": 50.0, "daily_precip": 0.0}
    for c in VALUE_COLS:
        s = df[c]
        s = s.groupby(level=0).apply(_interp_one)
        if last_node_medians is not None and c in last_node_medians.columns:
            node_ids_ix = s.index.get_level_values(0)
            med_vals = last_node_medians[c].reindex(node_ids_ix).to_numpy()
            s = s.fillna(pd.Series(med_vals, index=s.index))
        if global_medians.get(c) is not None:
            s = s.fillna(global_medians[c])
        s = s.fillna(fallback[c]).astype("float32")
        df[c] = s
    df = df.reset_index()
    df = _logical_clips(df)
    mask = df["imputed"]
    df.loc[mask, "source_model"] = np.where(df.loc[mask, "date"] >= URMA_START.normalize(), "IMPUTED_URMA_PHASE", "IMPUTED_RTMA_PHASE")
    missing_model = df["source_model"].isna()
    if missing_model.any():
        df.loc[missing_model, "source_model"] = np.where(df.loc[missing_model, "date"] >= URMA_START.normalize(), "URMA", "RTMA")
    return df


def run_full(start_ts, end_ts, workers=MAX_WORKERS):
    all_dates = pd.date_range(start_ts.normalize(), end_ts.normalize(), freq="1D")
    periods = all_dates.to_period("M")
    unique_periods = sorted(set(periods))

    for period in tqdm(unique_periods, desc="Months"):
        y, m = period.start_time.year, period.start_time.month
        out_path = os.path.join(OUT_DIR, f"urma_daily_CA_{y:04d}-{m:02d}.parquet")
        if os.path.isfile(out_path):
            tqdm.write(f"Skip (exists): {os.path.basename(out_path)}")
            purge_cache()
            gc.collect()
            continue

        month_dates = all_dates[periods == period]
        month_status_rows = []
        rows = []
        for d in month_dates:
            df_day_hourly = process_day(pd.Timestamp(d), CACHE_DIR, month_status_rows, latv, lonv, nodes, id_col, workers)
            if not df_day_hourly.empty:
                df_day_daily = aggregate_day_to_daily(df_day_hourly)
                if not df_day_daily.empty:
                    rows.append(df_day_daily)
            gc.collect()

        status_path = os.path.join(OUT_DIR, f"month_status_{y:04d}-{m:02d}.csv")
        hours_attempted = len(month_dates) * 24
        hours_succeeded = sum(1 for r in month_status_rows if r.get("analysis_ok"))
        precip_hours_succeeded = sum(1 for r in month_status_rows if r.get("precip_ok"))
        status_df = pd.DataFrame(month_status_rows)
        if not status_df.empty:
            status_df["ts"] = pd.to_datetime(status_df["ts"])
            status_df.to_csv(status_path, index=False)
        with open(status_path, "a", encoding="utf-8") as f:
            f.write("\nhours_attempted,{}\nhours_succeeded,{}\nprecip_hours_succeeded,{}\n".format(
                hours_attempted, hours_succeeded, precip_hours_succeeded))

        month_dates_idx = pd.DatetimeIndex(month_dates)
        scaffold = pd.MultiIndex.from_product([month_dates_idx, node_ids], names=["date", "node_id"]).to_frame(index=False)
        month_real = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["date", "node_id"] + VALUE_COLS + ["source_model"])
        if not month_real.empty:
            _update_medians(month_real)
        out = impute_month(scaffold, month_real)
        out.to_parquet(out_path, index=False, compression=PARQUET_COMPRESSION)
        tqdm.write(f"Wrote {out_path}  (rows={len(out):,}, imputed_rows={(out['imputed'].sum()):,})")
        purge_cache()
        rows.clear()
        gc.collect()

def debug_one_hour(ts_str, cache_dir=CACHE_DIR):
    """
    Debug a single hour end-to-end.
    Prints:
      - branch used
      - URLs / files attempted
      - whether analysis / precip datasets were built
      - variable names and shapes
      - whether node sampling succeeded
    """
    ts = pd.Timestamp(ts_str)
    model = FORCE_MODEL if FORCE_MODEL is not None else ("urma" if ts >= URMA_START else "rtma")

    print(f"\n=== DEBUG ONE HOUR: {ts} model={model} ===")
    print(f"MODERN_CUTOFF={MODERN_CUTOFF}, HISTORICAL_START={HISTORICAL_START}")

    os.makedirs(cache_dir, exist_ok=True)
    month_status_rows = []

    # Historical branch direct test
    if ts < MODERN_CUTOFF and ts >= HISTORICAL_START:
        print("\n--- Historical NCEI variable fetch test ---")
        for key, code in NCEI_HIST_CODES.items():
            url = _ncei_historical_url(ts, code)
            print(f"{key:12s} code={code} url={url}")
            p = _fetch_ncei_historical_variable(ts, code, cache_dir)
            print(f"  downloaded: {p}")
            if p and os.path.isfile(p):
                try:
                    with CFGRIB_LOCK:
                        dsets = cfgrib.open_datasets(p)
                    print(f"  cfgrib datasets: {len(dsets)}")
                    for i, ds in enumerate(dsets):
                        print(f"    ds[{i}] vars={list(ds.data_vars)} coords={list(ds.coords)} dims={ds.dims}")
                    for ds in dsets:
                        try:
                            ds.close()
                        except Exception:
                            pass
                except Exception as e:
                    print(f"  cfgrib FAIL: {type(e).__name__}: {e}")

    print("\n--- Unified hour open test ---")
    try:
        ds_anl, ds_precip, _src, analysis_ok, precip_ok, status_rows = _open_hour_single_grib(
            ts, model, hour_cache_dir
        )
        print(f"source_used={source_used}")
        print(f"analysis_ok={analysis_ok}, precip_ok={precip_ok}")
        print(f"month_status_rows={month_status_rows}")

        if ds_anl is not None:
            print(f"analysis vars={list(ds_anl.data_vars)}")
            print("t2m attrs:", ds_anl["t2m"].attrs)
            print("d2m attrs:", ds_anl["d2m"].attrs)
            print("t2m min/max:", float(np.nanmin(ds_anl["t2m"].values)), float(np.nanmax(ds_anl["t2m"].values)))
            print("d2m min/max:", float(np.nanmin(ds_anl["d2m"].values)), float(np.nanmax(ds_anl["d2m"].values)))
            for v in ds_anl.data_vars:
                print(f"  {v}: shape={ds_anl[v].shape}, dims={ds_anl[v].dims}")
        else:
            print("ds_anl is None")

        if ds_precip is not None:
            print(f"precip vars={list(ds_precip.data_vars)}")
            for v in ds_precip.data_vars:
                print(f"  {v}: shape={ds_precip[v].shape}, dims={ds_precip[v].dims}")
        else:
            print("ds_precip is None")

    except Exception as e:
        print(f"_open_hour_single_grib FAIL: {type(e).__name__}: {e}")
        return

    print("\n--- Sampling test ---")
    try:
        ws = _strip_merge_conflict_coords(
            np.hypot(ds_anl["u10"], ds_anl["v10"]).rename("ws").astype(np.float32)
        )
        rh = _strip_merge_conflict_coords(
            rh_from_t_td(ds_anl["t2m"], ds_anl["d2m"]).rename("rh").astype(np.float32)
        )
        gust_da = _strip_merge_conflict_coords(
            ds_anl["gust"].astype(np.float32)
            if "gust" in ds_anl
            else xr.full_like(ds_anl["t2m"], np.nan, dtype=np.float32)
        )
        t2m_da = _strip_merge_conflict_coords(ds_anl["t2m"].astype(np.float32))

        anl_only = xr.merge(
            [
                ws.to_dataset(name="ws"),
                gust_da.to_dataset(name="gust"),
                t2m_da.to_dataset(name="t2m"),
                rh.to_dataset(name="rh"),
            ],
            compat="override",
            join="inner",
        )

        df_anl = _sample_to_nodes_nearest(anl_only, latv, lonv, nodes, id_col)

        if ds_precip is not None and "precip_hour" in ds_precip:
            pcp_only = xr.Dataset({
                "precip_hour": _strip_merge_conflict_coords(
                    ds_precip["precip_hour"].astype(np.float32)
                )
            })
            df_pcp = _sample_to_nodes_nearest(pcp_only, latv, lonv, nodes, id_col)
            df = df_anl.merge(df_pcp[["node_id", "precip_hour"]], on="node_id", how="left")
        else:
            df = df_anl.copy()
            df["precip_hour"] = 0.0

        df["precip_hour"] = pd.to_numeric(df["precip_hour"], errors="coerce").fillna(0.0)
        df["date"] = ts

        print(f"sampled rows={len(df)}")
        print("sample head:")
        print(df.head())
        print("NaN frac numeric:")
        num = df.select_dtypes(include=[np.number])
        print(num.isna().mean())

    except Exception as e:
        print(f"SAMPLING FAIL: {type(e).__name__}: {e}")
        return

    print("\n=== DEBUG COMPLETE ===")

def _strip_conflicting_coords(da):
    """
    Remove scalar coords/attrs that prevent merging variables from different levels
    (e.g., heightAboveGround = 2 vs 10).
    Keep only the horizontal geometry and time info we actually need.
    """
    drop_coords = [
        "heightAboveGround",
        "surface",
        "isobaricInhPa",
        "meanSea",
        "sigma",
        "hybrid",
        "depthBelowLandLayer",
        "depthBelowLand",
    ]
    for c in drop_coords:
        if c in da.coords:
            da = da.reset_coords(c, drop=True)
    return da

def main():
    parser = argparse.ArgumentParser(description="URMA/RTMA daily weather for California nodes")
    parser.add_argument("--start", type=str, default=DEFAULT_START, help=f"Start date (default {DEFAULT_START})")
    parser.add_argument("--end", type=str, default=DEFAULT_END, help=f"End date (default {DEFAULT_END})")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"Parallel hours per day (default {MAX_WORKERS})")
    parser.add_argument("--self-test", action="store_true", help="Run self_test_known_hours() and exit")
    parser.add_argument("--debug-hour", type=str, default=None, help="Debug a single hour, e.g. 2011-01-01T06:00:00")
    parser.add_argument("--force-backend", type=str, default=None,
                    choices=["herbie_aws", "herbie_nomads", "ncei"],
                    help="Force a specific backend for debugging")
    parser.add_argument("--force-model", type=str, default=None,
                        choices=["rtma", "urma"],
                        help="Force model for debugging")
    args = parser.parse_args()
    global FORCE_BACKEND, FORCE_MODEL
    FORCE_BACKEND = args.force_backend
    FORCE_MODEL = args.force_model
    if args.self_test:
        self_test_known_hours()
        return
    start_ts = pd.Timestamp(args.start)
    end_ts = pd.Timestamp(args.end)
    if args.debug_hour:
        debug_one_hour(args.debug_hour)
        return
    
    run_full(start_ts, end_ts, workers=args.workers)


if __name__ == "__main__":
    main()
