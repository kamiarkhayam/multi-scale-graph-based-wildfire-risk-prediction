"""Build terrain covariates used by the public release."""

# -*- coding: utf-8 -*-
r"""
Terrain features from OpenTopography GlobalDEM (HTTP, no S3, no osgeo.gdal)

- FINAL VERSION incorporating user BBOX and permanent TIF storage.
"""

import os
import gc
import math
import time
import logging
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry
from tqdm import tqdm

import rasterio
from rasterio.transform import from_origin
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds 
from pyproj import Transformer

from repo_paths import artifact_dir, data_file

# ---------------- Config ----------------
# --- MINIMAL CHANGE #1: Using a permanent TIF directory and your specific BBOX ---
TIF_DIR = str(artifact_dir("terrain_static_ca"))
USER_BBOX = {'lat_min': 34.60587, 'lat_max': 41.36412, 'lon_min': -124.21, 'lon_max': -118.691}

NODES_CSV = str(data_file("clean_structure.csv"))
OUT_DIR = str(artifact_dir("terrain_static_ca"))
PARQUET_PATH = os.path.join(OUT_DIR, "terrain_static_CA_final.parquet") # Renamed output file
PARQUET_COMPRESSION = "zstd"

OT_BASE = "https://portal.opentopography.org/API/globaldem"
OT_DEMTYPES = ["COP30", "NASADEM", "SRTMGL1"]
OPENTOPO_API_KEY = (os.environ.get("OPENTOPO_API_KEY") or "a3834f91ec0e4b842527288f306d14b5").strip()

TARGET_CRS = "EPSG:3310"
TARGET_RES_M = 30
WIN_300M = 11
WIN_1KM  = 33
NODATA_FRAC_MAX = 0.3
NODES_PER_BATCH = 4000
OT_SLEEP_BETWEEN_REQS = 0.2
TIMEOUT = (15, 180)
DST_NODATA = -99999.0

DEBUG_ROWS_TO_CSV = 200
DEBUG_CSV_PATH = os.path.join(OUT_DIR, "terrain_debug_sample_final.csv")

LOG_FILE = os.path.join(OUT_DIR, "terrain_static_final.log")
os.makedirs(OUT_DIR, exist_ok=True)

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    filemode='w'
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
console.setFormatter(logging.Formatter("%(message)s"))
logging.getLogger("").addHandler(console)

# ---------------- HTTP helpers ----------------
def _requests_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "opentopo-terrain-pipeline/final-2.0"})
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504])))
    return s

def _ot_tile_url(demtype: str, lat: int, lon: int, api_key: Optional[str]) -> str:
    params = { "demtype": demtype, "south": lat, "north": lat + 1, "west": lon, "east": lon + 1, "outputFormat": "GTiff", "rateLimit": "false" }
    if api_key: params["API_Key"] = api_key
    q = "&".join(f"{k}={v}" for k, v in params.items())
    return f"{OT_BASE}?{q}"

def _stream_download(sess: requests.Session, url: str, dst: str) -> bool:
    try:
        with sess.get(url, stream=True, timeout=TIMEOUT) as r:
            if r.status_code != 200: return False
            with open(dst, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk: f.write(chunk)
            return True
    except Exception as e:
        logging.warning(f"Download exception: {url} -> {e}")
        return False

# ---------------- Raster helpers ----------------
def _horn_slope_aspect(z: np.ndarray, cell: float) -> Tuple[float, float]:
    if z.shape != (3, 3) or np.isnan(z).mean() > NODATA_FRAC_MAX:
        return np.nan, np.nan
    dzdy, dzdx = np.gradient(z, cell)
    slope_rad = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
    aspect_rad = np.arctan2(-dzdx, dzdy) # Corrected typo was here
    
    center_slope = math.degrees(slope_rad[1, 1])
    center_aspect = math.degrees(aspect_rad[1, 1])
    
    if center_aspect < 0:
        center_aspect += 360.0
    return center_slope, center_aspect

def _tpi_tri_relief(win: np.ndarray) -> Tuple[float, float, float]:
    if np.isnan(win).mean() > NODATA_FRAC_MAX:
        return np.nan, np.nan, np.nan
    h, w = win.shape
    center = win[h//2, w//2]
    neigh = win.copy()
    neigh[h//2, w//2] = np.nan
    tpi = center - np.nanmean(neigh)
    tri = float(np.nanstd(win))
    relief = float(np.nanmax(win) - np.nanmin(win))
    return tpi, tri, relief

def _create_reprojected_mosaic(src_paths: List[str], target_crs: str, res_m: float):
    # This is the robust mosaicking function that works with your rasterio version
    srcs = []
    for p in src_paths:
        try:
            srcs.append(rasterio.open(p))
        except Exception as e:
            logging.warning(f"Open failed -> {p} : {e}")
    if not srcs:
        raise RuntimeError("No DEM sources could be opened.")

    minx, miny, maxx, maxy = float('+inf'), float('+inf'), float('-inf'), float('-inf')
    for ds in srcs:
        b = transform_bounds(ds.crs, target_crs, *ds.bounds, densify_pts=21)
        minx, miny = min(minx, b[0]), min(miny, b[1])
        maxx, maxy = max(maxx, b[2]), max(maxy, b[3])

    width  = int(math.ceil((maxx - minx) / res_m))
    height = int(math.ceil((maxy - miny) / res_m))
    transform = from_origin(minx, maxy, res_m, res_m)
    
    logging.info(f"Creating in-memory mosaic: {width}x{height} pixels")
    mosaic = np.full((height, width), DST_NODATA, dtype=np.float32)

    for ds in tqdm(srcs, desc="Mosaicking tiles in memory"):
        temp_mosaic = np.full((height, width), DST_NODATA, dtype=np.float32)
        reproject(
            source=rasterio.band(ds, 1),
            destination=temp_mosaic,
            src_transform=ds.transform, src_crs=ds.crs,
            dst_transform=transform, dst_crs=target_crs,
            dst_nodata=DST_NODATA, resampling=Resampling.nearest
        )
        np.copyto(mosaic, temp_mosaic, where=(temp_mosaic != DST_NODATA))
        del temp_mosaic
    
    for ds in srcs:
        ds.close()

    logging.info(f"Global grid in {target_crs}: "
                 f"minx={transform.c:.3f}, miny={transform.f + transform.e * height:.3f}, "
                 f"maxx={transform.c + transform.a * width:.3f}, maxy={transform.f:.3f}, "
                 f"width={width}, height={height}, res={res_m}")
    return mosaic, transform

def _nan_stats(label: str, arr: np.ndarray):
    n = len(arr)
    n_nan = int(np.isnan(arr).sum())
    return f"{label}: NaN {n_nan}/{n} ({(100.0*n_nan/max(n,1)):.1f}%)"

# ---------------- Main ----------------
def main():
    if not OPENTOPO_API_KEY:
        raise RuntimeError("OpenTopography API key is required.")
    
    # --- MINIMAL CHANGE #2: Script now runs from a permanent directory ---
    os.makedirs(TIF_DIR, exist_ok=True)
    logging.info(f"TIF files will be stored in: {TIF_DIR}")

    if os.path.exists(PARQUET_PATH):
        logging.info(f"Final output {PARQUET_PATH} already exists. Skipping.")
        return

    # --- MINIMAL CHANGE #3: Tile discovery is now based on your BBOX, not the node CSV ---
    lat_min_int = math.floor(USER_BBOX['lat_min'])
    lat_max_int = math.ceil(USER_BBOX['lat_max'])
    lon_min_int = math.floor(USER_BBOX['lon_min'])
    lon_max_int = math.ceil(USER_BBOX['lon_max'])

    tiles_to_get = []
    for lat in range(lat_min_int, lat_max_int):
        for lon in range(lon_min_int, lon_max_int):
            tiles_to_get.append((lat, lon))
    logging.info(f"Generated {len(tiles_to_get)} tiles to cover specified BBOX.")

    sess = _requests_session()
    tif_paths: List[str] = []
    
    for (lat, lon) in tqdm(tiles_to_get, desc="Checking for/downloading tiles"):
        # Check for existing files first
        existing_files = [f for f in os.listdir(TIF_DIR) if f.endswith(f"_{lat}_{lon}.tif")]
        if existing_files:
            tif_paths.append(os.path.join(TIF_DIR, existing_files[0]))
            continue

        got = False
        for demtype in OT_DEMTYPES:
            url = _ot_tile_url(demtype, lat, lon, OPENTOPO_API_KEY)
            fname = f"{demtype}_{lat}_{lon}.tif"
            dst = os.path.join(TIF_DIR, fname) # Download to permanent directory
            if _stream_download(sess, url, dst):
                try:
                    with rasterio.open(dst) as ds:
                        if ds.count > 0 and ds.width > 0:
                            tif_paths.append(dst); got = True; break
                except Exception as e:
                    logging.warning(f"Rejected downloaded tile {fname}: {e}")
                    try: os.remove(dst);
                    except: pass
            time.sleep(OT_SLEEP_BETWEEN_REQS)
        if not got: logging.info(f"No valid DEM found for tile lat={lat} lon={lon}")

    if not tif_paths:
        raise RuntimeError("No TIF files found or downloaded.")
    logging.info(f"Total TIF files to process: {len(tif_paths)}")

    mosaic, transform = _create_reprojected_mosaic(tif_paths, TARGET_CRS, TARGET_RES_M)
    mosaic[mosaic == DST_NODATA] = np.nan
    
    # --- Load nodes for sampling AFTER mosaic is created ---
    logging.info(f"Loading nodes from {NODES_CSV} for sampling...")
    nodes = pd.read_csv(NODES_CSV, low_memory=False)
    cols = {c.lower(): c for c in nodes.columns}
    lat_col, lon_col, id_col = cols.get("latitude"), cols.get("longitude"), cols.get("node_id")
    if not all([lat_col, lon_col]): raise ValueError("CSV must contain 'latitude' and 'longitude'.")
    if id_col is None: nodes["node_id"] = np.arange(len(nodes), dtype=np.int64); id_col = "node_id"
    
    nodes[lat_col] = pd.to_numeric(nodes[lat_col], errors="coerce")
    nodes[lon_col] = pd.to_numeric(nodes[lon_col], errors="coerce")
    nodes.dropna(subset=[lat_col, lon_col], inplace=True)
    
    # Filter nodes to the same BBOX to ensure they are within the mosaic area
    m = (nodes[lat_col] >= USER_BBOX["lat_min"]) & (nodes[lat_col] <= USER_BBOX["lat_max"]) & \
        (nodes[lon_col] >= USER_BBOX["lon_min"]) & (nodes[lon_col] <= USER_BBOX["lon_max"])
    nodes = nodes.loc[m].reset_index(drop=True)
    logging.info(f"Found {len(nodes)} nodes within the specified BBOX to sample.")
    
    cell = abs(transform.a)
    transformer = Transformer.from_crs("EPSG:4269", TARGET_CRS, always_xy=True) # NOTE: Using 4269 (NAD83) often aligns better with infrastructure data
    
    out = pd.DataFrame({"node_id": nodes[id_col].to_numpy(np.int64)})
    n = len(nodes)

    for i0 in tqdm(range(0, n, NODES_PER_BATCH), desc="Sampling nodes"):
        # This is the correct sampling logic from your previous script
        i1 = min(i0 + NODES_PER_BATCH, n)
        chunk = nodes.iloc[i0:i1]
        xs, ys = transformer.transform(chunk[lon_col].to_numpy(), chunk[lat_col].to_numpy())
        rows, cols = rasterio.transform.rowcol(transform, xs, ys)
        rows, cols = np.array(rows), np.array(cols)

        h, w = mosaic.shape
        batch_len = i1 - i0
        elev, slope, aspect = (np.full(batch_len, np.nan, dtype=np.float32) for _ in range(3))
        tpi300, tri300 = (np.full(batch_len, np.nan, dtype=np.float32) for _ in range(2))
        tpi1k, tri1k, rel1k = (np.full(batch_len, np.nan, dtype=np.float32) for _ in range(3))

        for j, (r, c) in enumerate(zip(rows, cols)):
            try:
                half_w3 = 1
                if (half_w3 <= r < h - half_w3 and half_w3 <= c < w - half_w3):
                    z3 = mosaic[r - half_w3 : r + half_w3 + 1, c - half_w3 : c + half_w3 + 1]
                    elev[j] = z3[1, 1]
                    sd, ad = _horn_slope_aspect(z3, cell)
                    slope[j], aspect[j] = sd, ad

                half_w300 = WIN_300M // 2
                if (half_w300 <= r < h - half_w300 and half_w300 <= c < w - half_w300):
                    z11 = mosaic[r - half_w300 : r + half_w300 + 1, c - half_w300 : c + half_w300 + 1]
                    tpi, tri, _ = _tpi_tri_relief(z11)
                    tpi300[j], tri300[j] = tpi, tri

                half_w1k = WIN_1KM // 2
                if (half_w1k <= r < h - half_w1k and half_w1k <= c < w - half_w1k):
                    z33 = mosaic[r - half_w1k : r + half_w1k + 1, c - half_w1k : c + half_w1k + 1]
                    tpi, tri, rel = _tpi_tri_relief(z33)
                    tpi1k[j], tri1k[j] = tpi, tri
            except Exception as e:
                logging.warning(f"Error sampling at r={r}, c={c}: {e}")
        
        out.loc[i0:i1-1, "elev_m"] = elev
        out.loc[i0:i1-1, "slope_deg"] = slope
        out.loc[i0:i1-1, "aspect_deg"] = aspect
        out.loc[i0:i1-1, "tpi_300m"] = tpi300
        out.loc[i0:i1-1, "tri_300m"] = tri300
        out.loc[i0:i1-1, "tpi_1km"] = tpi1k
        out.loc[i0:i1-1, "tri_1km"] = tri1k
        out.loc[i0:i1-1, "relief_1km"] = rel1k
        
        logging.info(" | ".join([f"[Batch {i0}:{i1}) NaN stats",_nan_stats("elev_m", elev),_nan_stats("slope_deg", slope),]))
        gc.collect()

    out.to_parquet(PARQUET_PATH, index=False, compression=PARQUET_COMPRESSION)
    logging.info(f"Wrote {PARQUET_PATH}")
    
    if DEBUG_ROWS_TO_CSV > 0:
        out.head(min(DEBUG_ROWS_TO_CSV, len(out))).to_csv(DEBUG_CSV_PATH, index=False, float_format="%.3f")
        logging.info(f"Wrote debug sample CSV -> {DEBUG_CSV_PATH}")

    logging.info("Done.")

if __name__ == "__main__":
    main()
