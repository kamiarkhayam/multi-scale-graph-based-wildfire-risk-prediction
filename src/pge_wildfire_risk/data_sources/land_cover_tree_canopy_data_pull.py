"""Build land-cover and canopy covariates used by the public release."""

# -*- coding: utf-8 -*-
r"""
Annual NLCD Land Cover + NLCD Tree Canopy Cover -> per-node yearly parquet

- Years:
    Land Cover (MRLC Annual NLCD): 2007–2024
    Tree Canopy Cover (USFS NLCD TCC WGS84): 2007–2023
- Input nodes CSV: must have latitude, longitude (node_id optional)
- Output: one Parquet per year with columns:
    year, node_id, nlcd_landcover, tcc_percent, source_landcover, source_tcc

Notes:
- Opens GeoTIFFs directly inside the ZIP via rasterio's "zip://" (no large extracts).
- Samples nodes in batches to bound RAM; by default we sample ALL nodes in one pass.
- Deletes ZIPs right after each dataset is sampled for that year.
- If a URL/year is missing/unavailable, that column is left NaN for that year.
"""

import os
import sys
import zipfile
import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry
import rasterio
from pyproj import Transformer

from repo_paths import artifact_dir, data_file

# ---------------- Config ----------------
NODES_CSV = str(data_file("clean_structure.csv"))

OUT_DIR = str(artifact_dir("nlcd_static_yearly_ca"))
LOG_FILE = os.path.join(OUT_DIR, "nlcd_static_yearly.log")
PER_YEAR_PARQUET = os.path.join(OUT_DIR, "nlcd_static_CA_{year}.parquet")
PARQUET_COMPRESSION = "zstd"  # or "snappy"

# Set to None to auto-use ALL nodes after loading (good on 32 GB RAM)
POINTS_PER_BATCH = None

# Download cache (ZIPs land here temporarily)
CACHE_DIR = os.path.join(OUT_DIR, "cache")

# Years to process
LC_YEARS = list(range(2007, 2025))   # 2007..2024 inclusive
TCC_YEARS = list(range(2007, 2024))  # 2007..2023 inclusive

# Verified URL patterns (from your successful checks)
def lc_url(year: int) -> str:
    return f"https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_{year}_CU_C1V1.zip"

def tcc_url(year: int) -> str:
    # USFS WGS84 mosaics (v2023-5)
    return f"https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/v2023-5/nlcd_tcc_CONUS_{year}_v2023-5_wgs84.zip"

USER_AGENT = "nlcd-tcc-downloader/1.0 (Python requests + rasterio)"
# ---------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
console = logging.StreamHandler(sys.stdout)
console.setLevel(logging.INFO)
console.setFormatter(logging.Formatter("%(message)s"))
logging.getLogger("").addHandler(console)

# Robust HTTP session
def _session() -> requests.Session:
    sess = requests.Session()
    retries = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET"],
    )
    sess.mount("https://", HTTPAdapter(max_retries=retries))
    sess.headers.update({"User-Agent": USER_AGENT})
    return sess

# ---- Nodes loading (case-insensitive columns) ----
def load_nodes(csv_path: str) -> Tuple[pd.DataFrame, str, str, str]:
    nodes = pd.read_csv(csv_path, low_memory=False)
    cols_lower = {c.lower(): c for c in nodes.columns}
    lat_col = cols_lower.get("latitude")
    lon_col = cols_lower.get("longitude")
    id_col  = cols_lower.get("node_id")
    if lat_col is None or lon_col is None:
        raise ValueError("CSV must contain 'latitude' and 'longitude' columns (any case).")
    if id_col is None:
        nodes["node_id"] = np.arange(len(nodes), dtype=np.int64)
        id_col = "node_id"

    nodes[lat_col] = pd.to_numeric(nodes[lat_col], errors="coerce")
    nodes[lon_col] = pd.to_numeric(nodes[lon_col], errors="coerce")
    if nodes[lat_col].isna().any() or nodes[lon_col].isna().any():
        raise ValueError("Latitude/longitude contain non-numeric values after coercion.")

    return nodes, lat_col, lon_col, id_col

# ---- Download helpers ----
def download_zip(sess: requests.Session, url: str, dst_path: str) -> bool:
    """Stream a URL to dst_path; returns True on success."""
    try:
        with sess.get(url, stream=True, timeout=(10, 300)) as r:
            if r.status_code != 200:
                logging.warning(f"GET {url} -> status {r.status_code}")
                return False
            total = int(r.headers.get("Content-Length", "0"))
            tmp = dst_path + ".part"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp, dst_path)
            size = os.path.getsize(dst_path)
            if total and size != total:
                logging.warning(f"Size mismatch for {url}: got {size}, expected {total}")
            return True
    except Exception as e:
        logging.exception(f"Download failed: {url} -> {e}")
        return False

def pick_tif_in_zip(zip_path: str, prefer_substrings: Optional[List[str]] = None) -> Optional[str]:
    """
    Return inner path to a .tif inside the zip.
    Preference: any filename containing one of prefer_substrings (case-insensitive).
    Else: the largest .tif file.
    Returns inner path string suitable for 'zip://{zip_path}!{inner}'.
    """
    with zipfile.ZipFile(zip_path, "r") as z:
        tifs = [zi for zi in z.infolist() if zi.filename.lower().endswith(".tif")]
        if not tifs:
            return None
        if prefer_substrings:
            lowered = [s.lower() for s in prefer_substrings]
            for zi in tifs:
                name = zi.filename.lower()
                if any(s in name for s in lowered):
                    return zi.filename
        # fallback: largest tif
        tifs.sort(key=lambda x: x.file_size, reverse=True)
        return tifs[0].filename

def open_raster_in_zip(zip_path: str, inner_tif: str):
    vsi = f"zip://{os.path.abspath(zip_path)}!{inner_tif}"
    return rasterio.open(vsi)

# ---- Sampling ----
def sample_points(ds, lons: np.ndarray, lats: np.ndarray, batch: int) -> np.ndarray:
    """
    Sample single-band raster at given lon/lat (EPSG:4326) with minimal Python overhead.
    Uses NumPy coord blocks and streams results into a preallocated array (no big lists).
    """
    crs_ds = ds.crs
    if crs_ds is None:
        raise RuntimeError("Dataset has no CRS.")
    if str(crs_ds).upper() in ("EPSG:4326", "WGS84", "OGC:CRS84"):
        xs, ys = lons, lats
    else:
        transformer = Transformer.from_crs("EPSG:4326", crs_ds, always_xy=True)
        xs, ys = transformer.transform(lons, lats)

    n = lons.shape[0]
    values = np.empty(n, dtype=np.float32)
    values.fill(np.nan)
    nod = ds.nodata

    step = int(batch) if batch and batch > 0 else n
    for i0 in range(0, n, step):
        i1 = min(i0 + step, n)
        coords_block = np.column_stack((xs[i0:i1], ys[i0:i1]))  # shape (m, 2)
        k = 0
        for pix in ds.sample(coords_block):
            v = float(pix[0])
            if nod is not None and v == nod:
                v = np.nan
            values[i0 + k] = np.float32(v)
            k += 1

    return values

# ---- Year processing ----
def process_year(year: int, nodes: pd.DataFrame, lat_col: str, lon_col: str, id_col: str, batch: int):
    """
    For the given year, download Land Cover and TCC ZIPs (if available),
    sample values at node coordinates, and write one Parquet:
    columns: year, node_id, nlcd_landcover, tcc_percent, source_landcover, source_tcc
    """
    out_path = PER_YEAR_PARQUET.format(year=year)
    if os.path.exists(out_path):
        logging.info(f"[{year}] Exists -> {out_path} (skipping)")
        return

    sess = _session()

    # Prebuild frame
    out = pd.DataFrame({
        "year": np.repeat(year, len(nodes)),
        "node_id": nodes[id_col].to_numpy(np.int64),
        "nlcd_landcover": np.full(len(nodes), np.nan, dtype=np.float32),
        "tcc_percent": np.full(len(nodes), np.nan, dtype=np.float32),
        "source_landcover": pd.Series([None]*len(nodes), dtype="object"),
        "source_tcc": pd.Series([None]*len(nodes), dtype="object"),
    })

    # Land Cover
    lc_done = False
    if year in LC_YEARS:
        url = lc_url(year)
        lc_zip = os.path.join(CACHE_DIR, f"LC_{year}.zip")
        logging.info(f"[{year}] LandCover -> {url}")
        if download_zip(sess, url, lc_zip):
            try:
                inner = pick_tif_in_zip(lc_zip, prefer_substrings=["LndCov", "LandCover", "landcover", str(year)])
                if inner is None:
                    raise RuntimeError("No .tif in Land Cover zip")
                with open_raster_in_zip(lc_zip, inner) as ds:
                    vals = sample_points(ds, nodes[lon_col].to_numpy(), nodes[lat_col].to_numpy(), batch)
                out["nlcd_landcover"] = vals
                out["source_landcover"] = os.path.basename(lc_zip)
                lc_done = True
            except Exception as e:
                logging.exception(f"[{year}] LandCover sampling failed: {e}")
        else:
            logging.warning(f"[{year}] LandCover download failed")

        # cleanup
        try:
            if os.path.exists(lc_zip):
                os.remove(lc_zip)
        except Exception:
            pass

    # TCC
    tcc_done = False
    if year in TCC_YEARS:
        url = tcc_url(year)
        tcc_zip = os.path.join(CACHE_DIR, f"TCC_{year}.zip")
        logging.info(f"[{year}] TCC -> {url}")
        if download_zip(sess, url, tcc_zip):
            try:
                inner = pick_tif_in_zip(tcc_zip, prefer_substrings=[str(year), "tcc", "canopy"])
                if inner is None:
                    raise RuntimeError("No .tif in TCC zip")
                with open_raster_in_zip(tcc_zip, inner) as ds:
                    vals = sample_points(ds, nodes[lon_col].to_numpy(), nodes[lat_col].to_numpy(), batch)
                # TCC valid 0..100; 254/255 = non-area/background -> NaN
                vals = vals.astype(np.float32)
                bad = (vals >= 254) | (vals < 0) | (vals > 100)
                vals[bad] = np.nan
                out["tcc_percent"] = vals
                out["source_tcc"] = os.path.basename(tcc_zip)
                tcc_done = True
            except Exception as e:
                logging.exception(f"[{year}] TCC sampling failed: {e}")
        else:
            logging.warning(f"[{year}] TCC download failed")

        # cleanup
        try:
            if os.path.exists(tcc_zip):
                os.remove(tcc_zip)
        except Exception:
            pass

    # Report and write
    n_nodes = len(nodes)
    lc_ok = int(np.isfinite(out["nlcd_landcover"]).sum()) if lc_done else 0
    tcc_ok = int(np.isfinite(out["tcc_percent"]).sum()) if tcc_done else 0
    logging.info(f"[{year}] Samples: LandCover {lc_ok}/{n_nodes}, TCC {tcc_ok}/{n_nodes}")

    # Tight dtypes for disk
    out["nlcd_landcover"] = pd.Series(out["nlcd_landcover"]).astype("Float32")  # keep NaN
    out["tcc_percent"]    = pd.Series(out["tcc_percent"]).astype("Float32")

    out.to_parquet(out_path, index=False, compression=PARQUET_COMPRESSION)
    logging.info(f"[{year}] Wrote {out_path}")

def run_all_years():
    nodes, lat_col, lon_col, id_col = load_nodes(NODES_CSV)
    # Decide batch size AFTER nodes are known
    batch = len(nodes) if (POINTS_PER_BATCH is None or POINTS_PER_BATCH <= 0) else int(POINTS_PER_BATCH)
    logging.info(f"Loaded nodes: {len(nodes)} (lat={lat_col}, lon={lon_col}, id={id_col})")
    logging.info(f"Sampling batch size: {batch}  (set POINTS_PER_BATCH=None to auto-use all nodes)")
    logging.info(f"Output dir: {OUT_DIR}")
    logging.info(f"Cache dir:  {CACHE_DIR}")

    years = sorted(set(LC_YEARS) | set(TCC_YEARS))
    for y in years:
        process_year(y, nodes, lat_col, lon_col, id_col, batch)

if __name__ == "__main__":
    run_all_years()
