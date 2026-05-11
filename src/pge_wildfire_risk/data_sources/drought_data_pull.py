"""Build drought and hydrology covariates used by the public release."""

# -*- coding: utf-8 -*-
r"""
USDM weekly drought class per node (2007–2025) -> Parquet
- FINAL WORKING VERSION using GeoPandas for robust spatial joining.
"""

import os, io, sys, math, zipfile, shutil, logging
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, box
import requests
from tqdm import tqdm

from repo_paths import artifact_dir, data_dir

# ---------------- Config ----------------
DATA_DIR = data_dir()
OUT_DIR = artifact_dir("hazards_usdm")

NODES_CSV = DATA_DIR / "clean_structure.csv"
PARQUET_PATH = OUT_DIR / "usdm_weekly_nodes.parquet"
CACHE_ZIPS = OUT_DIR / "usdm_zips"
CACHE_UNZIPS = OUT_DIR / "usdm_unzipped"

# --- FIX: Added the missing configuration variable ---
PARQUET_COMPRESSION = "zstd"

START = "2007-01-01"
END   = "2025-09-02"

FILTER_TO_BBOX = dict(lat_min=24.0, lat_max=50.0, lon_min=-126.0, lon_max=-66.0)
REQUEST_TIMEOUT = (10, 120)

# Log and Cache Directories
OUT_DIR.mkdir(exist_ok=True)
CACHE_ZIPS.mkdir(exist_ok=True)
CACHE_UNZIPS.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(OUT_DIR / "usdm_weekly.log", mode='w'),
        logging.StreamHandler(sys.stdout),
    ],
)

# ---------------- Helpers ----------------
def _requests_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "usdm-weekly-nodes/2.0-geopandas"})
    return s

def _date_candidates() -> List[Tuple[pd.Timestamp, List[str]]]:
    tues = pd.date_range(START, END, freq="W-TUE")
    out = []
    for d in tues:
        cands = [d, d + pd.Timedelta(days=2), d + pd.Timedelta(days=1)]
        out.append((d.normalize(), [c.strftime("%Y%m%d") for c in cands]))
    return out

def _usdm_zip_url_patterns(yyyymmdd: str) -> List[str]:
    yr = yyyymmdd[:4]
    names = [f"USDM_{yyyymmdd}_M.zip", f"USDM_{yyyymmdd}.zip"]
    bases = [f"https://droughtmonitor.unl.edu/data/shapefiles_m/{yr}/", "https://droughtmonitor.unl.edu/data/shapefiles_m/"]
    return [base + nm for base in bases for nm in names]

def _get_zip_for_date(sess: requests.Session, yyyymmdd: str, cache_dir: Path) -> Optional[Path]:
    for url in _usdm_zip_url_patterns(yyyymmdd):
        dst = cache_dir / os.path.basename(url)
        if dst.exists(): return dst
        try:
            r = sess.get(url, stream=True, timeout=REQUEST_TIMEOUT)
            if r.status_code == 200 and "zip" in r.headers.get("Content-Type","").lower():
                with open(dst, "wb") as f:
                    shutil.copyfileobj(r.raw, f)
                logging.info(f"Downloaded {dst.name}")
                return dst
        except Exception as e:
            logging.warning(f"GET fail: {url} -> {e}")
    return None

def _unzip_if_needed(zip_path: Path, extract_root: Path) -> Path:
    outdir = extract_root / zip_path.stem
    if outdir.is_dir() and any(outdir.glob("*.shp")):
        return outdir
    if outdir.is_dir(): shutil.rmtree(outdir, ignore_errors=True)
    outdir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(outdir)
    return outdir

def _find_shp(dirpath: Path) -> Optional[Path]:
    for f in dirpath.glob(f"{dirpath.name.split('_M')[0]}.shp"):
        return f
    try:
        return next(dirpath.glob("*.shp"))
    except StopIteration:
        return None

# ---------------- Main ----------------
def main():
    nodes = pd.read_csv(NODES_CSV, low_memory=False)
    cols = {c.lower(): c for c in nodes.columns}
    lat_col, lon_col, id_col = cols.get("latitude"), cols.get("longitude"), cols.get("node_id")
    if not all([lat_col, lon_col]): raise ValueError("CSV needs 'latitude' and 'longitude'.")
    if id_col is None: nodes["node_id"] = np.arange(len(nodes), dtype=np.int64); id_col = "node_id"
    nodes = nodes.rename(columns={id_col: "node_id"})
    # --- ONLY ADDITION: carry through stable external id for downstream joins ---
    if "etgis_id" not in nodes.columns:
        raise ValueError("Expected 'etgis_id' in clean_structure.csv for stable joins.")
    # ---------------------------------------------------------------------------

    nodes = nodes.dropna(subset=[lat_col, lon_col]).copy()

    if FILTER_TO_BBOX:
        m = (nodes[lat_col] >= FILTER_TO_BBOX["lat_min"]) & (nodes[lat_col] <= FILTER_TO_BBOX["lat_max"]) & \
            (nodes[lon_col] >= FILTER_TO_BBOX["lon_min"]) & (nodes[lon_col] <= FILTER_TO_BBOX["lon_max"])
        nodes = nodes.loc[m].reset_index(drop=True)

    g_nodes = gpd.GeoDataFrame(
        nodes,
        geometry=[Point(xy) for xy in zip(nodes[lon_col], nodes[lat_col])],
        crs="EPSG:4326"
    )
    logging.info(f"Processing {len(g_nodes)} nodes.")

    date_sets = _date_candidates()
    sess = _requests_session()
    all_frames = []

    for target_date, tries in tqdm(date_sets, desc="Processing Weekly USDM Data"):
        shp_path = None
        for tag in tries:
            zip_path = _get_zip_for_date(sess, tag, CACHE_ZIPS)
            if zip_path:
                try:
                    unzip_dir = _unzip_if_needed(zip_path, CACHE_UNZIPS)
                    shp_path = _find_shp(unzip_dir)
                    if shp_path: break
                except Exception as e:
                    logging.warning(f"Failed to process zip for {tag}: {e}")

        if not shp_path:
            logging.warning(f"No valid shapefile found for week of {target_date.date()}")
            continue

        try:
            g_usdm = gpd.read_file(shp_path)

            dm_field = next((c for c in ["DM", "dm"] if c in g_usdm.columns), None)
            if dm_field is None:
                logging.warning(f"No DM field in {shp_path}"); continue

            raw = g_usdm[dm_field].astype(str).str.upper().str.strip()
            sev = pd.to_numeric(raw.str.replace("D", ""), errors="coerce").fillna(-1).astype("int8")
            g_usdm["dm_severity"] = sev

            joined = gpd.sjoin(
                g_nodes[["node_id", "etgis_id", "geometry"]],            # <--- keep etgis_id
                g_usdm[["dm_severity", "geometry"]],
                how="left",
                predicate="intersects"
            )

            joined["dm_severity"] = joined["dm_severity"].fillna(-1).astype("int8")
            joined["date"] = target_date

            # Keep a single row per node: choose the highest severity if multiple polygons intersect
            result_df = joined[["date", "node_id", "etgis_id", "dm_severity"]].copy()
            result_df = result_df.loc[result_df.groupby("node_id")["dm_severity"].idxmax()]

            all_frames.append(result_df)

        except Exception as e:
            logging.error(f"Failed to process {shp_path} with geopandas: {e}")
            continue

    if not all_frames:
        raise RuntimeError("No USDM data was processed.")

    logging.info("Concatenating all weekly data...")
    out = pd.concat(all_frames, ignore_index=True)

    dm_class_map = {-1: "None", 0: "D0", 1: "D1", 2: "D2", 3: "D3", 4: "D4"}
    out["dm_class"] = pd.Categorical(
        out["dm_severity"].map(dm_class_map),
        categories=["None", "D0", "D1", "D2", "D3", "D4"],
        ordered=True
    )

    out = out.sort_values(["date", "node_id"])

    out.to_parquet(PARQUET_PATH, index=False, compression=PARQUET_COMPRESSION)
    logging.info(f"Wrote {PARQUET_PATH} with {len(out):,} rows and {out['date'].nunique()} weeks.")

if __name__ == "__main__":
    main()
