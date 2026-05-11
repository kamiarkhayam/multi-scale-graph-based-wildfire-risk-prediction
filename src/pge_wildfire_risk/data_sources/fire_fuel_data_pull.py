"""Build fuel-class covariates used by the public release."""

# -*- coding: utf-8 -*-
r"""
LANDFIRE fuels (FBFM13/FBFM40) via LFPS ImageServer -> per-node parquet.
- Discovers Landfire_LF*** ImageServers from https://lfps.usgs.gov/arcgis/rest
- Directly samples nodes via ImageServer/getSamples (nearest), in batches
Output parquet (long): node_id, product, release, fuel_code
"""

import os
import time
import json
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry
from tqdm import tqdm
import urllib3
urllib3.disable_warnings()
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("requests").setLevel(logging.CRITICAL)

from repo_paths import artifact_dir, data_file


# ---------------- You edit these ----------------
NODES_CSV = str(data_file("clean_structure.csv"))
LAT_COL, LON_COL, ID_COL = "latitude", "longitude", "node_id"

# Working bbox (lon/lat WGS84); tightened to nodes’ bbox inside.
BBOX = dict(lon_min=-125.0, lon_max=-113.5, lat_min=32.0, lat_max=42.5)

# Which releases/products. Leave RELEASES empty to use all discovered.
RELEASES: List[str] = []                   # e.g., ["LF250"]; empty -> all found
PRODUCTS: List[str]  = ["FBFM13","FBFM40"] # fuels layers

OUT_DIR = str(artifact_dir("landfire_fuels_nodes"))
PARQUET_PATH = os.path.join(OUT_DIR, "fuels_nodes_long.parquet")
PARQUET_COMPRESSION = "zstd"
# -----------------------------------------------

LFPS_ROOT = "https://lfps.usgs.gov/arcgis/rest/services"
TIMEOUT = (20, 180)
SLEEP = 0.0     # keep zero for speed; set small pause if throttled
CHUNK = 900    # points per request; tune 1000–5000

os.makedirs(OUT_DIR, exist_ok=True)
LOG_FILE = os.path.join(OUT_DIR, "lanfire_fuels_nodes.log")
logging.basicConfig(filename=LOG_FILE, level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
console = logging.StreamHandler(); console.setLevel(logging.INFO); console.setFormatter(logging.Formatter("%(message)s"))
logging.getLogger("").addHandler(console)

# ------------- HTTP & discovery -------------
def _sess() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "lfps-fuels-sampler/1.0"})
    s.mount("https://", HTTPAdapter(max_retries=Retry(
        total=5, backoff_factor=0.7, status_forcelist=[429,500,502,503,504]
    )))
    return s

def list_landfire_fuels_layers(sess: requests.Session) -> Dict[str, Dict[str, str]]:
    """
    Returns { 'LF250': {'FBFM13': <imgsrv_url>, 'FBFM40': <imgsrv_url>}, ... }
    by walking the LFPS services tree.
    """
    out: Dict[str, Dict[str, str]] = {}
    r = sess.get(f"{LFPS_ROOT}?f=pjson", timeout=TIMEOUT)
    r.raise_for_status()
    folders = (r.json() or {}).get("folders", [])
    for folder in folders:
        if not folder.lower().startswith("landfire_lf"):
            continue
        fr = sess.get(f"{LFPS_ROOT}/{folder}?f=pjson", timeout=TIMEOUT)
        if fr.status_code != 200:
            continue
        services = (fr.json() or {}).get("services", [])
        for svc in services:
            if svc.get("type") != "ImageServer":
                continue
            name = svc.get("name", "")  # often "US_250FBFM40"
            lname = name.lower()
            if "fbfm13" not in lname and "fbfm40" not in lname:
                continue
            release = folder.split("_")[-1]  # e.g., 'LF250'
            product = "FBFM13" if "fbfm13" in lname else "FBFM40"
            service_path = f"{folder}/{name}" if "/" not in name else name
            out.setdefault(release, {})[product] = f"{LFPS_ROOT}/{service_path}/ImageServer"
    return out

# ------------- Direct sampling via getSamples -------------
def sample_fuel_code(sess: requests.Session, img_url: str, lon: float, lat: float) -> float:
    """
    Query ImageServer/getSamples for one (lon,lat). Returns np.nan on failure/NoData.
    """
    params = {
        "f": "json",
        "geometryType": "esriGeometryPoint",
        "geometry": json.dumps({
            "x": float(lon),
            "y": float(lat),
            "spatialReference": {"wkid": 4326}
        }),
        "outSR": "4326",
        "returnFirstValueOnly": "true",
        "interpolation": "RSP_NearestNeighbor",
        "pixelSize": "30,30",   # ensure native sampling resolution
    }
    try:
        r = sess.get(f"{img_url}/getSamples", params=params, timeout=TIMEOUT)
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            logging.warning(f"getSamples error {data['error'].get('code')}: {data['error'].get('message')}")
            return np.nan
        samples = data.get("samples") or []
        if not samples:
            return np.nan
        v = samples[0].get("value")
        if v in (None, "", "NoData"):
            return np.nan
        try:
            return float(v)
        except (ValueError, TypeError):
            return np.nan
    except Exception as e:
        logging.warning(f"getSamples request failed at ({lat},{lon}): {e}")
        return np.nan

def sample_fuel_codes_batch(sess: requests.Session, img_url: str,
                            lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """
    Calls ImageServer/getSamples once for many points via esriGeometryMultipoint.
    Returns float32 array of same length, NaN when missing/NoData.
    Uses locationId to map results back to inputs (robust to drops/reordering).
    """
    out = np.full(len(lons), np.nan, dtype="float32")
    if len(lons) == 0:
        return out

    geometry = {
        "points": [[float(x), float(y)] for x, y in zip(lons, lats)],
        "spatialReference": {"wkid": 4326}
    }
    params = {
        "f": "json",
        "geometryType": "esriGeometryMultipoint",
        "geometry": json.dumps(geometry),
        "outSR": "4326",
        "returnFirstValueOnly": "true",
        "interpolation": "RSP_NearestNeighbor",
        "pixelSize": "30,30",
    }

    try:
        # USE POST to avoid enormous URLs and allow larger batches
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        r = sess.post(f"{img_url}/getSamples", data=params, headers=headers, timeout=TIMEOUT)
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            logging.warning(f"getSamples error {data['error'].get('code')}: {data['error'].get('message')}")
            return out
        samples = data.get("samples") or []
        # Map back by locationId (not by enumerate index)
        for s in samples:
            i = s.get("locationId")
            v = s.get("value")
            if i is None or not (0 <= i < len(out)) or v in (None, "", "NoData"):
                continue
            try:
                out[i] = float(v)
            except (ValueError, TypeError):
                pass
        return out
    except Exception as e:
        logging.warning(f"getSamples batch failed for {len(lons)} pts: {e}")
        return out

# Quick probe: test a layer on a few nodes; return True if any value found
def _probe_layer(sess, img_url, lon_arr, lat_arr, k=3) -> bool:
    k = min(k, len(lon_arr))
    if k == 0:
        return False
    vals = sample_fuel_codes_batch(sess, img_url, lon_arr[:k], lat_arr[:k])
    ok = np.isfinite(vals).any()
    if not ok:
        # fall back to a single-point probe just in case
        v = sample_fuel_code(sess, img_url, lon_arr[0], lat_arr[0])
        ok = np.isfinite(v)
    return ok

# ------------- Main -------------
def main():
    # Load & clean nodes
    nodes = pd.read_csv(NODES_CSV, low_memory=False)
    cols = {c.lower(): c for c in nodes.columns}
    lat_col = cols.get(LAT_COL.lower()); lon_col = cols.get(LON_COL.lower()); id_col = cols.get(ID_COL.lower(), ID_COL)
    if lat_col is None or lon_col is None:
        raise ValueError("CSV must contain 'latitude' and 'longitude'.")
    if id_col not in nodes.columns:
        nodes[ID_COL] = np.arange(len(nodes), dtype=np.int64); id_col = ID_COL

    nodes[lat_col] = pd.to_numeric(nodes[lat_col], errors="coerce")
    nodes[lon_col] = pd.to_numeric(nodes[lon_col], errors="coerce")
    nodes = nodes.dropna(subset=[lat_col, lon_col]).reset_index(drop=True)

    # Clip to working bbox
    m = ((nodes[lat_col] >= BBOX["lat_min"]) & (nodes[lat_col] <= BBOX["lat_max"]) &
         (nodes[lon_col] >= BBOX["lon_min"]) & (nodes[lon_col] <= BBOX["lon_max"]))
    nodes = nodes.loc[m].reset_index(drop=True)
    logging.info(f"Loaded {len(nodes):,} nodes within bbox.")

    sess = _sess()
    catalog = list_landfire_fuels_layers(sess)
    if not catalog:
        raise RuntimeError("Could not discover LANDFIRE fuels layers from LFPS (network or service issue).")

    # Show discovered services (useful once; remove if noisy)
    for rel, prods in catalog.items():
        for prod, url in prods.items():
            logging.info(f"Discovered: {rel} {prod} -> {url}")

    # Filter releases/products
    wanted = catalog if not RELEASES else {k: v for k, v in catalog.items() if k in RELEASES}
    if not wanted:
        raise RuntimeError(f"No matching releases among {list(catalog.keys())} for {RELEASES or 'ALL'}")

    all_rows = []

    lon_arr = nodes[lon_col].to_numpy(dtype=float, copy=False)
    lat_arr = nodes[lat_col].to_numpy(dtype=float, copy=False)

    # Deduplicate coordinates to reduce calls
    coords = np.round(np.c_[lon_arr, lat_arr], 6)  # ~0.1 m precision; adjust if needed
    uniq, inv = np.unique(coords, axis=0, return_inverse=True)
    uniq_lons, uniq_lats = uniq[:, 0], uniq[:, 1]

    for rel, products in wanted.items():
        for prod in PRODUCTS:
            img_url = products.get(prod)
            if not img_url:
                logging.info(f"[skip] {rel} has no {prod}")
                continue

            # Probe a few points; skip if the layer doesn’t return values here
            if not _probe_layer(sess, img_url, uniq_lons, uniq_lats, k=3):
                logging.info(f"[skip] {rel} {prod}: probe returned only NoData for this bbox.")
                continue

            logging.info(f"Sampling {prod} {rel} via batched getSamples...")
            uniq_vals = np.full(len(uniq_lons), np.nan, dtype="float32")

            # Chunked requests on unique coords
            nuniq = len(uniq_lons)
            for start in tqdm(range(0, nuniq, CHUNK), total=(nuniq + CHUNK - 1) // CHUNK, desc=f"{rel} {prod} sample"):
                end = min(start + CHUNK, nuniq)
                chunk_vals = sample_fuel_codes_batch(sess, img_url, uniq_lons[start:end], uniq_lats[start:end])
                uniq_vals[start:end] = chunk_vals
                if SLEEP:
                    time.sleep(SLEEP)

            # Map unique results back to all nodes
            vals = uniq_vals[inv]

            df = pd.DataFrame({
                "node_id": nodes[id_col].to_numpy(np.int64),
                "product": prod,
                "release": rel,
                "fuel_code": vals,
            })
            all_rows.append(df)

    if not all_rows:
        raise RuntimeError("Nothing sampled (all layers returned NoData for this bbox).")

    out = pd.concat(all_rows, ignore_index=True)
    out.to_parquet(PARQUET_PATH, index=False, compression=PARQUET_COMPRESSION)
    logging.info(f"Saved results to {PARQUET_PATH}")

if __name__ == "__main__":
    main()
