"""Build socioeconomic context covariates used by the public release."""

# -*- coding: utf-8 -*-
r"""
Socioeconomic (ACS 5-year) per-node features, CA, 2009–2023
- FINAL WORKING VERSION (fast grid prefilter for point-in-polygon)
"""

import os, io, time, zipfile, logging, tempfile
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import urllib3
import shapefile  # pyshp
from shapely.geometry import shape as shp_from_geojson, Point
from shapely.strtree import STRtree  # kept import; not used by the grid path
from tqdm import tqdm
from math import floor

from repo_paths import artifact_dir, data_file

# -------------------- CONFIG --------------------
NODES_CSV = str(data_file("clean_structure.csv"))
LAT_COL, LON_COL = "latitude", "longitude"
BBOX = dict(lat_min=32.0, lat_max=42.5, lon_min=-125.0, lon_max=-113.5)

OUT_DIR = str(artifact_dir("soc_econ_nodes"))
OUT_PARQUET = os.path.join(OUT_DIR, "soc_econ_nodes_long.parquet")
os.makedirs(OUT_DIR, exist_ok=True)

CENSUS_API_KEY = "87be7a1b3c363f2bbeabb1c32c0af35b36b9fef6"

ACS_YEARS_BG = list(range(2013, 2024))
ACS_YEARS_TRACT = list(range(2009, 2013))
STATE_FIPS = "06"

ACS_VARS = ["B01003_001E", "B19013_001E", "B17001_001E", "B17001_002E"]
TIGER_2010_BG_URL    = "https://www2.census.gov/geo/tiger/TIGER2010/BG/2010/tl_2010_06_bg10.zip"
TIGER_2010_TRACT_URL = "https://www2.census.gov/geo/tiger/TIGER2010/TRACT/2010/tl_2010_06_tract10.zip"

LOG_FILE = os.path.join(OUT_DIR, "soc_econ_nodes.log")
logging.basicConfig(filename=LOG_FILE, filemode='w', level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
console = logging.StreamHandler()
console.setLevel(logging.INFO)
console.setFormatter(logging.Formatter("%(message)s"))
logging.getLogger("").addHandler(console)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# -------------------- HTTP --------------------
def _sess() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "acs-node-features/1.5-final"})
    s.mount("https://", HTTPAdapter(max_retries=Retry(
        total=5, connect=3, read=3, backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504]
    )))
    return s

def _download_unzip_shp(sess: requests.Session, url: str, workdir: str) -> str:
    logging.info(f"Downloading {os.path.basename(url)}")
    r = sess.get(url, timeout=(20, 180), verify=False)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        zf.extractall(workdir)
    shp = next((os.path.join(workdir, n) for n in os.listdir(workdir) if n.lower().endswith(".shp")), None)
    if not shp: raise RuntimeError(f"No .shp found in {url}")
    return shp

# -------------------- GEOMETRY --------------------
def _read_polys_and_ids(shp_path: str, id_field_candidates: List[str]) -> Tuple[List, List[str]]:
    rdr = shapefile.Reader(shp_path)
    fields = [f[0] for f in rdr.fields[1:]]
    id_field = next((c for c in id_field_candidates if c in fields), None)
    if id_field is None: raise RuntimeError(f"ID field not found in {shp_path}. Fields: {fields}")
    id_field_index = fields.index(id_field)

    geoms, ids = [], []
    for sr in tqdm(rdr.shapeRecords(), desc=f"Reading {os.path.basename(shp_path)}"):
        try:
            geom = shp_from_geojson(sr.shape.__geo_interface__)
            ids.append(str(sr.record[id_field_index]))
            geoms.append(geom)
        except Exception:
            continue
    return geoms, ids

# Robust point-in-polygon predicate (handles invalid polygons)
def _make_valid_geom(g):
    try:
        from shapely.validation import make_valid
        return make_valid(g)
    except Exception:
        try:
            return g.buffer(0)
        except Exception:
            return g

def _safe_covers(g, pt):
    try:
        return g.covers(pt)
    except Exception:
        vg = _make_valid_geom(g)
        try:
            return vg.covers(pt)
        except Exception:
            return False

# --- Fast uniform grid prefilter (no STRtree) ---
def _build_bbox_grid(geoms, cell_deg=0.05, extent=None):
    """
    Build a spatial hash: grid cell -> list of polygon indices.
    cell_deg=0.05 ~ 5–6 km in CA; adjust if needed.
    extent: (minx, miny, maxx, maxy); if None, computed from geoms.
    """
    if extent is None:
        minx = min(g.bounds[0] for g in geoms)
        miny = min(g.bounds[1] for g in geoms)
        maxx = max(g.bounds[2] for g in geoms)
        maxy = max(g.bounds[3] for g in geoms)
    else:
        minx, miny, maxx, maxy = extent

    inv = 1.0 / cell_deg
    grid = {}
    for i, g in enumerate(geoms):
        bx0, by0, bx1, by1 = g.bounds
        ix0 = floor((bx0 - minx) * inv); ix1 = floor((bx1 - minx) * inv)
        iy0 = floor((by0 - miny) * inv); iy1 = floor((by1 - miny) * inv)
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                grid.setdefault((ix, iy), []).append(i)
    return grid, (minx, miny, maxx, maxy), cell_deg

def _point_in_poly_map(nodes: pd.DataFrame, geoms: List, ids: List[str],
                       cell_deg: float = 0.05) -> pd.Series:
    """
    Fast point-in-polygon via grid prefilter + exact check.
    Uses covers() so boundary points count.
    """
    # Optional one-time cleaning for robustness
    geoms = [_make_valid_geom(g) for g in geoms]

    # Use known CA extent to keep grid compact
    extent = (BBOX["lon_min"], BBOX["lat_min"], BBOX["lon_max"], BBOX["lat_max"])
    grid, (minx, miny, _, _), step = _build_bbox_grid(geoms, cell_deg=cell_deg, extent=extent)
    inv = 1.0 / step

    out = [None] * len(nodes)
    # 3x3 neighborhood around the point's cell to catch border cases
    neigh = [(-1,-1), (0,-1), (1,-1),
             (-1, 0), (0, 0), (1, 0),
             (-1, 1), (0, 1), (1, 1)]

    for idx, row in tqdm(nodes.iterrows(), total=len(nodes), desc="Matching nodes to areas (grid)"):
        x, y = row[LON_COL], row[LAT_COL]
        ix = floor((x - minx) * inv); iy = floor((y - miny) * inv)
        pt = Point(x, y)

        cand_idxs = []
        for dx, dy in neigh:
            cand_idxs.extend(grid.get((ix + dx, iy + dy), []))
        if len(cand_idxs) > 1:
            cand_idxs = list(dict.fromkeys(cand_idxs))  # cheap de-dup

        pid = None
        for gi in cand_idxs:
            g = geoms[gi]
            if _safe_covers(g, pt):
                pid = ids[gi]
                break
        out[idx] = pid

    return pd.Series(out, index=nodes.index, dtype="string")

# --- FINAL FIX: This function now correctly finds 'etgis_id' ---
def _nodes_df(nodes_csv: str) -> pd.DataFrame:
    df = pd.read_csv(nodes_csv, low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    
    lat_orig = cols.get(LAT_COL.lower())
    lon_orig = cols.get(LON_COL.lower())
    # Look for 'node_id' first, then fall back to 'etgis_id'
    id_orig = cols.get('node_id') or cols.get('etgis_id')
    
    if not all([lat_orig, lon_orig, id_orig]):
        raise ValueError("CSV must have 'latitude', 'longitude', and either 'node_id' or 'etgis_id'.")
    
    df = df[[id_orig, lat_orig, lon_orig]].rename(columns={
        id_orig: 'node_id',
        lat_orig: LAT_COL,
        lon_orig: LON_COL
    })
    
    df[LAT_COL] = pd.to_numeric(df[LAT_COL], errors="coerce")
    df[LON_COL] = pd.to_numeric(df[LON_COL], errors="coerce")
    df = df.dropna(subset=[LAT_COL, LON_COL]).reset_index(drop=True)
    
    m = ((df[LAT_COL] >= BBOX["lat_min"]) & (df[LAT_COL] <= BBOX["lat_max"]) &
         (df[LON_COL] >= BBOX["lon_min"]) & (df[LON_COL] <= BBOX["lon_max"]))
    df = df.loc[m].reset_index(drop=True)
    
    logging.info(f"Nodes in bbox: {len(df)}")
    return df

# -------------------- Census API helpers --------------------
def _census_get_json(sess: requests.Session, url: str, params: Dict) -> List[List[str]]:
    r = sess.get(url, params=params, timeout=(10, 120), verify=False)
    if "json" in r.headers.get("Content-Type","").lower():
        return r.json()
    elif "Invalid Key" in r.text:
        raise RuntimeError("Census API key is invalid or not activated. Please verify it.")
    else:
        r.raise_for_status()
        raise RuntimeError(f"Census API returned non-JSON response: {r.text[:200]}")

def _compose_bg_geoid(row: Dict[str,str]) -> str:
    return f"{row['state']}{row['county']}{row['tract']}{row['block group']}"

def _compose_tract_geoid(row: Dict[str,str]) -> str:
    return f"{row['state']}{row['county']}{row['tract']}"

def _fetch_acs_bg_ca(sess: requests.Session, year: int, api_key: str | None) -> pd.DataFrame:
    base = f"https://api.census.gov/data/{year}/acs/acs5"
    p = {"get":"NAME", "for":"county:*", "in":f"state:{STATE_FIPS}"}
    if api_key: p["key"] = api_key
    js = _census_get_json(sess, base, p)
    counties = [row[-1] for row in js[1:]]

    var_clause = ",".join(ACS_VARS)
    rows = []
    for c in tqdm(counties, desc=f"ACS {year} BG counties"):
        q = {"get": f"NAME,{var_clause}", "for": "block group:*", "in": f"state:{STATE_FIPS} county:{c}"}
        if api_key: q["key"] = api_key
        js2 = _census_get_json(sess, base, q)
        hdr = js2[0]
        for r in js2[1:]:
            rows.append(dict(zip(hdr, r)))
        time.sleep(0.12)

    df = pd.DataFrame(rows)
    df["geoid_bg"] = df.apply(_compose_bg_geoid, axis=1)
    for v in ACS_VARS:
        df[v] = pd.to_numeric(df.get(v), errors="coerce")
    denom = df["B17001_001E"].replace({0: np.nan})
    df["poverty_rate"] = (df["B17001_002E"] / denom * 100.0)
    df = df.rename(columns={"B01003_001E":"pop_total","B19013_001E":"mhi"})
    return df[["geoid_bg","pop_total","mhi","poverty_rate"]]

def _fetch_acs_tract_ca(sess: requests.Session, year: int, api_key: str | None) -> pd.DataFrame:
    base = f"https://api.census.gov/data/{year}/acs/acs5"
    var_clause = ",".join(ACS_VARS)
    p = {"get": f"NAME,{var_clause}", "for": "tract:*", "in": f"state:{STATE_FIPS}"}
    if api_key: p["key"] = api_key
    js = _census_get_json(sess, base, p)
    df = pd.DataFrame(js[1:], columns=js[0])
    
    df["geoid_tract"] = df.apply(_compose_tract_geoid, axis=1)
    for v in ACS_VARS:
        df[v] = pd.to_numeric(df.get(v), errors="coerce")
    denom = df["B17001_001E"].replace({0: np.nan})
    df["poverty_rate"] = (df["B17001_002E"] / denom * 100.0)
    df = df.rename(columns={"B01003_001E":"pop_total","B19013_001E":"mhi"})
    return df[["geoid_tract","pop_total","mhi","poverty_rate"]]

# -------------------- MAIN --------------------
def main():
    if os.path.exists(OUT_PARQUET):
        logging.info(f"Exists -> {OUT_PARQUET} (skipping)"); return

    sess = _sess()
    nodes = _nodes_df(NODES_CSV)

    with tempfile.TemporaryDirectory() as tmp:
        shp_bg10 = _download_unzip_shp(sess, TIGER_2010_BG_URL, os.path.join(tmp, "bg2010"))
        geoms_bg, ids_bg = _read_polys_and_ids(shp_bg10, ["GEOID10"])
        nodes["geoid_bg"] = _point_in_poly_map(nodes, geoms_bg, ids_bg, cell_deg=0.05)

        shp_tr10 = _download_unzip_shp(sess, TIGER_2010_TRACT_URL, os.path.join(tmp, "tract2010"))
        geoms_tr, ids_tr = _read_polys_and_ids(shp_tr10, ["GEOID10"])
        nodes["geoid_tract"] = _point_in_poly_map(nodes, geoms_tr, ids_tr, cell_deg=0.05)

    parts = []
    for yr in ACS_YEARS_TRACT:
        df_t = _fetch_acs_tract_ca(sess, yr, CENSUS_API_KEY or None)
        out = nodes.merge(df_t, left_on="geoid_tract", right_on="geoid_tract", how="left")
        out.insert(1, "year", yr)
        out["geoid"] = out["geoid_tract"]
        parts.append(out)

    for yr in ACS_YEARS_BG:
        df_b = _fetch_acs_bg_ca(sess, yr, CENSUS_API_KEY or None)
        out = nodes.merge(df_b, left_on="geoid_bg", right_on="geoid_bg", how="left")
        out.insert(1, "year", yr)
        out["geoid"] = out["geoid_bg"]
        parts.append(out)

    longdf = pd.concat(parts, ignore_index=True)
    
    final_cols = ["node_id", "year", "pop_total", "mhi", "poverty_rate", "geoid", "latitude", "longitude"]
    longdf = longdf.drop(columns=[c for c in longdf.columns if c not in final_cols])
    
    longdf.to_parquet(OUT_PARQUET, index=False, compression="zstd")
    logging.info(f"Wrote {OUT_PARQUET}")
    logging.info("Done.")

if __name__ == "__main__":
    main()
