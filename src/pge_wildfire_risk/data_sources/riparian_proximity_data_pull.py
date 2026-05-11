"""Build hydrography proximity covariates used by the public release."""

# -*- coding: utf-8 -*-
r"""
Riparian proximity per node (no GDAL):
- Queries NHD (flowlines + waterbodies) and NWI wetlands via ArcGIS REST
- Tiles the bbox (1x1 deg), paginates results, and computes nearest distances
- Outputs per-node metrics in meters (EPSG:3310)

Requires: requests, numpy, pandas, shapely>=2, pyproj, tqdm
"""

import os, math, json, time, logging
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry
from tqdm import tqdm
from shapely.geometry import shape as shp_from_geojson, Point, LineString, Polygon, MultiLineString, MultiPolygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union, nearest_points
from pyproj import Transformer

from repo_paths import artifact_dir, data_file

# ---------------- Config ----------------
NODES_CSV = str(data_file("clean_structure.csv"))
OUT_DIR = str(artifact_dir("hydro_wetlands"))
OUT_PARQUET = os.path.join(OUT_DIR, "riparian_proximity.parquet")

BBOX = dict(lon_min=-125.0, lon_max=-113.5, lat_min=32.0, lat_max=42.5)
TARGET_EPSG = 3310
TILE_DEG = 1.0
MAX_PAGE = 2000
SLEEP_BETWEEN = 0.15
TIMEOUT = (15, 180)

# Toggle wetlands while the service is down to avoid startup retries
USE_NWI = False

NHD_ROOTS = [
    "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer",
    "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer",
]
NWI_ROOTS = [
    "https://wetlandsfws.wim.usgs.gov/arcgis/rest/services/Wetlands/MapServer",
    "https://www.fws.gov/wetlands/arcgis/rest/services/Wetlands/MapServer",
]

BUF_THRESHOLDS_M = (30.0, 100.0)
DEBUG_ROWS_TO_CSV = 200
DEBUG_CSV_PATH = os.path.join(OUT_DIR, "riparian_debug_sample.csv")

# -----------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
LOG_FILE = os.path.join(OUT_DIR, "riparian_proximity.log")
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

def _sess() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "riparian-proximity/1.1",
        "Referer": "https://www.fws.gov/wetlands/data/mapper.html"
    })
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=0.7, status_forcelist=[429, 500, 502, 503, 504])))
    return s

def _tiles_from_nodes(nodes: pd.DataFrame, lat_col: str, lon_col: str) -> List[Tuple[float,float,float,float]]:
    lats = nodes[lat_col].to_numpy()
    lons = nodes[lon_col].to_numpy()
    lat_bins = np.unique(np.floor(lats / TILE_DEG).astype(int))
    lon_bins = np.unique(np.floor(lons / TILE_DEG).astype(int))
    tiles = []
    for la in lat_bins:
        for lo in lon_bins:
            if not (lo + TILE_DEG <= BBOX["lon_min"] or lo >= BBOX["lon_max"] or
                    la + TILE_DEG <= BBOX["lat_min"] or la >= BBOX["lat_max"]):
                tiles.append((lo, la, lo + TILE_DEG, la + TILE_DEG))
    return tiles

def _find_layer_ids(sess: requests.Session, root_url: str, want_names: List[str]) -> Dict[str,int]:
    out = {}
    try:
        r = sess.get(root_url, params={"f":"pjson"}, timeout=TIMEOUT)
        r.raise_for_status()
        layers = r.json().get("layers", [])
        for wn in want_names:
            for lyr in layers:
                name = (lyr.get("name") or "").lower()
                if wn.lower() in name:
                    out[wn] = int(lyr["id"]); break
    except Exception as e:
        logging.warning(f"Could not discover layers from {root_url}: {e}")
    return out

def _arcgis_query_geojson(sess: requests.Session, layer_url: str,
                          bbox: Tuple[float, float, float, float],
                          where: str = "1=1",
                          max_page: int = 2000) -> List[Dict]:
    xmin, ymin, xmax, ymax = map(float, bbox)
    params_base = {
        "where": where,
        "geometry": json.dumps({"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax, "spatialReference": {"wkid": 4326}}),
        "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
        "returnGeometry": "true", "outFields": "OBJECTID", "outSR": 4326, "f": "geojson"
    }
    feats: List[Dict] = []
    offset = 0
    while True:
        params = dict(params_base, resultRecordCount=int(max_page), resultOffset=int(offset))
        try:
            r = sess.get(f"{layer_url}/query", params=params, timeout=TIMEOUT)
            r.raise_for_status()
            js = r.json()
            page_feats = js.get("features", [])
            if not page_feats: break
            feats.extend(page_feats)
            if len(page_feats) < max_page or not js.get("exceededTransferLimit"): break
            offset += max_page
        except Exception as e:
            logging.warning(f"ArcGIS query failed for {layer_url}: {e}")
            break
    return feats

def _load_nodes() -> Tuple[pd.DataFrame, str, str, str]:
    nodes = pd.read_csv(NODES_CSV, low_memory=False)
    cols = {c.lower(): c for c in nodes.columns}
    lat_col, lon_col, id_col = cols.get("latitude"), cols.get("longitude"), cols.get("node_id")
    if not all([lat_col, lon_col]): raise ValueError("CSV must contain 'latitude' and 'longitude'.")
    if id_col is None: nodes["node_id"] = np.arange(len(nodes), dtype=np.int64); id_col = "node_id"
    nodes[lat_col] = pd.to_numeric(nodes[lat_col], errors="coerce")
    nodes[lon_col] = pd.to_numeric(nodes[lon_col], errors="coerce")
    nodes.dropna(subset=[lat_col, lon_col], inplace=True)
    m = (nodes[lat_col] >= BBOX["lat_min"]) & (nodes[lat_col] <= BBOX["lat_max"]) & \
        (nodes[lon_col] >= BBOX["lon_min"]) & (nodes[lon_col] <= BBOX["lon_max"])
    nodes = nodes.loc[m].reset_index(drop=True)
    return nodes, lat_col, lon_col, id_col

def _to_3310_points(lons: np.ndarray, lats: np.ndarray, tr: Transformer) -> List[Point]:
    xs, ys = tr.transform(lons, lats)  # x=lon, y=lat
    return [Point(x, y) for x, y in zip(xs, ys)]

def _project_geoms_3310(geoms: List, tr: Transformer) -> List:
    out = []
    for g in geoms:
        try:
            if g.is_empty: continue
            def _tx_coords(coords):
                lons, lats = zip(*coords)
                xs, ys = tr.transform(lons, lats)
                return list(zip(xs, ys))
            if isinstance(g, LineString): out.append(LineString(_tx_coords(g.coords)))
            elif isinstance(g, Polygon): out.append(Polygon(_tx_coords(g.exterior.coords), [_tx_coords(r.coords) for r in g.interiors]))
            elif isinstance(g, MultiLineString): out.append(MultiLineString([LineString(_tx_coords(p.coords)) for p in g.geoms]))
            elif isinstance(g, MultiPolygon): out.append(MultiPolygon([Polygon(_tx_coords(p.exterior.coords), [_tx_coords(r.coords) for r in p.interiors]) for p in g.geoms]))
        except Exception:
            continue
    return out

def main():
    sess = _sess()
    nodes, lat_col, lon_col, id_col = _load_nodes()
    logging.info(f"Loaded and filtered {len(nodes)} nodes in BBOX.")

    if os.path.exists(OUT_PARQUET):
        logging.info(f"Output file {OUT_PARQUET} already exists. Skipping.")
        return

    nhd_layers, nwi_layer = None, None
    nhd_base, nwi_base = None, None

    # NHD discovery
    for base in NHD_ROOTS:
        ids = _find_layer_ids(sess, base, want_names=["flowline", "waterbody"])
        if "flowline" in ids and "waterbody" in ids:
            nhd_layers, nhd_base = ids, base
            break
    if not nhd_layers:
        logging.warning("Could not find NHD Flowline/Waterbody layers.")
    else:
        logging.info(f"Found NHD layers at {nhd_base}")

    # NWI discovery (optional)
    if USE_NWI:
        for base in NWI_ROOTS:
            ids = _find_layer_ids(sess, base, want_names=["wetlands"])
            if "wetlands" in ids:
                nwi_layer, nwi_base = ids["wetlands"], base
                break
        if nwi_layer:
            logging.info(f"Found NWI layer at {nwi_base}")
        else:
            logging.warning("Could not find NWI wetlands layer. Skipping wetlands.")
    else:
        logging.info("USE_NWI=False: skipping wetlands queries.")

    tiles = _tiles_from_nodes(nodes, lat_col, lon_col)
    logging.info(f"Processing {len(tiles)} tiles based on node locations.")

    to3310 = Transformer.from_crs(4326, TARGET_EPSG, always_xy=True)
    dist_flow, dist_wbody, dist_wet = (np.full(len(nodes), np.nan, dtype="float32") for _ in range(3))

    for (xmin, ymin, xmax, ymax) in tqdm(tiles, desc="Processing Tiles"):
        eps = 1e-9
        m = (nodes[lon_col] >= xmin - eps) & (nodes[lon_col] < xmax + eps) & \
            (nodes[lat_col] >= ymin - eps) & (nodes[lat_col] < ymax + eps)
        if not m.any():
            continue

        idxs = np.where(m)[0]
        sub = nodes.iloc[idxs]
        pts3310 = _to_3310_points(sub[lon_col].to_numpy(), sub[lat_col].to_numpy(), to3310)

        # Fetch features in this tile
        flow_geoms, wbody_geoms, wet_geoms = [], [], []
        if nhd_layers:
            feats_flow = _arcgis_query_geojson(sess, f"{nhd_base}/{nhd_layers['flowline']}", (xmin, ymin, xmax, ymax))
            flow_geoms = [shp_from_geojson(f['geometry']) for f in feats_flow if f.get('geometry')]
            time.sleep(SLEEP_BETWEEN)
            feats_wbody = _arcgis_query_geojson(sess, f"{nhd_base}/{nhd_layers['waterbody']}", (xmin, ymin, xmax, ymax))
            wbody_geoms = [shp_from_geojson(f['geometry']) for f in feats_wbody if f.get('geometry')]
            time.sleep(SLEEP_BETWEEN)
        if USE_NWI and (nwi_layer is not None):
            feats_wet = _arcgis_query_geojson(sess, f"{nwi_base}/{nwi_layer}", (xmin, ymin, xmax, ymax))
            wet_geoms = [shp_from_geojson(f['geometry']) for f in feats_wet if f.get('geometry')]
            time.sleep(SLEEP_BETWEEN)

        # Project once
        flow_proj = _project_geoms_3310(flow_geoms, to3310)
        wbody_proj = _project_geoms_3310(wbody_geoms, to3310)
        wet_proj   = _project_geoms_3310(wet_geoms, to3310)

        # Build unions ONCE per tile (this was the bottleneck)
        merged_flow  = unary_union(flow_proj)  if flow_proj  else None
        merged_wbody = unary_union(wbody_proj) if wbody_proj else None
        merged_wet   = unary_union(wet_proj)   if wet_proj   else None

        # Compute distances for all points in this tile
        for k, pt in zip(idxs, pts3310):
            if merged_flow is not None:
                p1, p2 = nearest_points(pt, merged_flow)
                dist_flow[k] = float(p1.distance(p2))
            if merged_wbody is not None:
                p1, p2 = nearest_points(pt, merged_wbody)
                dist_wbody[k] = float(p1.distance(p2))
            if merged_wet is not None:
                p1, p2 = nearest_points(pt, merged_wet)
                dist_wet[k] = float(p1.distance(p2))

    out = pd.DataFrame({
        "node_id": nodes[id_col].to_numpy(np.int64),
        "dist_m_to_nhd_flowline": dist_flow,
        "dist_m_to_nhd_waterbody": dist_wbody,
        "dist_m_to_nwi_wetland": dist_wet,
    })
    out["riparian_proximity_m"] = out[["dist_m_to_nhd_flowline","dist_m_to_nhd_waterbody","dist_m_to_nwi_wetland"]].min(axis=1)

    for thr in BUF_THRESHOLDS_M:
        out[f"within_{int(thr)}m_riparian"] = (out["riparian_proximity_m"] <= thr).astype("Int8")

    out = out.astype({c: "float32" for c in out.columns if c.startswith("dist_") or c.startswith("riparian_")})

    out.to_parquet(OUT_PARQUET, index=False)
    logging.info(f"Wrote final output to {OUT_PARQUET}")

    if DEBUG_ROWS_TO_CSV > 0:
        out.head(min(DEBUG_ROWS_TO_CSV, len(out))).to_csv(DEBUG_CSV_PATH, index=False, float_format="%.2f")
        logging.info(f"Wrote debug sample of {min(DEBUG_ROWS_TO_CSV, len(out))} rows to {DEBUG_CSV_PATH}")

    logging.info("Done.")

if __name__ == "__main__":
    main()
