"""Build lightning covariates used by the public release."""

# -*- coding: utf-8 -*-
"""
Lightning (NLDN bulk tiles 2007–2017) + GLM L2 LCFA (2018–2025)
-> Hourly node features -> Parquet per month.

Key fixes:
- Robust NLDN CSV reader (handles commented headers; forced names).
- Faster NLDN hourly path: compute per-day per-node once, replicate to its hours.
- Fix pandas TypeError by using .normalize() for day grouping instead of astype("datetime64[D]").

+ Additions:
- GLM "canary" peek per hour to skip empty hours quickly. (Stratified across hour)
- Parallel GLM per-file reads when activity is detected.
- Resume: scan OUT_DIR for existing parquet shards and continue from the last processed hour.

Outputs (per hour row):
  - date (UTC hour), node_id
  - swdi_tile_cg_count            (NLDN DAILY tile CG count repeated per hour; 2007–2017)
  - glm_flash_count_r1km          (GLM flashes within 1 km; hourly; 2018–2025)
  - glm_flash_count_r2km
  - glm_flash_count_r10km
  - glm_nearest_flash_km
  - source                        ("NLDN_BULK" or "GLM_L2")
"""

import os
import re
import gc
import logging
import warnings
import tempfile
import shutil
from typing import Tuple, Dict, List, Optional

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm
from sklearn.neighbors import BallTree

import requests
import s3fs  # pip install s3fs
from concurrent.futures import ThreadPoolExecutor, as_completed

from repo_paths import artifact_dir, data_file

# ---------------- Config ----------------
START = pd.Timestamp("2007-01-01")
END   = pd.Timestamp("2025-04-30")

# California-ish bbox
BBOX = dict(lat_min=32.0, lat_max=42.5, lon_min=-125.0, lon_max=-113.5)
BBOX_PAD = 0.5  # <-- broadened pad for GLM bbox mask (was 0.2)

# Nodes
NODES_CSV = str(data_file("clean_structure.csv"))

# Output
OUT_DIR = str(artifact_dir("lightning_daily_ca"))
MISSING_LOG = os.path.join(OUT_DIR, "missing_hours.txt")
PARQUET_COMPRESSION = "zstd"

# NLDN (SWDI bulk) years
NLDN_START = pd.Timestamp("2007-01-01")
NLDN_END   = pd.Timestamp("2017-12-31")
NLDN_BASE  = "https://www.ncei.noaa.gov/pub/data/swdi/database-csv/v2"
NLDN_CACHE_DIR = os.path.join(OUT_DIR, "nldn_cache")

# GLM (GOES-17 West: 2018–2022; GOES-18 West: 2023–present)
GLM_START  = pd.Timestamp("2018-01-01")
GOES17_BUCKET = "s3://noaa-goes17/GLM-L2-LCFA"
GOES18_BUCKET = "s3://noaa-goes18/GLM-L2-LCFA"

# Limit how many 2-min GLM files we read per HOUR (30 files per full hour). None = all.
GLM_FILE_LIMIT = None

# Radii (km) for GLM counts
R_KM = (1.0, 2.0, 10.0)

# GLM acceleration knobs
CANARY_N = 5           # peek this many files per hour; skip hour if 0 hits (now stratified)
MAX_WORKERS = 12       # parallel file downloads/reads when canary finds hits

# ---------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(NLDN_CACHE_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------- Logging ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

# ---------------- Nodes ----------------
nodes = pd.read_csv(NODES_CSV, low_memory=False)
cols_lower = {c.lower(): c for c in nodes.columns}
lat_col = cols_lower.get("latitude")
lon_col = cols_lower.get("longitude")
id_col  = cols_lower.get("node_id")
if lat_col is None or lon_col is None:
    raise ValueError("CSV must contain 'latitude' and 'longitude' (any case).")
if id_col is None:
    nodes["node_id"] = np.arange(len(nodes), dtype=np.int64)
    id_col = "node_id"

nodes[lat_col] = pd.to_numeric(nodes[lat_col], errors="coerce")
nodes[lon_col] = pd.to_numeric(nodes[lon_col], errors="coerce")
if nodes[lat_col].isna().any() or nodes[lon_col].isna().any():
    raise ValueError("Latitude/longitude contain non-numeric values after coercion.")

# Restrict to bbox
mask = (
    (nodes[lat_col] >= BBOX["lat_min"]) & (nodes[lat_col] <= BBOX["lat_max"]) &
    (nodes[lon_col] >= BBOX["lon_min"]) & (nodes[lon_col] <= BBOX["lon_max"])
)
nodes = nodes.loc[mask].reset_index(drop=True)
logging.info(f"Nodes in bbox: {len(nodes):,}")

node_ids  = nodes[id_col].to_numpy(np.int64)
node_lats = nodes[lat_col].to_numpy(np.float64)
node_lons = nodes[lon_col].to_numpy(np.float64)

# Precompute radians & BallTree (haversine) for GLM
node_rad = np.column_stack([np.deg2rad(node_lats), np.deg2rad(node_lons)])
node_tree = BallTree(node_rad, metric="haversine")

EARTH_R_KM = 6371.0
R_RAD = tuple(r / EARTH_R_KM for r in R_KM)

# Precompute rounded 0.1° tile coords per node for fast NLDN merges
nodes_tile = pd.DataFrame({
    "node_id": node_ids,
    "lon_c": np.round(node_lons, 1).astype(np.float32),
    "lat_c": np.round(node_lats, 1).astype(np.float32),
})

# -------------------------------------------------
# NLDN (bulk SWDI tiles) helpers
# -------------------------------------------------
_nldn_year_df: Dict[int, pd.DataFrame] = {}

def _nldn_url(year: int) -> str:
    return f"{NLDN_BASE}/nldn-tiles-{year}.csv.gz"

def _normalize_nldn_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize to columns: date (datetime.date), lon_c, lat_c, fcount (float32).
    Accepts both named and unnamed inputs (we force names on read anyway).
    """
    z = pd.to_datetime(df["ZDAY"].astype(str), errors="coerce", format="%Y%m%d")
    if z.isna().all():
        z = pd.to_datetime(df["ZDAY"], errors="coerce")
    df["date"] = z.dt.date

    df["CENTERLON"] = pd.to_numeric(df["CENTERLON"], errors="coerce")
    df["CENTERLAT"] = pd.to_numeric(df["CENTERLAT"], errors="coerce")
    df["TOTAL_COUNT"] = pd.to_numeric(df["TOTAL_COUNT"], errors="coerce").fillna(0.0)

    out = df.loc[:, ["date", "CENTERLON", "CENTERLAT", "TOTAL_COUNT"]].rename(
        columns={"CENTERLON": "centerlon", "CENTERLAT": "centerlat", "TOTAL_COUNT": "fcount"}
    )

    out["lon_c"] = out["centerlon"].round(1).astype(np.float32)
    out["lat_c"] = out["centerlat"].round(1).astype(np.float32)
    out["fcount"] = out["fcount"].astype(np.float32)

    return out.loc[:, ["date", "lon_c", "lat_c", "fcount"]]

def _download_nldn_year_to_temp(year: int) -> pd.DataFrame:
    url = _nldn_url(year)
    logging.info(f"[NLDN] downloading {url}")
    tmpdir = tempfile.mkdtemp(prefix="nldn_tmp_")
    local_gz = os.path.join(tmpdir, f"nldn-tiles-{year}.csv.gz")
    try:
        with requests.get(url, stream=True, timeout=(15, 180)) as r:
            r.raise_for_status()
            with open(local_gz, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)

        forced_names = ["ZDAY", "CENTERLON", "CENTERLAT", "TOTAL_COUNT"]
        df = pd.read_csv(
            local_gz,
            compression="infer",
            engine="python",
            header=None,
            names=forced_names,
            usecols=[0, 1, 2, 3],
            dtype=str,
            comment="#",
            on_bad_lines="skip",
        )

        norm = _normalize_nldn_cols(df)
        logging.info(f"[NLDN] read {year}: raw_rows={len(df):,} normalized_rows={len(norm):,}")
        return norm

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

def _load_nldn_year(year: int) -> pd.DataFrame:
    if year in _nldn_year_df:
        return _nldn_year_df[year]
    pqt = os.path.join(NLDN_CACHE_DIR, f"nldn_tiles_{year}.parquet")
    if os.path.exists(pqt):
        try:
            df = pd.read_parquet(pqt)
            logging.info(f"[NLDN] cache hit {year}: {len(df):,} tile-days in bbox")
            _nldn_year_df[year] = df
            return df
        except Exception as e:
            logging.warning(f"[NLDN] failed to read cache {pqt}: {e}. Will re-download.")

    df_all = _download_nldn_year_to_temp(year)
    m = (
        (df_all["lat_c"] >= BBOX["lat_min"]) & (df_all["lat_c"] <= BBOX["lat_max"]) &
        (df_all["lon_c"] >= BBOX["lon_min"]) & (df_all["lon_c"] <= BBOX["lon_max"])
    )
    df = df_all.loc[m].reset_index(drop=True)
    logging.info(f"[NLDN] bbox {year}: kept {len(df):,} / {len(df_all):,}")
    _nldn_year_df[year] = df
    try:
        df.to_parquet(pqt, index=False, compression="zstd")
        logging.info(f"[NLDN] cached {year} -> {pqt}")
    except Exception as e:
        logging.warning(f"[NLDN] parquet write skipped for {year} ({e}). Using in-memory cache only.")
    return df

# -------------------------------------------------
# GLM helpers (download → read local → delete) — HOURLY
# -------------------------------------------------
def _glm_bucket_for_date(day: pd.Timestamp) -> str:
    return GOES18_BUCKET if day >= pd.Timestamp("2023-01-01") else GOES17_BUCKET

def _s3_fs():
    return s3fs.S3FileSystem(anon=True, use_listings_cache=True)

def _glm_list_files_for_hour(ts: pd.Timestamp) -> List[str]:
    """List GLM L2 LCFA files for a given UTC hour."""
    fs = _s3_fs()
    bucket = _glm_bucket_for_date(ts)
    y   = ts.year
    doy = int(ts.strftime("%j"))
    hh  = ts.hour
    prefix = f"{bucket}/{y:04d}/{doy:03d}/{hh:02d}/"
    try:
        items = fs.glob(prefix + "*.nc")
        items = sorted(items) if items else []
    except Exception:
        items = []
    if GLM_FILE_LIMIT is not None:
        items = items[:GLM_FILE_LIMIT]
    return items

def _first_var(ds, candidates):
    for name in candidates:
        if name in ds.variables:
            return ds[name]
    return None

def _glm_read_flash_coords_download(s3_url: str) -> Tuple[np.ndarray, np.ndarray]:
    fs = _s3_fs()
    tmpdir = tempfile.mkdtemp(prefix="glm_tmp_")
    local_path = os.path.join(tmpdir, os.path.basename(s3_url))
    try:
        fs.get(s3_url, local_path)
        last_err = None
        for eng in ("h5netcdf", "netcdf4"):
            try:
                with xr.open_dataset(local_path, engine=eng) as ds:
                    lat = _first_var(ds, ["flash_lat", "flash_latitude", "event_lat", "group_lat"])
                    lon = _first_var(ds, ["flash_lon", "flash_longitude", "event_lon", "group_lon"])
                    if lat is None or lon is None:
                        lat_key = next((k for k in ds.variables if "flash_lat" in k), None)
                        lon_key = next((k for k in ds.variables if "flash_lon" in k), None)
                        if not (lat_key and lon_key):
                            return np.array([], dtype=float), np.array([], dtype=float)
                        lat, lon = ds[lat_key], ds[lon_key]
                    latv = np.asarray(lat.values, dtype=np.float64).ravel()
                    lonv = np.asarray(lon.values, dtype=np.float64).ravel()
                    lonv = ((lonv + 180.0) % 360.0) - 180.0
                    # Use widened pad around bbox
                    m = (
                        (latv >= BBOX["lat_min"] - BBOX_PAD) & (latv <= BBOX["lat_max"] + BBOX_PAD) &
                        (lonv >= BBOX["lon_min"] - BBOX_PAD) & (lonv <= BBOX["lon_max"] + BBOX_PAD)
                    )
                    return latv[m], lonv[m]
            except Exception as e:
                last_err = e
                continue
        if last_err:
            logging.debug(f"GLM open failed for {s3_url}: {last_err}")
        return np.array([], dtype=float), np.array([], dtype=float)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

def _glm_hourly_features(ts: pd.Timestamp) -> Dict[str, np.ndarray]:
    """Aggregate GLM flashes over a single hour to per-node features, with stratified canary + parallel reads."""
    files = _glm_list_files_for_hour(ts)
    logging.info(f"[GLM] {ts.strftime('%Y-%m-%d %H:00')} files: {len(files)}")

    def _empty_out():
        counts = {f"glm_flash_count_r{int(r)}km": np.zeros(len(nodes), dtype=np.int32) for r in (1, 2, 10)}
        nearest = np.full(len(nodes), np.nan, dtype=np.float32)
        return {**counts, "glm_nearest_flash_km": nearest}

    if not files:
        return _empty_out()

    # Stratified canary: sample across the full hour instead of just the first few files
    canary_hits = 0
    if files:
        sample_count = min(3 * CANARY_N, len(files))
        sample_idx = np.unique(np.linspace(0, len(files) - 1, num=sample_count, dtype=int))
        for i in sample_idx:
            la, _ = _glm_read_flash_coords_download(files[i])
            if la.size:
                canary_hits = la.size
                break

    if canary_hits == 0:
        logging.info(f"[GLM] {ts.strftime('%Y-%m-%d %H:00')} canary=0 -> skip hour")
        return _empty_out()

    # Parallel read all files (I/O bound)
    lat_all, lon_all = [], []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_glm_read_flash_coords_download, fp): fp for fp in files}
        for k, fut in enumerate(as_completed(futs), 1):
            la, lo = fut.result()
            if la.size:
                lat_all.append(la); lon_all.append(lo)
            if (k % 20) == 0 or k == len(files):
                n_fl = sum(map(len, lat_all))
                logging.info(f"[GLM] hour read {k}/{len(files)} files, flashes so far: {n_fl}")

    if not lat_all:
        return _empty_out()

    flash_lat = np.concatenate(lat_all)
    flash_lon = np.concatenate(lon_all)
    f_rad = np.column_stack([np.deg2rad(flash_lat), np.deg2rad(flash_lon)])

    out_counts = {
        "glm_flash_count_r1km":  np.zeros(len(nodes), dtype=np.int32),
        "glm_flash_count_r2km":  np.zeros(len(nodes), dtype=np.int32),
        "glm_flash_count_r10km": np.zeros(len(nodes), dtype=np.int32),
    }

    CHUNK = 20000
    for i0 in range(0, f_rad.shape[0], CHUNK):
        i1 = min(i0 + CHUNK, f_rad.shape[0])
        fr = f_rad[i0:i1, :]
        for key, rrad in zip(out_counts.keys(), R_RAD):
            hits = node_tree.query_radius(fr, r=rrad, return_distance=False)
            if len(hits):
                nonempty = [h for h in hits if len(h)]
                if nonempty:
                    flat_idx = np.concatenate(nonempty)
                    if flat_idx.size:
                        bc = np.bincount(flat_idx, minlength=len(nodes))
                        out_counts[key] += bc.astype(np.int32)

    flash_tree = BallTree(f_rad, metric="haversine")
    dist_rad, _ = flash_tree.query(node_rad, k=1)
    nearest_km = (dist_rad[:, 0] * EARTH_R_KM).astype(np.float32)

    return {**out_counts, "glm_nearest_flash_km": nearest_km}

# ---------------- Hour processor ----------------
def _nldn_per_node_for_day(day: pd.Timestamp) -> np.ndarray:
    """
    Return a float32 vector (len(nodes)) of NLDN counts for the given UTC day.
    (Single merge per day; very fast to replicate per hour.)
    """
    y = int(day.year)
    dfy = _load_nldn_year(y)
    dsel = dfy.loc[dfy["date"] == day.date(), ["lon_c", "lat_c", "fcount"]]
    if dsel.empty:
        return np.zeros(len(nodes), dtype=np.float32)
    merged = nodes_tile.merge(dsel, on=["lon_c", "lat_c"], how="left")
    return merged["fcount"].fillna(0).to_numpy(dtype=np.float32)

def process_hour(ts: pd.Timestamp,
                 nldn_day_cache: Dict[pd.Timestamp, np.ndarray]) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per node for the given HOUR (UTC).
    - For NLDN era (<= 2017-12-31): replicate that day's per-node vector for each hour.
    - For GLM era (>= 2018-01-01): compute truly-hourly GLM features.
    """
    ts = pd.Timestamp(ts)
    day_only = ts.normalize()

    if ts <= NLDN_END:
        if day_only not in nldn_day_cache:
            nldn_day_cache[day_only] = _nldn_per_node_for_day(day_only)
        v = nldn_day_cache[day_only]
        out = pd.DataFrame({
            "date": ts,
            "node_id": node_ids,
            "swdi_tile_cg_count": v.astype(np.float32),
            "glm_flash_count_r1km": np.nan,
            "glm_flash_count_r2km": np.nan,
            "glm_flash_count_r10km": np.nan,
            "glm_nearest_flash_km": np.nan,
            "source": "NLDN_BULK"
        })
        return out
    else:
        feats = _glm_hourly_features(ts)
        out = pd.DataFrame({"date": ts, "node_id": node_ids})
        out["swdi_tile_cg_count"] = np.nan
        for k, v in feats.items():
            out[k] = v
        out["source"] = "GLM_L2"
        return out

# ---------------- Resume helpers ----------------
PARQUET_RE = re.compile(r"lightning_hourly_CA_(\d{4})-(\d{2})\.parquet$")

def _existing_month_paths() -> List[str]:
    return [
        os.path.join(OUT_DIR, f)
        for f in os.listdir(OUT_DIR)
        if PARQUET_RE.match(f)
    ]

def _last_processed_timestamp() -> Optional[pd.Timestamp]:
    """
    Scan existing monthly parquet shards to find the latest processed hour.
    Returns None if no shards exist.
    """
    paths = _existing_month_paths()
    if not paths:
        return None

    last_ts = None
    for p in paths:
        try:
            # Read only the 'date' column for efficiency
            df = pd.read_parquet(p, columns=["date"])
            if df.empty:
                continue
            mx = pd.to_datetime(df["date"]).max()
            if (last_ts is None) or (mx > last_ts):
                last_ts = mx
        except Exception as e:
            logging.warning(f"[RESUME] Could not inspect {p}: {e}")
    return pd.Timestamp(last_ts) if last_ts is not None else None

def _merge_or_write_month(out_path: str, new_df: pd.DataFrame):
    """
    If a shard already exists for the month, merge (append & de-dup) and write back.
    Otherwise write new_df.
    """
    if os.path.exists(out_path):
        try:
            old = pd.read_parquet(out_path)
            merged = pd.concat([old, new_df], ignore_index=True)
            # de-dup on (date, node_id)
            merged = merged.drop_duplicates(subset=["date", "node_id"]).sort_values(["date", "node_id"])
            merged.to_parquet(out_path, index=False, compression=PARQUET_COMPRESSION)
            logging.info(f"Merged into existing shard: {out_path}  (rows={len(merged):,})")
            return
        except Exception as e:
            logging.warning(f"[RESUME] Failed merging with existing {out_path}: {e}. Overwriting.")
    new_df.to_parquet(out_path, index=False, compression=PARQUET_COMPRESSION)
    logging.info(f"Wrote {out_path}  (rows={len(new_df):,})")

# ---------------- Main loop (monthly shards) ----------------
def run_all():
    # Build hourly range [START, END] inclusive
    hours = pd.date_range(START.floor("H"), END.ceil("H"), freq="1H")
    if len(hours) and hours[-1] > END:
        hours = hours[:-1]

    # Resume: find last processed hour from existing shards
    last_done = _last_processed_timestamp()
    if last_done is not None:
        resume_from = max(START, pd.Timestamp(last_done) + pd.Timedelta(hours=1))
        hours = hours[hours >= resume_from]
        logging.info(f"[RESUME] Last done hour: {last_done}. Resuming from: {resume_from}.")
    else:
        logging.info("[RESUME] No existing shards. Starting from configured START.")

    logging.info(f"Total hours to process now: {len(hours):,}")

    if len(hours) == 0:
        logging.info("Nothing to do.")
        return

    # Preload NLDN years that appear in the (resumed) hour range (best effort)
    nldn_hours = hours[hours <= NLDN_END]
    if len(nldn_hours):
        years_needed = sorted({int(ts.year) for ts in nldn_hours})
        for y in years_needed:
            try:
                _ = _load_nldn_year(y)
            except Exception as e:
                logging.error(f"[NLDN] preload failed for {y}: {e}")

    periods = hours.to_period("M")
    months = sorted(set(periods))

    nldn_day_cache: Dict[pd.Timestamp, np.ndarray] = {}  # per-day per-node vector cache

    for period in tqdm(months, desc="Months"):
        month_hours = hours[periods == period]
        rows = []
        n_good = 0

        logging.info(f"Processing {period.start_time.strftime('%Y-%m')} ({len(month_hours)} hours)")

        # Group hours by day using .normalize()
        day_keys = month_hours.normalize()
        unique_days = pd.unique(day_keys)

        for d in unique_days:
            day_mask = (day_keys == d)
            day_hours = month_hours[day_mask]

            for i, ts in enumerate(day_hours):
                try:
                    df = process_hour(pd.Timestamp(ts), nldn_day_cache=nldn_day_cache)
                    rows.append(df)
                    n_good += 1
                except Exception as e:
                    logging.error(f"[{pd.Timestamp(ts)}] processing failed: {e}")
                    try:
                        with open(MISSING_LOG, "a", encoding="utf-8") as f:
                            f.write(f"{pd.Timestamp(ts)} -> {e}\n")
                    except Exception:
                        pass
                finally:
                    gc.collect()

        if rows:
            out = pd.concat(rows, ignore_index=True)

            # Tighten dtypes
            for c in ["swdi_tile_cg_count",
                      "glm_flash_count_r1km", "glm_flash_count_r2km", "glm_flash_count_r10km",
                      "glm_nearest_flash_km"]:
                if c in out.columns:
                    out[c] = out[c].astype("float32")

            y, m = period.start_time.year, period.start_time.month
            out_path = os.path.join(OUT_DIR, f"lightning_hourly_CA_{y:04d}-{m:02d}.parquet")
            _merge_or_write_month(out_path, out)
            del out

        rows.clear()
        gc.collect()

if __name__ == "__main__":
    run_all()
