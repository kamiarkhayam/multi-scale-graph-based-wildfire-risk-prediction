"""Build bird-abundance context covariates used by the public release."""

# -*- coding: utf-8 -*-
# FINAL SCRIPT: Corrected to handle the nested directory structure.

import os
import sys
import shutil
import logging
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
import rasterio
from pyproj import Transformer

from repo_paths import artifact_dir, data_file

# ---------------- Config ----------------
EBIRD_ST_KEY = "itjbkr4mvs3n"
RSCRIPT_EXE = os.environ.get("PGE_RSCRIPT_EXE", "Rscript")

SPECIES_CODES: list[str] = [
    "amecro", "amekes", "comrav", "coohaw", "norhar2", 
    "osprey", "reshaw", "rethaw", "turvul", "whtkit",
]

NODES_CSV = str(data_file("clean_structure.csv"))
OUT_DIR = str(artifact_dir("ebird_weekly_nodes"))
PARQUET_TEMPLATE = os.path.join(OUT_DIR, "ebird_weekly_{species}.parquet")
PARQUET_COMPRESSION = "zstd"
POINTS_PER_BATCH: Optional[int] = None
LOG_FILE = os.path.join(OUT_DIR, "ebird_weekly.log")
# ---------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

# Setup logging
logging.basicConfig(
    filename=LOG_FILE, level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
console = logging.StreamHandler(sys.stdout)
console.setLevel(logging.INFO)
console.setFormatter(logging.Formatter("%(message)s"))
# Avoid duplicate loggers in interactive sessions
root_logger = logging.getLogger()
if not root_logger.handlers:
    root_logger.addHandler(console)
elif len(root_logger.handlers) > 1: # Clear previous handlers if re-running
    root_logger.handlers.clear()
    root_logger.addHandler(console)

# ---------- Helpers ----------
def load_nodes(csv_path: str) -> Tuple[pd.DataFrame, str, str, str]:
    nodes = pd.read_csv(csv_path, low_memory=False)
    cols_lower = {c.lower(): c for c in nodes.columns}
    lat_col, lon_col, id_col = cols_lower.get("latitude"), cols_lower.get("longitude"), cols_lower.get("node_id")
    if not lat_col or not lon_col: raise ValueError("CSV must contain 'latitude' and 'longitude'.")
    if not id_col:
        nodes["node_id"] = np.arange(len(nodes), dtype=np.int64)
        id_col = "node_id"
    nodes[lat_col] = pd.to_numeric(nodes[lat_col], errors="coerce")
    nodes[lon_col] = pd.to_numeric(nodes[lon_col], errors="coerce")
    if nodes[[lat_col, lon_col]].isna().any().any(): raise ValueError("Lat/lon contain non-numeric values.")
    return nodes, lat_col, lon_col, id_col

def run_r_download_abundance(access_key: str, species: str, out_dir: str) -> Path:
    species_dir = Path(out_dir) / species
    species_dir.mkdir(parents=True, exist_ok=True)
    path_str = str(species_dir).replace('\\', '/')
    r_code = f"""
    suppressMessages({{
      if (!requireNamespace("ebirdst", quietly = TRUE)) stop("R package 'ebirdst' not installed.")
      Sys.setenv(EBIRDST_KEY = "{access_key}")
      options(ebirdst_access_key = "{access_key}")
      tryCatch({{
        ebirdst::ebirdst_download_status(species = "{species}", path = "{path_str}", download_abundance = TRUE)
      }}, error = function(e) stop(paste("ebirdst_download_status failed:", e$message)))
    }})
    """
    with tempfile.TemporaryDirectory() as tmpd:
        r_path = Path(tmpd) / "ebird_fetch.R"
        r_path.write_text(r_code, encoding="utf-8")
        cmd = [RSCRIPT_EXE, str(r_path)]
        logging.info(f"[{species}] Downloading all abundance products via R ebirdst into {species_dir} ...")
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0: raise RuntimeError(f"R download failed for {species}:\n{proc.stderr}")
    return species_dir

def find_weekly_median_cube(species_dir: Path) -> Optional[Path]:
    """
    ## FIX: Use a recursive glob (rglob) to search all subdirectories.
    This finds the target file no matter how deeply nested the folders are.
    """
    hits = list(species_dir.rglob("*_abundance_median_*.tif"))
    if hits:
        # Return the largest file if multiple match (unlikely but safe)
        return max(hits, key=lambda p: p.stat().st_size)
    return None

def sample_points_singleband(ds, lons: np.ndarray, lats: np.ndarray, band: int) -> np.ndarray:
    transformer = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
    xs, ys = transformer.transform(lons, lats)
    coords_block = np.column_stack((xs, ys))
    sampled_generator = ds.sample(coords_block, indexes=band)
    values = np.fromiter((item[0] for item in sampled_generator), dtype=np.float32, count=len(lons))
    nod = ds.nodatavals[band - 1] if ds.nodatavals and len(ds.nodatavals) >= band else None
    if nod is not None: values[values == nod] = np.nan
    return values

# ---------- Main per-species pipeline ----------
def process_species(species: str, nodes: pd.DataFrame, lat_col: str, lon_col: str, id_col: str):
    out_path = PARQUET_TEMPLATE.format(species=species)
    if os.path.exists(out_path):
        logging.info(f"[{species}] Exists -> {out_path} (skipping).")
        return

    species_dir = run_r_download_abundance(EBIRD_ST_KEY, species, OUT_DIR)
    cube = find_weekly_median_cube(species_dir)
    if cube is None:
        shutil.rmtree(species_dir, ignore_errors=True)
        raise FileNotFoundError(f"[{species}] Could not find weekly median abundance GeoTIFF after download.")

    lons, lats, node_ids = nodes[lon_col].to_numpy(), nodes[lat_col].to_numpy(), nodes[id_col].to_numpy(np.int64)
    logging.info(f"[{species}] Sampling cube: {cube.name}")
    
    writer = None
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        with rasterio.open(cube) as ds:
            n_bands = ds.count
            for band_num in tqdm(range(1, n_bands + 1), desc=f"{species} weeks", unit="wk"):
                vals = sample_points_singleband(ds, lons, lats, band=band_num)
                df = pd.DataFrame({
                    "species": species, "week": band_num, "node_id": node_ids, "rel_abundance": vals,
                })
                table = pa.Table.from_pandas(df, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out_path, table.schema, compression=PARQUET_COMPRESSION)
                writer.write_table(table)
    finally:
        if writer:
            writer.close()
            logging.info(f"[{species}] Wrote {out_path}")

    shutil.rmtree(species_dir, ignore_errors=True)
    logging.info(f"[{species}] Deleted downloaded rasters.")

def run_all():
    nodes, lat_col, lon_col, id_col = load_nodes(NODES_CSV)
    logging.info(f"Loaded nodes: {len(nodes)} (lat={lat_col}, lon={lon_col}, id={id_col})")
    logging.info(f"Output dir: {OUT_DIR}")
    for sp in SPECIES_CODES:
        try:
            process_species(sp, nodes, lat_col, lon_col, id_col)
        except Exception as e:
            logging.exception(f"[{sp}] Failed: {e}")

if __name__ == "__main__":
    run_all()
