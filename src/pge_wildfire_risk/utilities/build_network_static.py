"""
Build network_static parquet: node_degree, node_density, node_voltage_agg.

Inputs (auto-discovered OR --processed-dir):
- edge_index_shared.npy  (preferred) or edge_index.npy
- metadata.pkl (for node_lookup ordering)

Also required:
- Data/clean_structure.csv (coords + host_ratedkv)

Outputs under feature_store/network_static/:
- node_degree.parquet       (node_id, node_degree)
- node_density.parquet      (node_id, node_density_500m, node_density_1km)
- node_voltage_agg.parquet  (node_id, volt_max_kv, volt_mean_kv, volt_bin_* one-hots)
"""

from pathlib import Path
import argparse
import pickle
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from typing import Optional


def load_metadata(processed_dir: Path):
    with open(processed_dir / "metadata.pkl", "rb") as f:
        return pickle.load(f)


def load_edge_index(processed_dir: Path) -> np.ndarray:
    p_shared = processed_dir / "edge_index_shared.npy"
    p_basic = processed_dir / "edge_index.npy"
    if p_shared.exists():
        print(f"Using edge_index_shared.npy at {p_shared}")
        return np.load(p_shared)
    if p_basic.exists():
        print(f"Using edge_index.npy at {p_basic}")
        return np.load(p_basic)
    raise FileNotFoundError(
        f"Missing edge_index arrays in {processed_dir}. "
        "Expected edge_index_shared.npy or edge_index.npy"
    )


def default_candidates(base: Path):
    # common places we use
    return [
        base / "processed_graphs",
        base / "analysis_output" / "processed_graphs",
    ]


def scan_for_processed(base: Path) -> Optional[Path]:
    """
    Scan under Data_Processing for a directory that has BOTH:
    - metadata.pkl
    - edge_index_shared.npy OR edge_index.npy
    Return the first good hit.
    """
    hits = []
    for p in base.rglob("metadata.pkl"):
        cand = p.parent
        if (cand / "edge_index_shared.npy").exists() or (cand / "edge_index.npy").exists():
            hits.append(cand)
    if hits:
        # Prefer a non-graphs leaf if multiple. Just pick the first, but print all.
        print("Discovered processed candidates:")
        for h in hits:
            print(f"  • {h}")
        return hits[0]
    return None


def find_processed_dir(base: Path, override: Optional[str]) -> Path:
    if override:
        d = Path(override)
        if not d.exists():
            raise FileNotFoundError(f"--processed-dir not found: {d}")
        if not ((d / "metadata.pkl").exists() and ((d / "edge_index_shared.npy").exists() or (d / "edge_index.npy").exists())):
            raise FileNotFoundError(
                f"--processed-dir does not contain required files:\n"
                f"  {d / 'metadata.pkl'}\n"
                f"  {d / 'edge_index_shared.npy'} or {d / 'edge_index.npy'}"
            )
        print(f"Using processed dir (override): {d}")
        return d

    # Try common candidates
    for d in default_candidates(base):
        if (d / "metadata.pkl").exists() and (
            (d / "edge_index_shared.npy").exists() or (d / "edge_index.npy").exists()
        ):
            print(f"Using processed dir (default): {d}")
            return d

    # Scan widely
    scanned = scan_for_processed(base)
    if scanned:
        print(f"Using processed dir (scanned): {scanned}")
        return scanned

    # Final helpful error with what exists
    msg = [
        "Could not find processed graphs folder.",
        "Looked in:",
        *[f"  - {c}" for c in default_candidates(base)],
        "And scanned under:",
        f"  - {base}",
        "Expected to find BOTH files in the same directory:",
        "  • metadata.pkl",
        "  • edge_index_shared.npy OR edge_index.npy",
        "Tip: run utilities/run_graph_building.py first, or pass --processed-dir"
    ]
    raise FileNotFoundError("\n".join(msg))


def build_node_degree(edge_index: np.ndarray) -> pd.DataFrame:
    e = edge_index.astype(np.int64)
    num_nodes = int(e.max()) + 1 if e.size else 0
    deg = np.bincount(e.flatten(), minlength=num_nodes).astype(np.int64)
    return pd.DataFrame({"node_id": np.arange(num_nodes, dtype=np.int64),
                         "node_degree": deg.astype(np.int32)})


def build_node_density(structures: pd.DataFrame, node_lookup: pd.DataFrame) -> pd.DataFrame:
    need_cols = {"etgis_id", "latitude", "longitude"}
    missing = need_cols - set(structures.columns)
    if missing:
        raise ValueError(f"clean_structure.csv missing columns: {missing}")

    df = node_lookup.merge(
        structures[["etgis_id", "latitude", "longitude"]],
        on="etgis_id", how="left"
    )
    coords = df[["latitude", "longitude"]].to_numpy(dtype=float)
    mask = np.isfinite(coords).all(axis=1)

    node_density_500m = np.zeros(len(df), dtype=np.int32)
    node_density_1km = np.zeros(len(df), dtype=np.int32)

    if mask.any():
        # crude deg->km scale
        deg_per_km = 1.0 / 111.32
        r500 = 0.5 * deg_per_km
        r1k  = 1.0 * deg_per_km

        valid_idx = np.where(mask)[0]
        tree = cKDTree(coords[mask])
        for _, i in enumerate(valid_idx):
            pt = coords[i]
            n500 = tree.query_ball_point(pt, r500)
            n1k  = tree.query_ball_point(pt, r1k)
            node_density_500m[i] = max(0, len(n500) - 1)
            node_density_1km[i]  = max(0, len(n1k)  - 1)

    return pd.DataFrame({
        "node_id": node_lookup["node_id"].values.astype(np.int64),
        "node_density_500m": node_density_500m,
        "node_density_1km": node_density_1km
    })


def build_voltage_agg(structures: pd.DataFrame, node_lookup: pd.DataFrame) -> pd.DataFrame:
    volts = pd.to_numeric(structures.get("host_ratedkv", pd.Series(dtype=float)), errors="coerce")
    m = node_lookup.merge(
        structures[["etgis_id"]].assign(volt=volts),
        on="etgis_id", how="left"
    )
    volt_vals = m["volt"].astype(float).to_numpy()

    out = pd.DataFrame({"node_id": node_lookup["node_id"].values.astype(np.int64)})
    out["volt_max_kv"]  = np.nan_to_num(volt_vals, nan=0.0).astype(np.float32)
    out["volt_mean_kv"] = out["volt_max_kv"].astype(np.float32)  # proxy until span-based agg

    # One-hot bins
    bins   = [0, 60, 115, 230, 500, 1e6]
    labels = ["lt60", "60_115", "115_230", "230_500", "gte500"]
    cat = pd.cut(out["volt_max_kv"], bins=bins, labels=labels, right=False, include_lowest=True)
    for lab in labels:
        out[f"volt_bin_{lab}"] = (cat == lab).astype("int8")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=str, default=None,
                        help="Override path to processed graphs folder (the one with metadata.pkl)")
    args = parser.parse_args()

    # Project roots
    base = Path(__file__).resolve().parents[1]            # .../Data_Processing
    data_dir = base.parent / "Data"                       # .../PGE/Data
    processed = find_processed_dir(base, args.processed_dir)
    feature_root = base / "feature_store" / "network_static"
    feature_root.mkdir(parents=True, exist_ok=True)

    # Load inputs
    edge_index = load_edge_index(processed)
    meta = load_metadata(processed)
    node_lookup = pd.DataFrame(meta["node_lookup"])
    if "node_id" not in node_lookup.columns:
        node_lookup = node_lookup.reset_index().rename(columns={"index": "node_id"})

    structures = pd.read_csv(data_dir / "clean_structure.csv")

    # Build & write
    df_deg = build_node_degree(edge_index)
    df_deg.to_parquet(feature_root / "node_degree.parquet", index=False)

    df_den = build_node_density(structures, node_lookup)
    df_den.to_parquet(feature_root / "node_density.parquet", index=False)

    df_volt = build_voltage_agg(structures, node_lookup)
    df_volt.to_parquet(feature_root / "node_voltage_agg.parquet", index=False)

    print(f"\n✅ network_static written to {feature_root}")
    print(f"   processed_dir: {processed}")
    print(f"   rows: degree={len(df_deg):,}, density={len(df_den):,}, voltage={len(df_volt):,}")


if __name__ == "__main__":
    main()
