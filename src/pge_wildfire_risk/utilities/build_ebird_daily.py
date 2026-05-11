# utilities/build_ebird_weekly.py
from pathlib import Path
import pandas as pd
import re

from repo_paths import artifact_dir

EBIRD_WK_DIR = artifact_dir("ebird_weekly_nodes")
OUT_DIR = artifact_dir("feature_store", "ebird_weekly_nodes")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def to_species_code(f: Path) -> str:
    m = re.search(r"ebird_weekly_(.+)\.parquet$", f.name, flags=re.IGNORECASE)
    return m.group(1) if m else f.stem

def main():
    files = sorted(EBIRD_WK_DIR.glob("ebird_weekly_*.parquet"))
    if not files:
        print(f"No weekly files found in {EBIRD_WK_DIR}")
        return

    for f in files:
        df = pd.read_parquet(f)
        # standardize columns
        df = df.rename(columns={
            "node_id": "node_id",
            "week": "iso_week",
            "rel_abundance": "abundance"
        })
        # clean types
        df["node_id"] = pd.to_numeric(df["node_id"], errors="coerce").astype("Int64")
        df["iso_week"] = pd.to_numeric(df["iso_week"], errors="coerce").astype("Int16")
        df["abundance"] = pd.to_numeric(df["abundance"], errors="coerce").astype("float32")
        df = df.dropna(subset=["node_id","iso_week"]).astype({"node_id":"int64","iso_week":"int16"})
        # keep valid ISO weeks
        df = df[(df["iso_week"] >= 1) & (df["iso_week"] <= 53)][["node_id","iso_week","abundance"]].drop_duplicates()
        species = to_species_code(f)
        out = OUT_DIR / f"ebird_weekly_{species}.parquet"
        df.to_parquet(out, index=False)
        print(f"Wrote weekly {species}: {out} rows={len(df):,}, weeks={df['iso_week'].nunique()}")

if __name__ == "__main__":
    main()
