from pathlib import Path
import pandas as pd
import numpy as np

from repo_paths import artifact_dir

USDM_WK = artifact_dir("hazards_usdm") / "usdm_weekly_nodes.parquet"
OUT_DIR = artifact_dir("feature_store", "usdm_daily_nodes")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "usdm_daily_nodes.parquet"

DM_MAP = {
    None: 0, "NONE": 0, "NO_DROUGHT": 0, "NO DROUGHT": 0, "NODROUGHT": 0, "D0": 0,
    "D1": 1, "D2": 2, "D3": 3, "D4": 4
}

def _pick_usdm_series(df: pd.DataFrame) -> pd.Series:
    cols = {c.lower(): c for c in df.columns}

    # Preferred direct numeric severities (0..4)
    for cand in ("usdm_severity", "drought_level", "severity", "dm_severity"):
        if cand in cols:
            s = pd.to_numeric(df[cols[cand]], errors="coerce").fillna(0)
            s = s.clip(lower=0, upper=4).astype("int8")
            return s

    # String class like 'D2' / 'None' (your file also has dm_class)
    for cand in ("dm", "dm_class"):
        if cand in cols:
            s = (
                df[cols[cand]]
                .astype(str)
                .str.strip()
                .str.upper()
                .map(DM_MAP)
                .fillna(0)
                .astype("int8")
            )
            return s

    # One-hot columns D0..D4 (any case)
    names_lower = {c.lower() for c in df.columns}
    if {"d0","d1","d2","d3","d4"}.issubset(names_lower):
        def col(name):
            return next(c for c in df.columns if c.lower() == name)
        sev = np.zeros(len(df), dtype=np.int8)
        for k in (4,3,2,1):  # set highest present
            mask = pd.to_numeric(df[col(f"d{k}")], errors="coerce").fillna(0).to_numpy() > 0
            sev[mask] = np.maximum(sev[mask], k)
    # If only D0 or none, sev remains 0
        return pd.Series(sev, index=df.index, dtype="int8")

    raise RuntimeError(
        "USDM weekly file missing recognizable severity columns. "
        f"Found columns: {list(df.columns)}"
    )


def main():
    df = pd.read_parquet(USDM_WK)
    if "node_id" not in df.columns or "date" not in df.columns:
        raise RuntimeError("USDM weekly file must contain 'node_id' and 'date' columns.")

    # standardize severity column
    df["usdm_severity"] = _pick_usdm_series(df)

    # normalize types
    df["node_id"] = pd.to_numeric(df["node_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["node_id"])
    df["node_id"] = df["node_id"].astype(np.int64)

    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values(["node_id", "date"])

    # weekly -> daily ffill per node
    out_parts = []
    for nid, g in df.groupby("node_id", sort=False):
        g = g[["date", "usdm_severity"]].drop_duplicates("date").set_index("date").sort_index()
        # build daily index between first and last observed
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        daily = g.reindex(idx).ffill()
        daily["node_id"] = nid
        out_parts.append(daily.reset_index(names="date"))

    daily = pd.concat(out_parts, ignore_index=True)
    # final tidy schema
    daily = daily[["node_id", "date", "usdm_severity"]].astype({"usdm_severity": "int8"})
    daily.to_parquet(OUT, index=False)

    print(f"USDM daily written: {OUT} rows={len(daily):,} "
          f"(nodes={daily['node_id'].nunique():,}, "
          f"span={daily['date'].min().date()}..{daily['date'].max().date()})")

if __name__ == "__main__":
    main()
