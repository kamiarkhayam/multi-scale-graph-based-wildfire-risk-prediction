"""
FeatureManager: Builds event-time node feature snapshots by as-of joining
temporal sources and attaching static/step features.

This scaffolding focuses on interface and minimal utilities; source-specific
loaders and rolling windows can be filled in incrementally.
"""

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .temporal_registry import REGISTRY, SourceSpec

def iso_week_of(ts: pd.Timestamp) -> int:
    """Return ISO week (1..53) for a timestamp."""
    return int(pd.Timestamp(ts).isocalendar().week)

def _species_from_weekly_path(p: Path) -> str:
    """Parse 'ebird_weekly_*.parquet' -> species code."""
    return p.stem.replace("ebird_weekly_", "")


def add_month_cyclical(df: pd.DataFrame, date_col: str = "event_date") -> pd.DataFrame:
    month = df[date_col].dt.month.astype(np.int16)
    radians = 2 * np.pi * (month / 12.0)
    df["month_sin"] = np.sin(radians).astype(np.float32)
    df["month_cos"] = np.cos(radians).astype(np.float32)
    return df

def _dbg_cols(tag, cols):
    print(f"[DBG:{tag}] n={len(cols)} | sample={list(cols)[:10]}")

def _dbg_merge_delta(spec_name, pre_cols, post_cols):
    pre = set(pre_cols); post = set(post_cols)
    added = sorted(post - pre)
    lost  = sorted(pre - post)
    keep  = sorted(post & pre)
    if added:
        print(f"[MERGE:{spec_name}] +added({len(added)}): {added[:8]}{' ...' if len(added)>8 else ''}")
    if lost:
        print(f"[MERGE:{spec_name}] -lost({len(lost)}): {lost[:8]}{' ...' if len(lost)>8 else ''}")
    # explicitly track the month columns
    hit = [c for c in ["month_sin","month_cos"] if c in added or c in lost]
    if hit:
        print(f"[MERGE:{spec_name}][ALERT] month-cols delta -> added? {[c for c in hit if c in added]} | lost? {[c for c in hit if c in lost]}")



def asof_join(events: pd.DataFrame, series: pd.DataFrame, date_col: str, by: str = "node_id", lag_days: int = 0) -> pd.DataFrame:
    """
    Left as-of join per node_id. Assumes both inputs have columns [by, date_col].
    Applies lookup_date = events[date_col] - lag_days and returns latest record <= lookup.
    """
    if lag_days != 0:
        events = events.copy()
        events[date_col] = (events[date_col] - pd.to_timedelta(lag_days, unit="D")).dt.normalize()

    # sort for merge_asof
    e = events.sort_values([by, date_col])
    s = series.sort_values([by, date_col])
    joined = pd.merge_asof(
        e,
        s,
        by=by,
        left_on=date_col,
        right_on=date_col,
        direction="backward",
        allow_exact_matches=True,
    )
    return joined


class FeatureManager:
    def __init__(
        self,
        project_root: str | Path,          # pass Data_Processing here
        registry: Optional[list] = None,
        store_subdir: str = "feature_store"
    ):
        self.project_root = Path(project_root)          # e.g., .../Data_Processing
        self.store_root   = self.project_root / store_subdir
        self.registry = registry or REGISTRY
        self.cache: Dict[str, Dict] = {}

    def _try_read_parquet(self, path: Path, columns: Optional[list] = None) -> pd.DataFrame:
        cache_key = f"parquet::{path}::{tuple(columns) if columns else '*'}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.copy()
        if path.exists():
            df = pd.read_parquet(path, columns=columns)
            self.cache[cache_key] = df
            return df.copy()
        return pd.DataFrame()

    def _load_parquet(self, rel_or_abs: str | Path, columns: Optional[list] = None) -> pd.DataFrame:
        """
        Robust loader: if absolute, read directly. If relative, try in order:
        1) project_root / rel
        2) store_root / rel
        """
        p = Path(rel_or_abs)
        if p.is_absolute():
            return self._try_read_parquet(p, columns)

        # try project root (for terrain_static_ca/, hydro_wetlands/, etc.)
        df = self._try_read_parquet(self.project_root / p, columns)
        if not df.empty:
            return df

        # then feature_store root
        df = self._try_read_parquet(self.store_root / p, columns)
        return df  # may be empty, which is fine
    def _build_month_path(self, spec: SourceSpec, event_date: pd.Timestamp) -> Path:
        return spec.path / spec.pattern.format(yyyy=f"{event_date.year:04d}", mm=f"{event_date.month:02d}")
    
    def _load_hourly_shard(self, spec: SourceSpec, event_ts: pd.Timestamp, cols: list) -> pd.DataFrame:
        p = self._build_month_path(spec, event_ts)
        cache_key = f"hourly::{p}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            df = cached.copy()
        else:
            if not p.exists():
                return pd.DataFrame(columns=["node_id", "timestamp"] + cols)
            
            # Read once (schema+data). If you want to restrict columns later, you can,
            # but this keeps it simple and robust across shards.
            df = pd.read_parquet(p, columns=None)
            self.cache[cache_key] = df

        # 1) Choose a time source: 'timestamp' or 'datetime' or ('date' + 'hour') or 'date'
        ts_col = None
        if "timestamp" in df.columns:
            ts_col = "timestamp"
        elif "datetime" in df.columns:
            ts_col = "datetime"
        
        if ts_col is not None:
            # Create normalized 'timestamp' floored to hour from the chosen column
            df["timestamp"] = pd.to_datetime(df[ts_col], errors="coerce").dt.floor("h")
        elif {"date", "hour"}.issubset(df.columns):
            # Compose from date + hour
            df["timestamp"] = (
                pd.to_datetime(df["date"], errors="coerce") +
                pd.to_timedelta(pd.to_numeric(df["hour"], errors="coerce"), unit="h")
            ).dt.floor("h")
        elif "date" in df.columns:
            # Fallback: date is already a timestamp per your parquet; just floor
            df["timestamp"] = pd.to_datetime(df["date"], errors="coerce").dt.floor("h")
        else:
            # No usable time column
            return pd.DataFrame(columns=["node_id", "timestamp"] + cols)
        
        # 2) Keep only what we need
        keep = ["node_id", "timestamp"] + [c for c in cols if c in df.columns]
        return df[keep]

    def _load_daily_shard(self, spec: SourceSpec, event_date: pd.Timestamp, cols: list) -> pd.DataFrame:
        p = self._build_month_path(spec, event_date)
        cache_key = f"daily::{p}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            df = cached.copy()
        else:
            if not p.exists():
                return pd.DataFrame(columns=["node_id", "date"] + cols)
            df = pd.read_parquet(p, columns=["node_id", "date"] + cols)
            self.cache[cache_key] = df
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    def _load_single_parquet(self, folder: Path, columns: list) -> pd.DataFrame:
        files = list(folder.glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=["node_id", "date"] + columns)
        df = pd.read_parquet(files[0], columns=["node_id", "date"] + columns)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    def _load_many_parquets_concat(self, folder: Path, pattern: str, columns: list) -> pd.DataFrame:
        files = list(folder.glob(pattern))
        if not files:
            return pd.DataFrame(columns=["node_id", "date"] + columns)
        dfs = []
        for f in files:
            d = pd.read_parquet(f, columns=["node_id", "date"] + columns)
            d["date"] = pd.to_datetime(d["date"]).dt.date
            if "abundance" in columns and f.stem.startswith("ebird_daily_"):
                species = f.stem.replace("ebird_daily_", "")
                d = d.rename(columns={"abundance": f"abundance__{species}"})
            dfs.append(d)
        out = dfs[0]
        for d in dfs[1:]:
            out = out.merge(d, on=["node_id", "date"], how="outer")
        return out
    
    def _load_ebird_weekly_iso(self, folder: Path, iso_week: int) -> pd.DataFrame:
        """
        Efficiently read only rows for the requested ISO week from each ebird_weekly_*.parquet,
        and only the columns we need. Returns a wide frame: node_id | eb_<species>...
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        normalized_week = int(iso_week)
        if normalized_week == 53:
            # The compact eBird weekly tables are keyed 1..52; use week 52 for the
            # short year-end spillover rather than dropping the feature entirely.
            normalized_week = 52
            print("[EBIRD][wk] remapping ISO week 53 -> 52 for weekly abundance lookup")

        cache_key = f"ebird_weekly::{folder}::{normalized_week}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        files = list(folder.glob("ebird_weekly_*.parquet"))
        if not files:
            return pd.DataFrame(columns=["node_id"])
    
        parts = []
        for f in files:
            sp = f.stem.replace("ebird_weekly_", "")
    
            # First read schema to decide which week column and abundance column exist
            meta = pq.ParquetFile(f)
            schema = meta.schema_arrow
    
            # decide week column
            week_col = "iso_week" if "iso_week" in schema.names else ("week" if "week" in schema.names else None)
            if week_col is None:
                continue
    
            # decide abundance column
            ab_col = "rel_abundance" if "rel_abundance" in schema.names else ("abundance" if "abundance" in schema.names else None)
            if ab_col is None:
                continue
    
            # pushdown filter to only read this week
            # NOTE: pandas engine='pyarrow' supports filters kwarg
            try:
                df = pd.read_parquet(
                    f,
                    columns=["node_id", week_col, ab_col],
                    engine="pyarrow",
                    filters=[(week_col, "=", normalized_week)],
                )
            except TypeError:
                # Older pandas/pyarrow without filters support: read then filter
                df = pd.read_parquet(f, columns=["node_id", week_col, ab_col])
                df = df[df[week_col] == normalized_week]
    
            if df.empty:
                continue
    
            df = df.rename(columns={ab_col: f"eb_{sp}"})[["node_id", f"eb_{sp}"]]
            parts.append(df)
    
        if not parts:
            return pd.DataFrame(columns=["node_id"])
    
        out = parts[0]
        for d in parts[1:]:
            out = out.merge(d, on="node_id", how="outer")
        self.cache[cache_key] = out
        return out.copy()

    def _load_nlcd_annual_with_fallback(self, spec: SourceSpec, year: int) -> pd.DataFrame:
        cache_key = f"nlcd_annual::{year}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.copy()

        path = spec.path / spec.pattern.format(yyyy=f"{year:04d}")
        if not path.exists():
            return pd.DataFrame(columns=["node_id"])

        nlcd = pd.read_parquet(path)
        if "tcc_percent" in nlcd.columns:
            nlcd = nlcd.rename(columns={"tcc_percent": "nlcd_canopy_pct"})

        keep_cols = ["node_id"] + [c for c in nlcd.columns if c not in {"year", "node_id"}]
        nlcd_keep = nlcd[keep_cols].copy()

        if "nlcd_canopy_pct" in nlcd_keep.columns and not nlcd_keep["nlcd_canopy_pct"].notna().any():
            fallback_canopy = None
            fallback_year = year - 1
            while fallback_year >= 2007:
                fallback_path = spec.path / spec.pattern.format(yyyy=f"{fallback_year:04d}")
                if not fallback_path.exists():
                    fallback_year -= 1
                    continue

                try:
                    canopy = pd.read_parquet(fallback_path, columns=["node_id", "tcc_percent"])
                except Exception:
                    fallback_year -= 1
                    continue

                if canopy.empty or not canopy["tcc_percent"].notna().any():
                    fallback_year -= 1
                    continue

                fallback_canopy = canopy.rename(columns={"tcc_percent": "nlcd_canopy_pct"})
                print(
                    f"[NLCD] requested year {year} has empty canopy; "
                    f"backfilling nlcd_canopy_pct from {fallback_year}"
                )
                break

            if fallback_canopy is not None:
                nlcd_keep = nlcd_keep.drop(columns=["nlcd_canopy_pct"], errors="ignore")
                nlcd_keep = nlcd_keep.merge(fallback_canopy, on="node_id", how="left", validate="1:1")

        self.cache[cache_key] = nlcd_keep
        return nlcd_keep.copy()
    
    def _load_usdm_filtered(self, path_or_dir: Path, event_date: pd.Timestamp, node_ids: np.ndarray) -> pd.DataFrame:
        """
        Read only USDM rows needed for (node_ids, date <= event_date).
        Supports a single parquet file (recommended) or a directory of parquets.
        """
        cols_try = ["node_id", "date", "usdm_severity", "dm_severity", "dm_class"]
    
        # --- Single-file fast path ---
        if path_or_dir.is_file():
            # read schema once to see what's available
            schema_cols = pd.read_parquet(path_or_dir, columns=None).columns
            use_cols = [c for c in cols_try if c in schema_cols]
            df = pd.read_parquet(path_or_dir, columns=use_cols)
            if df.empty:
                return pd.DataFrame(columns=["node_id", "date", "usdm_severity"])
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            df = df[df["date"] <= event_date]
            if len(node_ids) > 0 and "node_id" in df.columns:
                df = df[df["node_id"].isin(pd.Series(node_ids).astype(df["node_id"].dtype, errors="ignore"))]
            return df
    
        # --- Directory path: only enumerate *.parquet ---
        try:
            import pyarrow as pa
            import pyarrow.dataset as ds
            parquet_files = [str(p) for p in Path(path_or_dir).glob("*.parquet")]
            if not parquet_files:
                return pd.DataFrame(columns=["node_id", "date", "usdm_severity"])
            dataset = ds.dataset(parquet_files, format="parquet")
    
            names = set(dataset.schema.names)
            sev_col = "usdm_severity" if "usdm_severity" in names else ("dm_severity" if "dm_severity" in names else None)
            cols = ["node_id", "date"] + ([sev_col] if sev_col else []) + (["dm_class"] if "dm_class" in names else [])
    
            filt = (ds.field("date") <= pa.scalar(pd.Timestamp(event_date).to_pydatetime()))
            if node_ids.size > 0:
                filt = filt & (ds.field("node_id").isin(np.unique(node_ids.astype(np.int64)).tolist()))
            table = dataset.to_table(columns=cols, filter=filt)
            df = table.to_pandas()
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            return df
        except Exception as e:
            print(f"FeatureManager provider 'usdm_daily_nodes' warning (fallback to pandas): {e}")
    
        parts = []
        for p in Path(path_or_dir).glob("*.parquet"):
            d = pd.read_parquet(p)
            if d.empty:
                continue
            d["date"] = pd.to_datetime(d["date"]).dt.normalize()
            parts.append(d[["node_id","date"] + [c for c in ["usdm_severity","dm_severity","dm_class"] if c in d.columns]])
        if not parts:
            return pd.DataFrame(columns=["node_id", "date", "usdm_severity"])
        df = pd.concat(parts, ignore_index=True)
        df = df[df["date"] <= event_date]
        if node_ids.size > 0 and "node_id" in df.columns:
            df = df[df["node_id"].isin(pd.Series(node_ids).astype(df["node_id"].dtype, errors="ignore"))]
        return df




    def get_snapshot(self, node_ids: np.ndarray, event_date: pd.Timestamp, node_lookup: pd.DataFrame | None = None):

        """
        Returns node feature dataframe (indexed by node_id) for the given node_ids
        as-of event_date. Missing providers are non-fatal and will just yield NaNs.
        """
        event_ts = pd.to_datetime(event_date)          # full timestamp (hourly providers)
        event_date = event_ts.normalize()              # date-only (daily/annual providers)
        
        
        # === EBIRD DEBUG: which week are we asking for? ===
        _iso = int(event_ts.isocalendar().week)
        _alt = int(((event_ts.day_of_year - 1) // 7) + 1)   # crude 1..53 block-of-7 counter
        print(f"[EBIRD][wk] event_date={event_ts} | iso_week={_iso} | alt_week={_alt}")
        if _iso == 53:
            print("[EBIRD][wk][WARN] ISO week 53 encountered; eBird parquets are 1..52 so this week will read 0 rows.")
    
        # Base frame
        out = pd.DataFrame({"node_id": pd.Series(node_ids).astype("int64")}).drop_duplicates().reset_index(drop=True)
        print(f"[SNAPSHOT] start for event_ts={event_ts} event_date={event_date}")
        _dbg_cols("start.out", out.columns)
        # bring etgis crosswalk in (so we can map ACS keys)
        if node_lookup is not None and 'etgis_id' in node_lookup.columns:
            out = out.merge(
                node_lookup[['node_id', 'etgis_id']].drop_duplicates(),
                on='node_id', how='left', validate='1:1'
            )
            print(f"[FM:get_snapshot] crosswalk merged: has etgis_id? {'etgis_id' in out.columns} "
                  f"| etgis_id non-null={(out['etgis_id'].notna().mean() if 'etgis_id' in out.columns else 0):.3f}")
        else:
            print("[FM:get_snapshot] crosswalk not provided or missing 'etgis_id' column")
    
        # -------- STATIC features (cheap and stable) --------
        # Terrain
        terrain = self._load_parquet("terrain_static_ca/terrain_static_CA.parquet")
        p1 = self.project_root / "terrain_static_ca/terrain_static_CA.parquet"
        p2 = self.store_root   / "terrain_static_ca/terrain_static_CA.parquet"
        print(f"[DBG:terrain] try1={p1} exists?={p1.exists()} | try2={p2} exists?={p2.exists()}")
        
        if terrain.empty:
            print("[DBG:terrain] EMPTY dataframe (not merged).")
        else:
            print(f"[DBG:terrain] shape={terrain.shape} cols={list(terrain.columns)[:12]}")

        if not terrain.empty:
            # Derive aspect_sin/cos if aspect_deg present
            if "aspect_deg" in terrain.columns and "aspect_sin" not in terrain.columns:
                ang = np.deg2rad(pd.to_numeric(terrain["aspect_deg"], errors="coerce").fillna(0.0))
                terrain["aspect_sin"] = np.sin(ang).astype(np.float32)
                terrain["aspect_cos"] = np.cos(ang).astype(np.float32)
            out = out.merge(terrain, on="node_id", how="left")
    
        # Hydro / wetlands proximity
        hydro = self._load_parquet("hydro_wetlands/riparian_proximity.parquet")
        if not hydro.empty:
            # Normalize names
            rename = {
                'dist_m_to_nhd_flowline': 'dist_flowline_m',
                'dist_m_to_nhd_waterbody': 'dist_waterbody_m',
                'dist_m_to_nwi_wetland': 'dist_wetland_m'
            }
            hydro = hydro.rename(columns=rename)
            out = out.merge(hydro, on="node_id", how="left")
    
        # Network statics bundle (degree/density/voltage bins)
        for rel in [
            "network_static/node_degree.parquet",
            "network_static/node_density.parquet",
            "network_static/node_voltage_agg.parquet",
        ]:
            df = self._load_parquet(rel)
            if not df.empty:
                out = out.merge(df, on="node_id", how="left")
    
        # -------- TEMPORAL providers (daily, weekly_iso, weekly_daily small) --------
        for spec in self.registry:
            try:
                # inside the for spec in self.registry: loop
                if spec.kind == "hourly":
                    df = self._load_hourly_shard(spec, event_ts, spec.cols)
                    if df.empty:
                        if spec.name == "lightning_hourly":
                            out[f"{spec.prefix}count_10km"] = np.float32(0.0)
                            print("[LTG] no hourly shard rows available; defaulting ltg_count_10km=0.0")
                        continue
                
                    # keep rows up to the event hour
                    df = df[df["timestamp"] <= event_ts]
                    if df.empty:
                        if spec.name == "lightning_hourly":
                            out[f"{spec.prefix}count_10km"] = np.float32(0.0)
                            print("[LTG] no rows before event time; defaulting ltg_count_10km=0.0")
                        continue
                
                    # --- COALESCE: prefer GLM 10km if present (2018+), else SWDI tile CG (2007–2017) ---
                    g10 = df["glm_flash_count_r10km"] if "glm_flash_count_r10km" in df.columns else pd.Series(np.nan, index=df.index)
                    swd = df["swdi_tile_cg_count"]    if "swdi_tile_cg_count"    in df.columns else pd.Series(np.nan, index=df.index)
                    df["count_10km"] = g10.where(g10.notna(), swd).fillna(0.0).astype("float32")
                
                    # last as-of value per node (by hour)
                    df = df.sort_values(["node_id", "timestamp"]).groupby("node_id", as_index=False).last()
                
                    # merge only the standardized feature; final name: ltg_count_10km
                    df = df[["node_id", "count_10km"]].rename(columns={"count_10km": f"{spec.prefix}count_10km"})
                    out = out.merge(df, on="node_id", how="left")
                    out[f"{spec.prefix}count_10km"] = out[f"{spec.prefix}count_10km"].fillna(0.0).astype("float32")
                    continue


                if spec.kind == "daily":
                    # Load only the relevant monthly/year shard and keep rows up to event_date
                    df = self._load_daily_shard(spec, event_date, spec.cols)
                    if df.empty:
                        continue
                    # Keep ts as normalized Timestamp for clean comparisons
                    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
                    df = df[df["date"] <= event_date]
                    # last as-of per node
                    last = df.sort_values(["node_id", "date"]).groupby("node_id", as_index=False).last()
                    rename = {c: f"{spec.prefix}{c}" for c in spec.cols if c in last.columns}
                    last = last.rename(columns=rename).drop(columns=["date"], errors="ignore")
                    out = out.merge(last, on="node_id", how="left")
    
                elif spec.kind == "weekly_iso":
                    # eBird compact weekly: join on ISO week for event_date
                    wk = iso_week_of(event_date)
                    print(f"[EBIRD][wk] event_date={event_date} | iso_week={wk} | alt_week={(event_date.isocalendar().week)}")
                    df = self._load_ebird_weekly_iso(spec.path, wk)
                    if not df.empty:
                        pre_cols = set(out.columns)
                        out = out.merge(df, on="node_id", how="left", validate="1:1")
                        new_cols = [c for c in out.columns if c not in pre_cols]
                
                        # Diagnose what we actually merged
                        eb_cols = [c for c in new_cols if c.startswith("eb_")]
                        print(f"[EBIRD] merged species cols: {sorted(eb_cols)[:10]}{' ...' if len(eb_cols)>10 else ''}")
                        if len(eb_cols) == 0:
                            print("[EBIRD][WARN] no ebird species columns merged for this week")
                
                        # Synthesize presence if any species abundance > 0
                        if eb_cols:
                            out["eb_bird_presence"] = (out[eb_cols].fillna(0).max(axis=1) > 0).astype("float32")
                            cov = 1.0 - float(out["eb_bird_presence"].isna().mean())
                            pos = int((out["eb_bird_presence"] > 0).sum())
                            print(f"[EBIRD] eb_bird_presence coverage={cov:.3f} | positives={pos}")
                        else:
                            # keep the schema stable even if weekly abundance is unavailable
                            out["eb_bird_presence"] = np.float32(0.0)
                            print("[EBIRD] eb_bird_presence defaulted to 0.0 (no species columns)")
                    else:
                        out["eb_bird_presence"] = np.float32(0.0)
                        print("[EBIRD] _load_ebird_weekly_iso returned empty; defaulting eb_bird_presence=0.0")


                elif spec.kind == "weekly_daily":
                    if spec.name == "usdm_daily_nodes":
                        usdm_path = (spec.path / spec.pattern) if spec.pattern else spec.path
                        df = self._load_usdm_filtered(usdm_path, event_date, out["node_id"].to_numpy())

                        if df.empty:
                            continue
                        # Normalize date
                        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
                    
                        # Pick severity column name flexibly
                        if "usdm_severity" in df.columns:
                            sev_col = "usdm_severity"
                        elif "dm_severity" in df.columns:
                            sev_col = "dm_severity"
                        else:
                            sev_col = None
                    
                        if sev_col is None:
                            continue
                    
                        last = df.sort_values(["node_id", "date"]).groupby("node_id", as_index=False).last()
                        last = last.rename(columns={sev_col: "usdm_usdm_severity"}).drop(columns=["date"], errors="ignore")
                        out = out.merge(last, on="node_id", how="left")
                        continue

    
                elif spec.kind == "static":
                    # Already merged statics above; skip here to avoid reading twice.
                    continue
                elif spec.kind == "annual":
                    # As-of by year: use latest row with year <= event.year
                    year = int(event_date.year)
                    # ACS: single parquet file
                    if spec.name == "acs_annual_nodes":
                        cache_key = f"acs_annual::{year}"
                        cached = self.cache.get(cache_key)
                        if cached is not None:
                            out = out.merge(cached.copy(), on="node_id", how="left")
                            continue
                        files = list(spec.path.glob(spec.pattern)) if spec.pattern else list(spec.path.glob("*.parquet"))
                        if files:
                            acs = pd.read_parquet(files[0])
                            
                            # === ACS DEBUG: entry ===
                            print(f"[ACS] files_found={len(files)} first_file={files[0].name}")
                            print(f"[ACS] raw shape={acs.shape} cols(sample)={list(acs.columns)[:12]}")
                            if 'node_id' in acs.columns:
                                print(f"[ACS] raw node_id dtype={acs['node_id'].dtype}")
                                sample_ids = acs['node_id'].astype(str).dropna().head(5).tolist()
                                print(f"[ACS] sample node_id values={sample_ids}")
                            else:
                                print("[ACS][WARN] 'node_id' not in ACS columns")
                            
                            if 'year' in acs.columns:
                                acs = acs[pd.to_numeric(acs['year'], errors='coerce') <= year]
                                
                                print(f"[ACS] after year<={year}: shape={acs.shape} "
                                  f"| year range=({acs['year'].min() if 'year' in acs.columns else None}, "
                                  f"{acs['year'].max() if 'year' in acs.columns else None})")

                                
                                if not acs.empty:
                                    acs = acs.sort_values(['node_id','year']).drop_duplicates('node_id', keep='last')
                                    # Diagnose whether 'node_id' looks numeric or ETGIS (alpha) key
                                    alpha_like = False
                                    if 'node_id' in acs.columns:
                                        try:
                                            alpha_like = acs['node_id'].astype(str).str.contains('[A-Za-z]').any()
                                        except Exception:
                                            alpha_like = True
                                    print(f"[ACS] post-dedupe shape={acs.shape} | node_id dtype={acs['node_id'].dtype if 'node_id' in acs.columns else '(missing)'} "
                                          f"| alpha_like={alpha_like}")
                                    print(f"[ACS] out has etgis_id? {'etgis_id' in out.columns} | out node_id dtype={out['node_id'].dtype}")

                                    # --- replace from here (your current `keep = ...` line) ---
                                    keep = ['node_id'] + [c for c in ['pop_total','mhi','poverty_rate'] if c in acs.columns]
                                    
                                    if alpha_like:
                                        # ACS 'node_id' is actually an ETGIS-style key like 'POLS...' or 'TWRS...'
                                        if 'etgis_id' not in out.columns:
                                            print("[FM:ACS][WARN] Missing etgis_id crosswalk in snapshot; skipping ACS merge for this event")
                                        else:
                                            # 1) Rename ACS key and keep only needed columns
                                            acs_etg = acs.rename(columns={'node_id': 'etgis_id'})
                                            keep_etg = ['etgis_id'] + [c for c in ['pop_total','mhi','poverty_rate'] if c in acs_etg.columns]
                                            acs_etg = acs_etg[keep_etg]
                                            print(f"[ACS/etgis] keep cols={keep_etg} | shape={acs_etg.shape}")
                                    
                                            # 2) Map ETGIS -> numeric node_id via crosswalk in `out`
                                            cross = out[['node_id','etgis_id']].drop_duplicates()
                                            acs_map = acs_etg.merge(cross, on='etgis_id', how='left', validate='m:1')
                                            matched = acs_map['node_id'].notna().sum()
                                            print(f"[ACS/etgis] after crosswalk join: shape={acs_map.shape} | matched node_id rows={matched}")
                                    
                                            # 3) Drop etgis_id, prefix feature names, and merge on numeric node_id
                                            acs_map = acs_map.drop(columns=['etgis_id'])
                                            acs_map = acs_map.rename(columns={c: f"acs_{c}" for c in keep_etg if c not in ('node_id','etgis_id')})
                                            self.cache[cache_key] = acs_map[["node_id"] + [c for c in acs_map.columns if c != "node_id"]].copy()
                                    
                                            pre_cols = set(out.columns)
                                            out = out.merge(acs_map, on='node_id', how='left')
                                            added = [c for c in out.columns if c not in pre_cols]
                                            nn = {c: float(1.0 - out[c].isna().mean()) for c in added if c.startswith('acs_')}
                                            print(f"[FM:ACS] merged via etgis_id; added={added[:10]} | non-null={ {k: round(v,3) for k,v in nn.items()} }")
                                    
                                    else:
                                        # Numeric node_id path (your original logic)
                                        acs_num = acs[keep]
                                        print(f"[ACS/numeric] keep cols={keep} | shape={acs_num.shape} | acs node_id dtype pre-cast={acs_num['node_id'].dtype}")
                                    
                                        if 'node_id' in acs_num.columns and 'node_id' in out.columns and acs_num['node_id'].dtype != out['node_id'].dtype:
                                            try:
                                                acs_num['node_id'] = acs_num['node_id'].astype(out['node_id'].dtype, copy=False)
                                            except Exception as e:
                                                print(f"[FM:ACS] cast node_id {acs_num['node_id'].dtype} -> {out['node_id'].dtype} failed: {e}")
                                        print(f"[ACS/numeric] node_id dtype post-cast={acs_num['node_id'].dtype}")
                                    
                                        acs_num = acs_num.rename(columns={c: f"acs_{c}" for c in keep if c != 'node_id'})
                                        self.cache[cache_key] = acs_num.copy()
                                        pre_cols = set(out.columns)
                                        out = out.merge(acs_num, on='node_id', how='left')
                                        added = [c for c in out.columns if c not in pre_cols]
                                        nn = {c: float(1.0 - out[c].isna().mean()) for c in added if c.startswith('acs_')}
                                        print(f"[FM:ACS] merged via node_id; added={added[:10]} | non-null={ {k: round(v,3) for k,v in nn.items()} }")
                                    # --- replace until here ---

                    # NLCD: yearly file by pattern
                    elif spec.name == "nlcd_annual":
                        nlcd_keep = self._load_nlcd_annual_with_fallback(spec, year)
                        if not nlcd_keep.empty:
                            out = out.merge(nlcd_keep, on='node_id', how='left')
                elif spec.kind == "step":
                    # LANDFIRE fuels: choose latest release per node/product and pivot
                    cache_key = f"step::{spec.name}"
                    cached = self.cache.get(cache_key)
                    if cached is not None:
                        out = out.merge(cached.copy(), on="node_id", how="left")
                        continue
                    files = list(spec.path.glob(spec.pattern)) if spec.pattern else list(spec.path.glob("*.parquet"))
                    if files:
                        lf = pd.read_parquet(files[0])
                        # Expect: node_id, product, release, fuel_code
                        if {'node_id','product','release','fuel_code'}.issubset(lf.columns):
                            # For each node_id,product pick max release
                            lf_sorted = lf.sort_values(['node_id','product','release']).drop_duplicates(['node_id','product'], keep='last')
                            # pivot to columns like lf_fuel_code_13/40 if products are FBFM13/FBFM40
                            # Normalize product labels
                            lf_sorted['product'] = lf_sorted['product'].astype(str)
                            mapping = {
                                'FBFM13': 'lf_fuel_code_13',
                                'FBFM40': 'lf_fuel_code_40'
                            }
                            lf_sorted['feature_name'] = lf_sorted['product'].map(mapping)
                            # Keep only known products
                            lf_sorted = lf_sorted[lf_sorted['feature_name'].notna()]
                            if not lf_sorted.empty:
                                wide = lf_sorted.pivot(index='node_id', columns='feature_name', values='fuel_code').reset_index()
                                self.cache[cache_key] = wide.copy()
                                out = out.merge(wide, on='node_id', how='left')
    
            except Exception as e:
                print(f"FeatureManager provider '{spec.name}' warning: {e}")
    
        # -------- Add month-of-year cyclic encoding (lightweight) --------
        tmp = out.assign(event_date=event_ts)
        tmp = add_month_cyclical(tmp, "event_date").drop(columns=["event_date"], errors="ignore")
        
        # Assert on tmp (where the month columns were just created)
        assert "month_sin" in tmp.columns and "month_cos" in tmp.columns, \
            f"Missing month cyclics right after add_month_cyclical for {event_ts=}"
        
        out = tmp
        print("[MONTH] just-added ->", [c for c in ["month_sin","month_cos"] if c in out.columns])
        
        # Guard: do any existing columns in 'out' share the 'month_' prefix from earlier merges?
        monthish = [c for c in out.columns if c.startswith("month_")]
        if set(monthish) - {"month_sin","month_cos"}:
            print(f"[MONTH][WARN] other month_* columns present: {sorted(set(monthish) - {'month_sin','month_cos'})}")
        
        # Finalize
        has_sin = "month_sin" in out.columns
        has_cos = "month_cos" in out.columns
        dups_before = list(out.columns[out.columns.duplicated(keep=False)])
        print(f"[DBG:get_snapshot:before_dedup] cols={len(out.columns)} month_sin={has_sin} month_cos={has_cos}")
        if dups_before:
            print(f"[DBG:get_snapshot:before_dedup] duplicated columns: {dups_before}")

        
        out = out.loc[:, ~out.columns.duplicated(keep="first")]
        if not {"month_sin","month_cos"}.issubset(out.columns):
            missing = {"month_sin","month_cos"} - set(out.columns)
            print(f"[MONTH][ALERT] missing AFTER de-dup: {sorted(missing)}")
            # print the first offending spec if you detected it earlier
        
        dups_after = list(out.columns[out.columns.duplicated(keep=False)])
        print(f"[DBG:get_snapshot:after_dedup] cols={len(out.columns)} "
              f"month_sin={'month_sin' in out.columns} month_cos={'month_cos' in out.columns}")
        if dups_after:
            print(f"[DBG:get_snapshot:after_dedup] duplicated columns remain: {dups_after}")
        
        
        node_df = out.set_index("node_id")
        return {"node": node_df, "edge": None, "meta": {"lookup_ts": event_ts, "lookup_date": event_date}}



    def write_manifest(self, processed_dir: str, node_columns: list, edge_columns: list) -> None:
        """Write features manifest for reproducible column ordering."""
        manifest = {
            "node_feature_names": node_columns,
            "edge_feature_names": edge_columns,
        }
        out = Path(processed_dir) / "features_manifest.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)


