from __future__ import annotations

import json
import shutil
import datetime as _dt
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from graph_builder_temporal_v4 import PGEGraphBuilderTemporalV4, TEMPORAL_SHARED_ASSET_FILES


DEFAULT_HORIZONS = (1, 3, 7, 14, 30)

BENCHMARK_SHARED_ASSET_FILES = tuple(
    list(TEMPORAL_SHARED_ASSET_FILES)
    + [
        "matched_ignition_catalog.csv.gz",
        "daily_anchor_config.json",
    ]
)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str))
            f.write("\n")


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _copy_if_needed(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    if dst.exists():
        try:
            if dst.stat().st_size == src.stat().st_size:
                return False
        except OSError:
            pass
    if src.is_dir():
        if dst.exists():
            return False
        shutil.copytree(src, dst)
        return True
    shutil.copy2(src, dst)
    return True


def materialize_shared_assets_temporal_benchmark_ignition_v1(shared_dir: str | Path, shard_dir: str | Path) -> list[str]:
    shared_dir = Path(shared_dir)
    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for name in BENCHMARK_SHARED_ASSET_FILES:
        if _copy_if_needed(shared_dir / name, shard_dir / name):
            copied.append(name)
    return copied


def materialize_shared_assets_temporal_benchmark_v5(shared_dir: str | Path, shard_dir: str | Path) -> list[str]:
    """Backward-compatible alias."""
    return materialize_shared_assets_temporal_benchmark_ignition_v1(shared_dir, shard_dir)


def bootstrap_shared_dir(source_dir: str | Path, target_dir: str | Path) -> list[str]:
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for item in source_dir.iterdir():
        dst = target_dir / item.name
        if _copy_if_needed(item, dst):
            copied.append(item.name)
    return copied


def _normalize_date(value: str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


class PGEGraphBuilderTemporalBenchmarkIgnitionV1(PGEGraphBuilderTemporalV4):
    """
    Daily-anchor temporal benchmark builder for ignition forecasting.

    This version keeps the temporal feature logic from temporal_v4, but changes
    the target structure entirely:
    - one graph snapshot per anchor date
    - multi-horizon ignition label sidecars
    - node-level and coarse-level multi-label positives
    """

    SNAPSHOT_PRUNE = [
        "volt_bin_lt60",
        "volt_bin_60_115",
        "volt_bin_115_230",
        "volt_bin_230_500",
        "volt_bin_gte500",
        "volt_max_kv",
        "node_density_500m",
        "nld_sm_10_40cm",
        "nld_sm_40_100cm",
        "nld_sm_100_200cm",
        "ltg_glm_flash_count_r1km",
        "ltg_glm_flash_count_r10km",
        "ltg_swdi_tile_cg_count",
        "ltg_glm_flash_count_r2km",
        "aspect_deg",
        "tpi_300m",
        "tri_1km",
        "relief_1km",
        "tpi_1km",
        "multi_pole_flag_binary",
        "dist_flowline_m",
        "dist_waterbody_m",
        "dist_wetland_m",
        "within_30m_riparian",
        "within_100m_riparian",
        "wx_daily_mean_ws",
        "usdm_dm_class",
        "lf_fuel_code_40",
        "acs_poverty_rate",
        "etgis_id",
        "aspect_sin",
        "aspect_cos",
        "elev_m",
    ]

    PROTECTED_COLS = {"month_sin", "month_cos", "eb_bird_presence"}

    def process_failure_events(self):
        """Process ignition events, normalize timestamps, filter, and sort."""
        print("Processing ignition events...")

        df = self.failures.reset_index(drop=True).copy()
        if "ignition_ind" not in df.columns:
            raise RuntimeError("Expected ignition_ind in raw event table for ignition benchmark.")
        df = df[df["ignition_ind"].fillna(0).astype(int) == 1].copy()
        coverage = self._compute_dataset_coverage()

        df["__row_idx"] = df.index.astype("int64")
        if "struture_no_allFailure" in df.columns:
            df = df.rename(columns={"struture_no_allFailure": "structure_no_allFailure"})

        if "Cause_driver" in df.columns:
            self.failure_categories = pd.Categorical(df["Cause_driver"].fillna("unknown"))
            self.category_mapping = dict(enumerate(self.failure_categories.categories))
            df["__reason_code"] = self.failure_categories.codes.astype("int32")
        else:
            self.failure_categories = None
            self.category_mapping = None
            df["__reason_code"] = 0

        def _coerce_date(val):
            if pd.isna(val):
                return pd.NaT
            if isinstance(val, (pd.Timestamp, _dt.datetime, _dt.date)):
                try:
                    return pd.Timestamp(val).normalize()
                except Exception:
                    return pd.NaT
            s = str(val).strip()
            if not s:
                return pd.NaT
            try:
                return pd.to_datetime(s, errors="coerce").normalize()
            except Exception:
                return pd.NaT

        def _coerce_time(val):
            if pd.isna(val):
                return None
            if isinstance(val, _dt.time):
                return val
            if isinstance(val, (pd.Timestamp, _dt.datetime)):
                return val.time()
            s = str(val).strip()
            if not s or s.lower() in ("nan", "none"):
                return None
            s = s.replace(".", ":")
            if re.fullmatch(r"\d:\d{2}(\s*[AP]M)?", s, flags=re.IGNORECASE):
                s = "0" + s
            for fmt in ("%H:%M",):
                try:
                    return pd.to_datetime(s, format=fmt, errors="raise").time()
                except Exception:
                    pass
            try:
                return pd.to_datetime(s, errors="raise").time()
            except Exception:
                return None

        dates = df.get("date_allFailure", pd.Series(index=df.index, dtype=object)).apply(_coerce_date)
        raw_times = df.get("ignition_time", pd.Series(index=df.index, dtype=object)).apply(_coerce_time)
        fallback_time = _dt.time(12, 0)
        times = [t if t is not None else fallback_time for t in raw_times]

        df["__ts"] = [
            (pd.Timestamp.combine(d.date(), t) if pd.notna(d) else pd.NaT)
            for d, t in zip(dates, times)
        ]

        before = len(df)
        df = df.dropna(subset=["__ts"]).copy()
        dropped = before - len(df)
        if dropped:
            print(f"[IGNITION_EVENTS] Dropped {dropped} rows due to missing/invalid dates.")

        df = df.sort_values(["__ts", "__row_idx"]).reset_index(drop=True)
        df["__event_date"] = pd.to_datetime(df["__ts"]).dt.normalize()
        df["__event_kind"] = "ignition"

        valid_dates = coverage["valid_dates"]
        weather_dates = coverage["weather_available_dates"]
        nldas_dates = coverage["nldas_available_dates"]
        imputed_dates = coverage["weather_imputed_dates"]

        unsupported_weather = ~df["__event_date"].isin(weather_dates)
        unsupported_nldas = ~df["__event_date"].isin(nldas_dates)
        imputed_weather = df["__event_date"].isin(imputed_dates)
        unsupported_overlap = ~df["__event_date"].isin(valid_dates)

        print(
            "[IGNITION_FILTER] "
            f"outside_weather={int(unsupported_weather.sum())} | "
            f"outside_nldas={int(unsupported_nldas.sum())} | "
            f"imputed_weather={int(imputed_weather.sum())}"
        )

        self.event_filter_summary = {
            "event_kind": "ignition",
            "positive_rows_before_date_filter": int(before),
            "dropped_invalid_timestamp": int(dropped),
            "outside_weather": int(unsupported_weather.sum()),
            "outside_nldas": int(unsupported_nldas.sum()),
            "imputed_weather": int(imputed_weather.sum()),
            "kept_valid_events": int((~unsupported_overlap).sum()),
        }
        if imputed_weather.any():
            print(f"[IGNITION_FILTER] dropping {int(imputed_weather.sum())} events on imputed-weather days")

        df = df[~unsupported_overlap].copy()
        self.failures_processed = df
        self.ignitions_processed = df
        print(
            f"Processed {len(self.failures_processed)} ignition events "
            f"(first={self.failures_processed['__ts'].min()}, last={self.failures_processed['__ts'].max()})"
        )
        if self.category_mapping:
            print(f"Ignition categories ({len(self.category_mapping)}): {list(self.category_mapping.values())}")

    def build_matched_ignition_catalog(self) -> pd.DataFrame:
        if self.failures_processed is None:
            raise RuntimeError("failures_processed is required before matching ignitions.")

        node_lookup = self.node_lookup
        if node_lookup is None:
            raise RuntimeError("node_lookup is required before matching ignitions.")

        structure_lookup: dict[str, int] = {}
        struct_lookup: dict[str, int] = {}
        nodeid_to_etgis: dict[int, str] = {}

        for row in node_lookup.itertuples(index=False):
            node_id = int(getattr(row, "node_id"))
            etl_key = str(getattr(row, "sap_func_loc_no", "")).strip()
            struct_key = str(getattr(row, "structure_no", "")).strip()
            etgis_id = getattr(row, "etgis_id", None)
            if etl_key and etl_key != "nan":
                structure_lookup[etl_key] = node_id
            if struct_key and struct_key != "nan":
                struct_lookup[struct_key] = node_id
            if etgis_id is not None:
                etgis_text = str(etgis_id).strip()
                if etgis_text and etgis_text != "nan":
                    nodeid_to_etgis[node_id] = etgis_text

        rows: list[dict] = []
        no_match = 0
        for _, ignition_event in self.failures_processed.sort_values(["__ts", "__row_idx"]).iterrows():
            etl_key = str(ignition_event.get("ETL_no_allFailure", "")).strip()
            struct_key = str(ignition_event.get("structure_no_allFailure", "")).strip()

            failed_node_id = None
            match_method = None
            failed_structure_id = None

            if etl_key and etl_key in structure_lookup:
                failed_node_id = int(structure_lookup[etl_key])
                match_method = "etl"
                failed_structure_id = nodeid_to_etgis.get(
                    failed_node_id,
                    str(self.structures_processed.iloc[failed_node_id]["etgis_id"]),
                )
            elif struct_key and struct_key in struct_lookup:
                failed_node_id = int(struct_lookup[struct_key])
                match_method = "struct"
                failed_structure_id = nodeid_to_etgis.get(
                    failed_node_id,
                    str(self.structures_processed.iloc[failed_node_id]["etgis_id"]),
                )
            else:
                no_match += 1
                continue

            rows.append(
                {
                    "source_row": int(ignition_event["__row_idx"]),
                    "event_ts": str(pd.Timestamp(ignition_event["__ts"]).isoformat()),
                    "event_date": str(_normalize_date(ignition_event["__event_date"]).date()),
                    "failed_node_id": int(failed_node_id),
                    "ignited_node_id": int(failed_node_id),
                    "failed_structure_id": str(failed_structure_id),
                    "failure_reason": int(ignition_event.get("__reason_code", 0)),
                    "ignition_reason": int(ignition_event.get("__reason_code", 0)),
                    "ignition_timestamp": str(pd.Timestamp(ignition_event["__ts"]).isoformat()),
                    "cause_driver": str(ignition_event.get("Cause_driver", "unknown")),
                    "wildfire_name": str(ignition_event.get("wildfire_name", "")),
                    "match_method": str(match_method),
                    "etl_key": etl_key,
                    "struct_key": struct_key,
                    "ignition_ind": 1,
                }
            )

        matched = pd.DataFrame(rows)
        if matched.empty:
            raise RuntimeError("No ignition events could be matched to nodes for benchmark labels.")

        matched["event_ts"] = pd.to_datetime(matched["event_ts"])
        matched["event_date"] = pd.to_datetime(matched["event_date"]).dt.normalize()

        print(
            f"[IGNITION_DAILY_BENCH] matched ignition catalog ready: matched={len(matched)} "
            f"| unmatched={no_match}"
        )
        return matched

    def build_matched_failure_catalog(self) -> pd.DataFrame:
        """Backward-compatible alias expected by downstream benchmark code."""
        return self.build_matched_ignition_catalog()

    def build_anchor_dates(
        self,
        *,
        cadence_days: int,
        start_date: str | None,
        end_date: str | None,
        max_anchors: int | None,
    ) -> list[pd.Timestamp]:
        if self.failures_processed is None:
            raise RuntimeError("failures_processed is required before building anchor dates.")

        coverage = self._compute_dataset_coverage()
        valid_dates = sorted(_normalize_date(d) for d in pd.to_datetime(list(coverage["valid_dates"])))
        valid_set = set(valid_dates)

        default_start = _normalize_date(self.failures_processed["__event_date"].min())
        default_end = _normalize_date(self.failures_processed["__event_date"].max())
        start = _normalize_date(start_date) if start_date else default_start
        end = _normalize_date(end_date) if end_date else default_end

        if end < start:
            raise ValueError(f"end_date must be >= start_date, got {start}..{end}")

        anchors: list[pd.Timestamp] = []
        current = start
        step = max(1, int(cadence_days))
        while current <= end:
            if current in valid_set:
                anchors.append(current)
            current = current + pd.Timedelta(days=step)

        if max_anchors is not None:
            anchors = anchors[: int(max_anchors)]

        if not anchors:
            raise RuntimeError("No valid anchor dates found for the requested date range.")

        print(
            f"[DAILY_BENCH] anchor dates ready: count={len(anchors)} "
            f"| first={anchors[0].date()} | last={anchors[-1].date()} | cadence_days={step}"
        )
        return anchors

    def _prepare_snapshot_dataframe(self, anchor_date: pd.Timestamp, temporal_node_features: np.ndarray) -> np.ndarray:
        self._ensure_temporal_feature_manager()

        snapshot = self.feature_manager.get_snapshot(
            node_ids=self.node_lookup["node_id"].values,
            event_date=anchor_date,
            node_lookup=self.node_lookup[["node_id", "etgis_id"]],
        )
        if snapshot is None or snapshot.get("node") is None:
            raise ValueError(f"FeatureManager returned no node snapshot for {anchor_date.date()}")

        snap_df = snapshot["node"]
        if snap_df.index.name == "node_id":
            snap_df = snap_df.reset_index()

        if "node_id" not in snap_df.columns:
            for idcol in ("etgis_id", "structure_id"):
                if idcol in snap_df.columns:
                    snap_df = snap_df.rename(columns={idcol: "node_id"})
                    break
        if "node_id" not in snap_df.columns:
            raise ValueError("Snapshot is missing 'node_id'; cannot align benchmark graph features.")

        ordered_ids = self.node_lookup[["node_id"]].copy()
        snap_df = ordered_ids.merge(snap_df, on="node_id", how="left").set_index("node_id")

        eb_cols = [c for c in snap_df.columns if c.startswith("eb_")]
        if eb_cols and "eb_bird_presence" not in snap_df.columns:
            snap_df["eb_bird_presence"] = snap_df[eb_cols].sum(axis=1, skipna=True)
        if eb_cols:
            drop_cols = [c for c in eb_cols if c != "eb_bird_presence"]
            if drop_cols:
                snap_df = snap_df.drop(columns=drop_cols, errors="ignore")

        if "dm_class" in snap_df.columns:
            map_dm = {"None": np.nan, "D0": 0, "D1": 1, "D2": 2, "D3": 3, "D4": 4}
            snap_df["usdm_dm_class"] = snap_df["dm_class"].map(map_dm)
            snap_df = snap_df.drop(columns=["dm_class"])

        drop_provenance = [c for c in ("source_landcover", "source_tcc") if c in snap_df.columns]
        if drop_provenance:
            snap_df = snap_df.drop(columns=drop_provenance)

        stable_defaults = {
            "ltg_count_10km": np.float32(0.0),
            "eb_bird_presence": np.float32(0.0),
        }
        for col, default in stable_defaults.items():
            if col not in snap_df.columns or snap_df[col].isna().all():
                snap_df[col] = default

        snap_df = snap_df.reindex(self.node_lookup["node_id"].values)

        prune_cols = [c for c in self.SNAPSHOT_PRUNE if c not in self.PROTECTED_COLS]
        snap_df = snap_df.drop(columns=[c for c in prune_cols if c in snap_df.columns], errors="ignore")

        non_num = [c for c in snap_df.columns if not is_numeric_dtype(snap_df[c].dtype)]
        if non_num:
            snap_df[non_num] = snap_df[non_num].apply(pd.to_numeric, errors="coerce")

        required = ["month_sin", "month_cos"]
        for col in required:
            if col not in snap_df.columns:
                snap_df[col] = np.nan

        if self.feature_schema is None:
            self.feature_schema = list(snap_df.columns)
        else:
            missing = [c for c in self.feature_schema if c not in snap_df.columns]
            extra = [c for c in snap_df.columns if c not in self.feature_schema]
            for col in missing:
                snap_df[col] = np.nan
            if extra:
                snap_df = snap_df.drop(columns=extra, errors="ignore")
            snap_df = snap_df.reindex(columns=self.feature_schema)

        all_nan_cols = [c for c in snap_df.columns if snap_df[c].isna().all()]
        if all_nan_cols:
            raise ValueError(
                f"Anchor {anchor_date.date()} has all-NaN columns after schema alignment: {all_nan_cols[:8]}"
            )

        if self.impute_values is None:
            impute: dict[str, np.float32] = {}
            for col in self.feature_schema:
                series = pd.to_numeric(snap_df[col], errors="coerce")
                if series.notna().any():
                    med = np.nanmedian(series.to_numpy(dtype="float32"))
                    if not np.isnan(med):
                        impute[col] = np.float32(med)
            self.impute_values = impute

        for col in snap_df.columns:
            if not is_numeric_dtype(snap_df[col]):
                snap_df[col] = pd.to_numeric(snap_df[col], errors="coerce")
            if col in self.impute_values and snap_df[col].isna().any():
                snap_df[col] = snap_df[col].fillna(self.impute_values[col])

        if snap_df.isna().any().any():
            residual = [c for c in snap_df.columns if snap_df[c].isna().any()]
            raise ValueError(f"Anchor {anchor_date.date()} still has residual NaNs after imputation: {residual[:8]}")

        snap_arr = snap_df.astype("float32", copy=False).to_numpy()
        if snap_arr.shape[0] != len(self.node_lookup):
            raise RuntimeError(
                f"Snapshot row count mismatch for {anchor_date.date()}: {snap_arr.shape[0]} vs {len(self.node_lookup)}"
            )

        temporal_node_features = np.concatenate([temporal_node_features, snap_arr], axis=1)
        if self.node_feature_names is None:
            self.node_feature_names = list(self.feature_names) + list(snap_df.columns)
        return temporal_node_features.astype("float32", copy=False)

    def _build_horizon_label_payload(
        self,
        *,
        anchor_date: pd.Timestamp,
        events_by_date: dict[pd.Timestamp, pd.DataFrame],
        horizons: Iterable[int],
        node_to_part_by_k: dict[str, np.ndarray],
        last_observed_event_date: pd.Timestamp,
    ) -> tuple[dict[str, np.ndarray], dict]:
        arrays: dict[str, np.ndarray] = {}
        metadata: dict[str, dict] = {}

        for horizon in horizons:
            horizon = int(horizon)
            tag = f"h{horizon:02d}d"
            window_dates = [
                anchor_date + pd.Timedelta(days=offset)
                for offset in range(1, horizon + 1)
            ]
            frames = [events_by_date[d] for d in window_dates if d in events_by_date]
            if frames:
                horizon_events = pd.concat(frames, ignore_index=True)
            else:
                horizon_events = pd.DataFrame(
                    columns=["source_row", "failed_node_id", "failure_reason", "event_date"]
                )

            available = bool(anchor_date + pd.Timedelta(days=horizon) <= last_observed_event_date)
            arrays[f"source_rows_{tag}"] = (
                horizon_events["source_row"].to_numpy(dtype=np.int64)
                if not horizon_events.empty
                else np.array([], dtype=np.int64)
            )
            arrays[f"reason_codes_{tag}"] = (
                horizon_events["failure_reason"].to_numpy(dtype=np.int16)
                if not horizon_events.empty
                else np.array([], dtype=np.int16)
            )

            if horizon_events.empty:
                node_ids = np.array([], dtype=np.int32)
                node_counts = np.array([], dtype=np.int32)
            else:
                node_ids, node_counts = np.unique(
                    horizon_events["failed_node_id"].to_numpy(dtype=np.int32),
                    return_counts=True,
                )
            arrays[f"node_ids_{tag}"] = node_ids.astype(np.int32, copy=False)
            arrays[f"node_counts_{tag}"] = node_counts.astype(np.int32, copy=False)

            meta = {
                "available": available,
                "event_count": int(len(horizon_events)),
                "positive_node_count": int(len(node_ids)),
            }

            event_node_ids = (
                horizon_events["failed_node_id"].to_numpy(dtype=np.int32)
                if not horizon_events.empty
                else np.array([], dtype=np.int32)
            )
            for k_tag, node_to_part in node_to_part_by_k.items():
                if event_node_ids.size == 0:
                    part_ids = np.array([], dtype=np.int32)
                    part_counts = np.array([], dtype=np.int32)
                else:
                    event_parts = node_to_part[event_node_ids]
                    part_ids, part_counts = np.unique(event_parts.astype(np.int32), return_counts=True)
                arrays[f"part_ids_{k_tag}_{tag}"] = part_ids.astype(np.int32, copy=False)
                arrays[f"part_counts_{k_tag}_{tag}"] = part_counts.astype(np.int32, copy=False)
                meta[f"positive_parts_{k_tag}"] = int(len(part_ids))

            metadata[tag] = meta

        return arrays, metadata

    def _collect_existing_anchor_dates(self, output_dir: Path) -> set[str]:
        graphs_dir = output_dir / "graphs"
        labels_dir = output_dir / "labels"
        meta_dir = output_dir / "meta"
        if not graphs_dir.exists() or not labels_dir.exists() or not meta_dir.exists():
            return set()

        existing: set[str] = set()
        for graph_path in graphs_dir.glob("graph_*.npy"):
            tag = graph_path.stem.replace("graph_", "")
            if (labels_dir / f"labels_{tag}.npz").exists() and (meta_dir / f"meta_{tag}.json").exists():
                existing.add(tag)
        return existing

    def build_daily_anchor_graphs(
        self,
        *,
        anchor_dates: list[pd.Timestamp],
        matched_catalog: pd.DataFrame,
        horizons: Iterable[int],
        node_to_part_by_k: dict[str, np.ndarray],
        existing_output_dir: Optional[str | Path] = None,
    ) -> dict:
        self._ensure_temporal_feature_manager()

        output_dir = Path(existing_output_dir) if existing_output_dir is not None else self.output_dir
        graphs_dir = ensure_dir(output_dir / "graphs")
        labels_dir = ensure_dir(output_dir / "labels")
        meta_dir = ensure_dir(output_dir / "meta")
        existing_index_path = output_dir / "anchor_index.jsonl"

        existing_tags = self._collect_existing_anchor_dates(output_dir)
        anchor_dates = sorted(_normalize_date(d) for d in anchor_dates)
        remaining_dates = [d for d in anchor_dates if d.strftime("%Y%m%d") not in existing_tags]
        print(
            f"[DAILY_BENCH] remaining anchors to build: {len(remaining_dates)} / {len(anchor_dates)} "
            f"for output_dir={output_dir}"
        )

        years = sorted({int(d.year) for d in remaining_dates})
        temporal_features_cache: dict[int, tuple[np.ndarray, list[str]]] = {}
        for year in years:
            cached = self.load_cached_temporal_node_features(year)
            if cached is not None:
                temporal_features_cache[year] = (cached, self.feature_names)
            else:
                temporal_features_cache[year] = self.compute_temporal_node_features(pd.Timestamp(f"{year}-07-01"))

        matched_catalog = matched_catalog.copy()
        matched_catalog["event_date"] = pd.to_datetime(matched_catalog["event_date"]).dt.normalize()
        events_by_date = {
            _normalize_date(date): frame.reset_index(drop=True)
            for date, frame in matched_catalog.groupby("event_date", sort=True)
        }
        last_observed_event_date = _normalize_date(matched_catalog["event_date"].max())

        anchor_rows: list[dict] = []
        if existing_index_path.exists():
            with open(existing_index_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        anchor_rows.append(json.loads(line))
        skipped: list[dict] = []
        for anchor_date in remaining_dates:
            date_tag = anchor_date.strftime("%Y%m%d")
            try:
                base_features, _ = temporal_features_cache[int(anchor_date.year)]
                node_features = self._prepare_snapshot_dataframe(anchor_date, base_features)
                label_arrays, label_meta = self._build_horizon_label_payload(
                    anchor_date=anchor_date,
                    events_by_date=events_by_date,
                    horizons=horizons,
                    node_to_part_by_k=node_to_part_by_k,
                    last_observed_event_date=last_observed_event_date,
                )

                graph_payload = {
                    "anchor_date": str(anchor_date.date()),
                    "node_features": node_features,
                    "num_nodes": int(node_features.shape[0]),
                    "num_features": int(node_features.shape[1]),
                }
                np.save(graphs_dir / f"graph_{date_tag}.npy", graph_payload)
                np.savez_compressed(labels_dir / f"labels_{date_tag}.npz", **label_arrays)

                meta_payload = {
                    "anchor_date": str(anchor_date.date()),
                    "graph_file": str(graphs_dir / f"graph_{date_tag}.npy"),
                    "label_file": str(labels_dir / f"labels_{date_tag}.npz"),
                    "num_nodes": int(node_features.shape[0]),
                    "num_features": int(node_features.shape[1]),
                    "horizons": label_meta,
                }
                write_json(meta_dir / f"meta_{date_tag}.json", meta_payload)

                row = {
                    "anchor_date": str(anchor_date.date()),
                    "graph_file": str(graphs_dir / f"graph_{date_tag}.npy"),
                    "label_file": str(labels_dir / f"labels_{date_tag}.npz"),
                    "meta_file": str(meta_dir / f"meta_{date_tag}.json"),
                    "num_nodes": int(node_features.shape[0]),
                    "num_features": int(node_features.shape[1]),
                }
                for horizon_tag, metrics in label_meta.items():
                    row[f"{horizon_tag}_available"] = bool(metrics["available"])
                    row[f"{horizon_tag}_event_count"] = int(metrics["event_count"])
                    row[f"{horizon_tag}_positive_node_count"] = int(metrics["positive_node_count"])
                    for k_tag in node_to_part_by_k:
                        row[f"{horizon_tag}_positive_parts_{k_tag}"] = int(metrics[f"positive_parts_{k_tag}"])
                anchor_rows.append(row)
            except Exception as exc:
                skipped.append({"anchor_date": str(anchor_date.date()), "error": str(exc)})

        if anchor_rows:
            anchor_rows = sorted(anchor_rows, key=lambda row: row["anchor_date"])
            write_jsonl(existing_index_path, anchor_rows)
        if skipped:
            write_json(output_dir / "skipped_anchors.json", {"skipped": skipped})

        manifest = {
            "script": str(Path(__file__).resolve()),
            "output_dir": str(output_dir),
            "built_anchor_count": int(len(anchor_rows)),
            "requested_anchor_count": int(len(anchor_dates)),
            "remaining_anchor_count": int(len(remaining_dates)),
            "skipped_anchor_count": int(len(skipped)),
            "horizons": [int(h) for h in horizons],
            "last_observed_event_date": str(last_observed_event_date.date()),
        }
        write_json(output_dir / "daily_anchor_build_manifest.json", manifest)
        return manifest
