"""
Temporal multirange FeatureManager.

This version preserves the existing snapshot feature logic and augments it with
multi-window temporal summaries so later experiments can subset columns without
re-reading raw daily inputs.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from .feature_manager import FeatureManager
from .temporal_registry import SourceSpec


class FeatureManagerTemporalV4(FeatureManager):
    """
    Snapshot + temporal-summary feature manager.

    The base snapshot stays unchanged. We add derived multi-window summaries for
    short and long temporal contexts:
    - 1 day: lag + delta
    - 3/7/14/30 days: mean + max + delta
    - precipitation-like variables also get rolling sums
    """

    TEMPORAL_SOURCES = (
        {
            "spec_name": "weather_urma_rtma_daily",
            "columns": (
                "daily_mean_ws",
                "daily_max_gust",
                "daily_mean_rh",
                "daily_precip",
            ),
        },
        {
            "spec_name": "nldas_noah_daily",
            "columns": (
                "daily_precip_mm",
                "sm_0_10cm",
            ),
        },
    )

    WINDOWS = (1, 3, 7, 14, 30)
    PRECIP_HINTS = ("precip",)

    def __init__(
        self,
        project_root: str | Path,
        registry: Optional[list] = None,
        store_subdir: str = "feature_store",
        max_date_cache: int = 4,
    ):
        super().__init__(project_root=project_root, registry=registry, store_subdir=store_subdir)
        self.max_date_cache = max(1, int(max_date_cache))
        self._spec_map: Dict[str, SourceSpec] = {spec.name: spec for spec in self.registry}
        self._temporal_block_cache: "OrderedDict[str, pd.DataFrame]" = OrderedDict()
        self.temporal_feature_columns = self._build_temporal_feature_columns()

    def _build_temporal_feature_columns(self) -> list[str]:
        cols: list[str] = []
        for source in self.TEMPORAL_SOURCES:
            spec = self._spec_map.get(source["spec_name"])
            if spec is None:
                continue
            for raw_col in source["columns"]:
                base_col = f"{spec.prefix}{raw_col}"
                cols.append(f"{base_col}_lag_1d")
                cols.append(f"{base_col}_delta_1d")
                for window in (3, 7, 14, 30):
                    cols.append(f"{base_col}_mean_{window}d")
                    cols.append(f"{base_col}_max_{window}d")
                    cols.append(f"{base_col}_delta_{window}d")
                    if self._is_precip_col(base_col):
                        cols.append(f"{base_col}_sum_{window}d")
        return cols

    def get_temporal_multirange_manifest(self) -> dict:
        sources = []
        for source in self.TEMPORAL_SOURCES:
            spec = self._spec_map.get(source["spec_name"])
            sources.append(
                {
                    "spec_name": source["spec_name"],
                    "prefix": spec.prefix if spec is not None else None,
                    "columns": list(source["columns"]),
                }
            )
        return {
            "version": "temporal_v4_multirange",
            "windows_days": list(self.WINDOWS),
            "sources": sources,
            "derived_columns": list(self.temporal_feature_columns),
            "date_cache_size": int(self.max_date_cache),
        }

    def _is_precip_col(self, column_name: str) -> bool:
        lowered = column_name.lower()
        return any(token in lowered for token in self.PRECIP_HINTS)

    def _empty_temporal_block(self, node_ids: Iterable[int]) -> pd.DataFrame:
        idx = pd.Index(pd.Series(list(node_ids), dtype="int64").drop_duplicates().tolist(), name="node_id")
        block = pd.DataFrame(index=idx)
        for col in self.temporal_feature_columns:
            block[col] = np.nan
        return block

    def _load_daily_range(
        self,
        spec: SourceSpec,
        end_date: pd.Timestamp,
        cols: list[str],
        lookback_days: int,
    ) -> pd.DataFrame:
        end_date = pd.Timestamp(end_date).normalize()
        start_date = end_date - pd.Timedelta(days=int(lookback_days))
        start_period = start_date.to_period("M")
        end_period = end_date.to_period("M")

        parts: list[pd.DataFrame] = []
        for period in pd.period_range(start=start_period, end=end_period, freq="M"):
            anchor = pd.Timestamp(year=period.year, month=period.month, day=1)
            df = self._load_daily_shard(spec, anchor, cols)
            if not df.empty:
                parts.append(df)

        if not parts:
            return pd.DataFrame(columns=["node_id", "date"] + cols)

        out = pd.concat(parts, ignore_index=True)
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        out = out[(out["date"] >= start_date) & (out["date"] <= end_date)]
        if out.empty:
            return pd.DataFrame(columns=["node_id", "date"] + cols)
        out = out.drop_duplicates(subset=["node_id", "date"], keep="last")
        return out[["node_id", "date"] + [c for c in cols if c in out.columns]]

    def _latest_series(
        self,
        df: pd.DataFrame,
        value_col: str,
        cutoff_date: pd.Timestamp,
    ) -> pd.Series:
        if df.empty or value_col not in df.columns:
            return pd.Series(dtype="float32")
        cut = pd.Timestamp(cutoff_date).normalize()
        subset = df[df["date"] <= cut][["node_id", "date", value_col]].copy()
        if subset.empty:
            return pd.Series(dtype="float32")
        subset[value_col] = pd.to_numeric(subset[value_col], errors="coerce")
        subset = subset.dropna(subset=[value_col])
        if subset.empty:
            return pd.Series(dtype="float32")
        last = subset.sort_values(["node_id", "date"]).groupby("node_id", as_index=False).last()
        return pd.Series(last[value_col].astype("float32").to_numpy(), index=last["node_id"].astype("int64"))

    def _window_stats(self, df: pd.DataFrame, value_col: str, window_days: int, end_date: pd.Timestamp) -> pd.DataFrame:
        if df.empty or value_col not in df.columns:
            return pd.DataFrame(columns=["node_id", "mean", "max", "sum"])

        end_date = pd.Timestamp(end_date).normalize()
        start_date = end_date - pd.Timedelta(days=int(window_days) - 1)
        subset = df[(df["date"] >= start_date) & (df["date"] <= end_date)][["node_id", value_col]].copy()
        if subset.empty:
            return pd.DataFrame(columns=["node_id", "mean", "max", "sum"])

        subset[value_col] = pd.to_numeric(subset[value_col], errors="coerce")
        subset = subset.dropna(subset=[value_col])
        if subset.empty:
            return pd.DataFrame(columns=["node_id", "mean", "max", "sum"])

        grouped = subset.groupby("node_id")[value_col]
        return grouped.agg(["mean", "max", "sum"]).reset_index()

    def _fill_temporal_defaults(self, node_df: pd.DataFrame) -> pd.DataFrame:
        for source in self.TEMPORAL_SOURCES:
            spec = self._spec_map.get(source["spec_name"])
            if spec is None:
                continue
            for raw_col in source["columns"]:
                base_col = f"{spec.prefix}{raw_col}"
                if base_col not in node_df.columns:
                    continue
                current = pd.to_numeric(node_df[base_col], errors="coerce")

                lag_1d = f"{base_col}_lag_1d"
                delta_1d = f"{base_col}_delta_1d"
                if lag_1d in node_df.columns:
                    node_df[lag_1d] = pd.to_numeric(node_df[lag_1d], errors="coerce").fillna(current)
                if delta_1d in node_df.columns:
                    node_df[delta_1d] = pd.to_numeric(node_df[delta_1d], errors="coerce").fillna(0.0)

                for window in (3, 7, 14, 30):
                    mean_col = f"{base_col}_mean_{window}d"
                    max_col = f"{base_col}_max_{window}d"
                    delta_col = f"{base_col}_delta_{window}d"
                    sum_col = f"{base_col}_sum_{window}d"

                    if mean_col in node_df.columns:
                        node_df[mean_col] = pd.to_numeric(node_df[mean_col], errors="coerce").fillna(current)
                    if max_col in node_df.columns:
                        node_df[max_col] = pd.to_numeric(node_df[max_col], errors="coerce").fillna(current)
                    if delta_col in node_df.columns:
                        node_df[delta_col] = pd.to_numeric(node_df[delta_col], errors="coerce").fillna(0.0)
                    if sum_col in node_df.columns:
                        node_df[sum_col] = pd.to_numeric(node_df[sum_col], errors="coerce").fillna(current)

        temporal_cols = [c for c in self.temporal_feature_columns if c in node_df.columns]
        if temporal_cols:
            node_df[temporal_cols] = node_df[temporal_cols].astype("float32", copy=False)
        return node_df

    def _build_temporal_block(self, node_ids: np.ndarray, event_date: pd.Timestamp) -> pd.DataFrame:
        out = self._empty_temporal_block(node_ids)
        max_lookback = max(self.WINDOWS)

        for source in self.TEMPORAL_SOURCES:
            spec = self._spec_map.get(source["spec_name"])
            if spec is None:
                continue

            raw = self._load_daily_range(spec, event_date, list(source["columns"]), lookback_days=max_lookback)
            if raw.empty:
                continue
            raw = raw[raw["node_id"].isin(out.index)]
            if raw.empty:
                continue

            for raw_col in source["columns"]:
                if raw_col not in raw.columns:
                    continue
                base_col = f"{spec.prefix}{raw_col}"
                current = self._latest_series(raw, raw_col, event_date)
                lag_1 = self._latest_series(raw, raw_col, event_date - pd.Timedelta(days=1))

                out.loc[:, f"{base_col}_lag_1d"] = lag_1.reindex(out.index)
                out.loc[:, f"{base_col}_delta_1d"] = current.reindex(out.index) - lag_1.reindex(out.index)

                for window in (3, 7, 14, 30):
                    stats = self._window_stats(raw, raw_col, window, event_date)
                    if stats.empty:
                        continue
                    stats = stats.set_index(stats["node_id"].astype("int64"))
                    out.loc[:, f"{base_col}_mean_{window}d"] = stats["mean"].reindex(out.index)
                    out.loc[:, f"{base_col}_max_{window}d"] = stats["max"].reindex(out.index)
                    lag_n = self._latest_series(raw, raw_col, event_date - pd.Timedelta(days=window))
                    out.loc[:, f"{base_col}_delta_{window}d"] = current.reindex(out.index) - lag_n.reindex(out.index)
                    if self._is_precip_col(base_col):
                        out.loc[:, f"{base_col}_sum_{window}d"] = stats["sum"].reindex(out.index)

        out = out.astype("float32", copy=False)
        return out

    def _get_cached_temporal_block(self, node_ids: np.ndarray, event_date: pd.Timestamp) -> pd.DataFrame:
        cache_key = str(pd.Timestamp(event_date).normalize().date())
        cached = self._temporal_block_cache.get(cache_key)
        if cached is not None:
            self._temporal_block_cache.move_to_end(cache_key)
            return cached.reindex(pd.Index(node_ids, name="node_id"))

        built = self._build_temporal_block(node_ids=node_ids, event_date=event_date)
        self._temporal_block_cache[cache_key] = built
        while len(self._temporal_block_cache) > self.max_date_cache:
            self._temporal_block_cache.popitem(last=False)
        return built.reindex(pd.Index(node_ids, name="node_id"))

    def get_snapshot(
        self,
        node_ids: np.ndarray,
        event_date: pd.Timestamp,
        node_lookup: pd.DataFrame | None = None,
    ):
        base = super().get_snapshot(node_ids=node_ids, event_date=event_date, node_lookup=node_lookup)
        node_df = base["node"].reset_index()

        temporal_block = self._get_cached_temporal_block(node_ids=node_df["node_id"].to_numpy(), event_date=event_date)
        temporal_df = temporal_block.reset_index()
        node_df = node_df.merge(temporal_df, on="node_id", how="left", validate="1:1")
        node_df = self._fill_temporal_defaults(node_df)

        base["node"] = node_df.set_index("node_id")
        meta = dict(base.get("meta", {}))
        meta["temporal_multirange"] = {
            "windows_days": list(self.WINDOWS),
            "derived_columns": list(self.temporal_feature_columns),
        }
        base["meta"] = meta
        return base
