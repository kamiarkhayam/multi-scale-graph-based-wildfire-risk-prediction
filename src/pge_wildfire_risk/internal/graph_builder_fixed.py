# -*- coding: utf-8 -*-
"""
Created on Sun Oct 12 00:12:13 2025

@author: bmb2tn
"""

"""
PGE Power Grid Graph Builder
Builds graphs for failure prediction with static node features and edge connectivity
"""
import re
import numpy as np
import pandas as pd
import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import pickle
from tqdm import tqdm
from datetime import datetime

# Feature manager for temporal snapshots (robust import that avoids name collision with this file)
try:
    from graph_builder.feature_manager import FeatureManager
    from graph_builder.temporal_registry import REGISTRY as TEMPORAL_REGISTRY
except Exception:
    try:
        import importlib.util as _iu
        _PKG_DIR = Path(__file__).parent / 'graph_builder'
        _fm_spec = _iu.spec_from_file_location('pge_feature_manager_module', str(_PKG_DIR / 'feature_manager.py'))
        _fm = _iu.module_from_spec(_fm_spec)
        assert _fm_spec.loader is not None
        _fm_spec.loader.exec_module(_fm)
        FeatureManager = getattr(_fm, 'FeatureManager', None)
        _tr_spec = _iu.spec_from_file_location('pge_temporal_registry_module', str(_PKG_DIR / 'temporal_registry.py'))
        _tr = _iu.module_from_spec(_tr_spec)
        _tr_spec.loader.exec_module(_tr)  # type: ignore
        TEMPORAL_REGISTRY = getattr(_tr, 'REGISTRY', None)
    except Exception:
        FeatureManager = None
        TEMPORAL_REGISTRY = None

class PGEGraphBuilder:
    def __init__(self, data_dir: str, output_dir: str, max_events: int = None, feature_root: Optional[str] = None):
        """
        Initialize the graph builder
        
        Args:
            data_dir: Path to directory containing raw CSV files
            output_dir: Path to directory for saving processed data
            max_events: Maximum number of failure events to process (None for all)
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_events = max_events  # Limit processing for testing
        self.feature_root = Path(feature_root) if feature_root else (self.output_dir.parent / 'feature_store')
        self.data_processing_root = self.feature_root.parent
        
        # Data containers
        self.structures = None
        self.insulators = None
        self.spans = None
        self.failures = None
        
        # Processed data
        self.node_features = None
        self.edge_index = None
        self.node_lookup = None
        self.failure_categories = None
        # Feature manifest
        self.node_feature_names: Optional[List[str]] = None
        self.edge_feature_names: Optional[List[str]] = None
        # Feature manager
        self.feature_manager: Optional[FeatureManager] = None
        # Optional cutoff date based on URMA data availability
        self.max_urma_date: Optional[pd.Timestamp] = None
        
        # Feature manifest
        self.node_feature_names: Optional[List[str]] = None
        self.edge_feature_names: Optional[List[str]] = None
        
        # >>> add these two <<<
        self.feature_schema: Optional[list[str]] = None          # frozen column order from 1st event
        self.impute_values: Optional[dict[str, np.float32]] = None  # per-column fill values
        
        self.skipped_events: list[tuple[int, pd.Timestamp, str, list[str]]] = []
        self.coverage_summary: Optional[dict] = None
        self.completed_graph_rows: set[int] = set()
        self.graph_output_prefix = "graph_"
        self.max_output_bytes = 100 * 1024 * 1024 * 1024
        self.output_limit_hit = False
        self.shared_assets_dir: Optional[Path] = None



    def _find_last_urma_date(self) -> Optional[pd.Timestamp]:
        """Detect the last available URMA month by filename and return its last day (normalized)."""
        try:
            urma_dir = self.data_processing_root / 'urma_daily_ca_v2'
            if not urma_dir.exists():
                return None
            files = list(urma_dir.glob('urma_daily_CA_*.parquet'))
            if not files:
                return None
            # Parse YYYY-MM from filenames and find the max (year, month)
            ym = []
            for f in files:
                name = f.name
                parts = name.replace('urma_daily_CA_', '').replace('.parquet', '').split('-')
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    ym.append((int(parts[0]), int(parts[1])))
            if not ym:
                return None
            y, m = max(ym)
            # Compute last day of that month
            period = pd.Period(f'{y:04d}-{m:02d}', freq='M')
            last_day = pd.Timestamp(period.end_time.date())
            return last_day.normalize()
        except Exception:
            return None

    def _resolve_shared_asset_path(self, relative_path: str) -> Path:
        local_path = self.output_dir / relative_path
        if local_path.exists():
            return local_path

        if self.shared_assets_dir is not None:
            shared_path = Path(self.shared_assets_dir) / relative_path
            if shared_path.exists():
                return shared_path

        return local_path

    def postload_failure_events(self) -> None:
        """Hook for subclasses to transform already-processed failure rows."""
        return None

    def save_shared_runtime_state(self, output_dir: Optional[Union[str, Path]] = None) -> Path:
        """Persist the heavy preprocessed state so shard workers can skip CSV rebuilds."""
        if self.structures_processed is None or self.failures_processed is None:
            raise RuntimeError("Shared runtime state requires processed structures and failure events.")

        state_dir = Path(output_dir) if output_dir is not None else self.output_dir
        state_dir.mkdir(parents=True, exist_ok=True)
        state_path = state_dir / "shared_runtime_state.pkl"

        insulators_temporal = None
        if self.insulators is not None:
            keep_cols = [
                "structure_etgisid",
                "insul_etgisid",
                "installed_dt",
                "installed_dt_clean",
                "polymer_flag",
                "insulator_rating",
            ]
            available_cols = [col for col in keep_cols if col in self.insulators.columns]
            insulators_temporal = self.insulators[available_cols].copy()

        payload = {
            "structures_processed": self.structures_processed,
            "insulators_temporal": insulators_temporal,
            "node_lookup": self.node_lookup,
            "failures_processed": self.failures_processed,
            "feature_names": list(self.feature_names) if self.feature_names is not None else None,
            "node_feature_names": list(self.node_feature_names) if self.node_feature_names is not None else None,
            "edge_feature_names": list(self.edge_feature_names) if self.edge_feature_names is not None else None,
            "insulator_replacement_patterns": getattr(self, "insulator_replacement_patterns", None),
            "coverage_summary": self.coverage_summary,
            "event_filter_summary": getattr(self, "event_filter_summary", {}),
            "category_mapping": getattr(self, "category_mapping", None),
        }

        with open(state_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"[SHARED_STATE] wrote runtime state: {state_path}")
        return state_path

    def load_shared_runtime_state(self) -> bool:
        """Load preprocessed state from shared assets when available."""
        state_path = self._resolve_shared_asset_path("shared_runtime_state.pkl")
        if not state_path.exists():
            return False

        with open(state_path, "rb") as f:
            payload = pickle.load(f)

        self.structures_processed = payload.get("structures_processed")
        self.insulators = payload.get("insulators_temporal")
        self.node_lookup = payload.get("node_lookup")
        self.failures_processed = payload.get("failures_processed")
        self.feature_names = payload.get("feature_names")
        self.node_feature_names = payload.get("node_feature_names")
        self.edge_feature_names = payload.get("edge_feature_names")
        self.insulator_replacement_patterns = payload.get("insulator_replacement_patterns") or {}
        self.coverage_summary = payload.get("coverage_summary")
        self.event_filter_summary = payload.get("event_filter_summary", {})
        self.category_mapping = payload.get("category_mapping")

        baseline_path = self._resolve_shared_asset_path("node_features_baseline.npy")
        if baseline_path.exists():
            self.node_features = np.load(baseline_path, mmap_mode="r")

        if self.node_lookup is None and self.structures_processed is not None:
            self.node_lookup = self.structures_processed[["etgis_id", "structure_no", "sap_func_loc_no"]].reset_index()
            self.node_lookup.columns = ["node_id", "etgis_id", "structure_no", "sap_func_loc_no"]

        self.postload_failure_events()
        print(
            "[SHARED_STATE] loaded preprocessed runtime state "
            f"from {state_path}"
        )
        return True

    def save_temporal_feature_cache(self, output_dir: Optional[Union[str, Path]] = None) -> dict:
        """Persist one temporal node-feature matrix per failure year for shard reuse."""
        if self.failures_processed is None or "__ts" not in self.failures_processed.columns:
            raise RuntimeError("Temporal cache requires processed failure events.")

        base_dir = Path(output_dir) if output_dir is not None else self.output_dir
        cache_dir = base_dir / "temporal_feature_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        years = sorted(pd.to_datetime(self.failures_processed["__ts"]).dt.year.dropna().astype(int).unique().tolist())
        saved_files: list[str] = []
        for year in years:
            cache_path = cache_dir / f"temporal_node_features_{year}.npy"
            if not cache_path.exists():
                print(f"[TEMPORAL_CACHE] building year={year}")
                temporal_features, _ = self.compute_temporal_node_features(pd.Timestamp(f"{year}-07-01"))
                np.save(cache_path, temporal_features.astype(np.float32, copy=False))
            saved_files.append(cache_path.name)

        manifest = {
            "cache_dir": str(cache_dir),
            "years": years,
            "files": saved_files,
        }
        with open(cache_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"[TEMPORAL_CACHE] ready years={years}")
        return manifest

    def load_cached_temporal_node_features(self, year: int) -> Optional[np.ndarray]:
        cache_path = self._resolve_shared_asset_path(
            f"temporal_feature_cache/temporal_node_features_{int(year)}.npy"
        )
        if cache_path.exists():
            return np.load(cache_path, mmap_mode="r")
        return None

    def _scan_weather_coverage(self) -> dict:
        """Build per-day coverage and imputation summary from the v2 weather shards."""
        weather_dir = self.data_processing_root / "urma_daily_ca_v2"
        if not weather_dir.exists():
            raise FileNotFoundError(f"Required weather directory not found: {weather_dir}")

        weather_files = sorted(weather_dir.glob("urma_daily_CA_*.parquet"))
        if not weather_files:
            raise FileNotFoundError(f"No v2 weather parquet files found in {weather_dir}")

        available_dates: set[pd.Timestamp] = set()
        imputed_dates: set[pd.Timestamp] = set()

        for path in weather_files:
            df = pd.read_parquet(path, columns=["date", "imputed"])
            if df.empty:
                continue
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            available_dates.update(df["date"].dropna().tolist())
            if "imputed" in df.columns:
                imputed = df.groupby("date")["imputed"].any()
                imputed_dates.update(imputed[imputed].index.tolist())

        if not available_dates:
            raise RuntimeError(f"No usable weather dates found in {weather_dir}")

        month_status_files = sorted(weather_dir.glob("month_status_*.csv"))

        return {
            "root": str(weather_dir),
            "files": len(weather_files),
            "available_dates": available_dates,
            "imputed_dates": imputed_dates,
            "month_status_files": [str(p) for p in month_status_files],
            "start": min(available_dates),
            "end": max(available_dates),
        }

    def _scan_nldas_coverage(self) -> dict:
        """Build per-day coverage summary from the v2 NLDAS shards."""
        nldas_dir = self.data_processing_root / "nldas_noah_daily_ca_v2"
        if not nldas_dir.exists():
            raise FileNotFoundError(f"Required NLDAS directory not found: {nldas_dir}")

        nldas_files = sorted(nldas_dir.glob("nldas_daily_CA_*.parquet"))
        if not nldas_files:
            raise FileNotFoundError(f"No v2 NLDAS parquet files found in {nldas_dir}")

        available_dates: set[pd.Timestamp] = set()
        for path in nldas_files:
            df = pd.read_parquet(path, columns=["date"])
            if df.empty:
                continue
            dates = pd.to_datetime(df["date"]).dt.normalize().dropna().tolist()
            available_dates.update(dates)

        if not available_dates:
            raise RuntimeError(f"No usable NLDAS dates found in {nldas_dir}")

        return {
            "root": str(nldas_dir),
            "files": len(nldas_files),
            "available_dates": available_dates,
            "start": min(available_dates),
            "end": max(available_dates),
        }

    def _compute_dataset_coverage(self) -> dict:
        """Compute the valid event-date universe for v2 graph building."""
        if self.coverage_summary is not None:
            return self.coverage_summary

        weather = self._scan_weather_coverage()
        nldas = self._scan_nldas_coverage()
        overlap_dates = weather["available_dates"] & nldas["available_dates"]
        valid_dates = overlap_dates - weather["imputed_dates"]

        if not overlap_dates:
            raise RuntimeError("No overlap between v2 weather and v2 NLDAS date coverage.")
        if not valid_dates:
            raise RuntimeError("No valid non-imputed overlap dates found between v2 weather and v2 NLDAS.")

        self.coverage_summary = {
            "weather_root": weather["root"],
            "nldas_root": nldas["root"],
            "weather_start": weather["start"],
            "weather_end": weather["end"],
            "nldas_start": nldas["start"],
            "nldas_end": nldas["end"],
            "overlap_start": min(overlap_dates),
            "overlap_end": max(overlap_dates),
            "valid_start": min(valid_dates),
            "valid_end": max(valid_dates),
            "weather_imputed_dates": weather["imputed_dates"],
            "weather_available_dates": weather["available_dates"],
            "nldas_available_dates": nldas["available_dates"],
            "valid_dates": valid_dates,
            "month_status_files": weather["month_status_files"],
        }

        print(f"[DATA_ROOTS] weather={weather['root']}")
        print(f"[DATA_ROOTS] nldas={nldas['root']}")
        print(
            "[DATE_RANGE] "
            f"weather={weather['start'].date()}..{weather['end'].date()} | "
            f"nldas={nldas['start'].date()}..{nldas['end'].date()} | "
            f"valid_overlap={min(valid_dates).date()}..{max(valid_dates).date()}"
        )
        print(f"[IMPUTATION] weather dates flagged as imputed: {len(weather['imputed_dates'])}")

        return self.coverage_summary

    def _graph_file_is_valid(self, graph_file: Path) -> tuple[bool, Optional[int]]:
        """Validate an existing graph file and return its source_row when available."""
        try:
            payload = np.load(graph_file, allow_pickle=True).item()
            required = {"source_row", "node_features", "failed_node_id", "failure_timestamp"}
            if not required.issubset(payload):
                return False, None
            node_features = payload["node_features"]
            if not isinstance(node_features, np.ndarray) or node_features.size == 0:
                return False, None
            if node_features.ndim != 2:
                return False, None
            source_row = payload.get("source_row")
            if source_row is None:
                return False, None
            return True, int(source_row)
        except Exception:
            return False, None

    def _collect_existing_graph_state(self) -> dict:
        """Inspect the new output folder, keeping valid graphs and deleting broken partials only there."""
        graphs_dir = self.output_dir / "graphs"
        graphs_dir.mkdir(exist_ok=True)

        valid_rows: set[int] = set()
        valid_files: list[Path] = []
        invalid_files: list[Path] = []
        max_index = -1

        for graph_file in sorted(graphs_dir.glob(f"{self.graph_output_prefix}*.npy")):
            m = re.search(r"(\d+)$", graph_file.stem)
            if m:
                max_index = max(max_index, int(m.group(1)))
            ok, source_row = self._graph_file_is_valid(graph_file)
            if ok and source_row is not None:
                valid_rows.add(source_row)
                valid_files.append(graph_file)
            else:
                invalid_files.append(graph_file)

        for graph_file in invalid_files:
            graph_file.unlink(missing_ok=True)

        self.completed_graph_rows = valid_rows
        next_index = max_index + 1

        if invalid_files:
            print(f"[RESUME] Removed {len(invalid_files)} invalid partial graph files from {graphs_dir}")
        print(f"[RESUME] Found {len(valid_files)} valid existing graphs in {graphs_dir}")

        return {
            "graphs_dir": graphs_dir,
            "valid_files": valid_files,
            "invalid_files": invalid_files,
            "completed_rows": valid_rows,
            "next_index": next_index,
        }

    def _compute_output_dir_size_bytes(self) -> int:
        total = 0
        if not self.output_dir.exists():
            return total
        for path in self.output_dir.rglob("*"):
            if path.is_file():
                total += path.stat().st_size
        return total
        
    def load_data(self):
        """Load all CSV files"""
        print("Loading data files...")
        
        # Load structures (main node data)
        print("  - Loading structures...")
        self.structures = pd.read_csv(self.data_dir / "clean_structure.csv")
        
        # Load insulators for aggregation
        print("  - Loading insulators...")
        self.insulators = pd.read_csv(self.data_dir / "clean_insulators.csv")
        
        # Load spans for edge connectivity
        print("  - Loading spans...")
        self.spans = pd.read_csv(self.data_dir / "clean_span.csv")
        
        # Load failure events
        print("  - Loading failure events...")
        self.failures = pd.read_csv(self.data_dir / "Tx_ignitions_outage_clean.csv")
        
        print(f"Loaded: {len(self.structures)} structures, {len(self.insulators)} insulators, "
              f"{len(self.spans)} spans, {len(self.failures)} failure events")
    
    def preprocess_structures(self):
        """Extract and process structure features"""
        print("Processing structure features...")
        
        # Select key structure features
        structure_features = [
            'etgis_id', 'structure_no', 'sap_func_loc_no', 'latitude', 'longitude',
            'host_ratedkv', 'structure_type', 'frame_type', 'material_flag', 'pole_tower_flag',
            'pge_owned', 'joint_pole_ind', 'underbuild_ind', 'guest_ind', 'multi_pole_flag',
            'installed_year', 'hftd', 'fia', 'peak_wind_2015', 'landslide_hazard',
            'corrosion_zone', 'corrosion_atmospheric', 'corrosion_soil', 'snow_load', 'height_ft'
        ]
        
        # Filter available columns
        available_features = [col for col in structure_features if col in self.structures.columns]
        self.structures_processed = self.structures[available_features].copy()
        
        # Calculate age
        if 'installed_year' in self.structures_processed.columns:
            self.structures_processed['age_years'] = 2025 - pd.to_numeric(
                self.structures_processed['installed_year'], errors='coerce'
            )
            self.structures_processed['age_years'] = self.structures_processed['age_years'].fillna(
                self.structures_processed['age_years'].median()
            )
        
        # Process categorical variables (simple encoding for now)
        categorical_cols = ['structure_type', 'frame_type', 'material_flag', 'pole_tower_flag', 
                          'hftd', 'landslide_hazard', 'corrosion_zone', 'fia']
        
        for col in categorical_cols:
            if col in self.structures_processed.columns:
                # Convert to category codes (0, 1, 2, ...)
                self.structures_processed[f'{col}_encoded'] = pd.Categorical(
                    self.structures_processed[col].fillna('MISSING')
                ).codes
        
        # Process binary variables
        binary_cols = ['pge_owned', 'joint_pole_ind', 'underbuild_ind', 'guest_ind', 'multi_pole_flag']
        for col in binary_cols:
            if col in self.structures_processed.columns:
                self.structures_processed[f'{col}_binary'] = self.structures_processed[col].apply(
                    lambda x: 1 if str(x).upper() in ['PGE', 'Y', '1', 'TRUE'] else 0
                )
        
        # Process numeric features
        numeric_cols = ['host_ratedkv', 'peak_wind_2015', 'corrosion_atmospheric', 'corrosion_soil', 'height_ft', 'snow_load']
        for col in numeric_cols:
            if col in self.structures_processed.columns:
                self.structures_processed[col] = pd.to_numeric(
                    self.structures_processed[col], errors='coerce'
                ).fillna(0)
        
        # COMPREHENSIVE CHECK: Find any remaining categorical columns not in our lists
        known_categoricals = set(categorical_cols + binary_cols + ['etgis_id', 'structure_no', 'sap_func_loc_no', 'installed_year'])
        
        for col in self.structures_processed.columns:
            if col not in known_categoricals and col not in [f'{c}_encoded' for c in categorical_cols] and col not in [f'{c}_binary' for c in binary_cols]:
                if self.structures_processed[col].dtype == 'object':
                    unique_vals = self.structures_processed[col].dropna().unique()
                    print(f"  Found unknown categorical column '{col}' with values: {unique_vals[:10]}")
                    
                    # Auto-encode it
                    if len(unique_vals) < 100:  # Reasonable number of categories
                        print(f"  -> Auto-encoding '{col}'")
                        self.structures_processed[f'{col}_encoded'] = pd.Categorical(
                            self.structures_processed[col].fillna('UNKNOWN')
                        ).codes
                    else:
                        print(f"  -> Too many unique values ({len(unique_vals)}), converting to numeric")
                        self.structures_processed[col] = pd.to_numeric(
                            self.structures_processed[col], errors='coerce'
                        ).fillna(0)
        
        # Ensure no duplicate-named columns (e.g., duplicate 'fia_encoded')
        self.structures_processed = self.structures_processed.loc[:, ~self.structures_processed.columns.duplicated()]

        
        print(f"Processed {len(self.structures_processed)} structures with {len(self.structures_processed.columns)} features")
    
    def detect_insulator_replacements(self):
        """
        Detect physical insulator replacements vs additions for temporal accuracy
        
        This is critical for failure modeling because we need to know which insulators
        were actually present at each failure timestamp, not just all insulators ever installed.
        
        Replacement indicators:
        - Material changes (CERAMIC → GLASS, PORCELAIN → POLYMER)  
        - Large time gaps (20+ years between installations)
        - Technology upgrades (older materials replaced by newer)
        
        Addition indicators:
        - Same installation year (simultaneous installation)
        - Same materials and types (consistent technology)
        """
        print("Detecting insulator replacements for temporal accuracy...")
        
        # Clean installation dates
        self.insulators['installed_dt_clean'] = pd.to_datetime(
            self.insulators['installed_dt'], errors='coerce'
        )
        self.insulators['installed_year'] = self.insulators['installed_dt_clean'].dt.year
        
        # Analyze each structure with multiple insulators
        replacement_patterns = {}
        
        for structure_id, group in self.insulators.groupby('structure_etgisid'):
            if len(group) <= 1:
                # Single insulator - no replacement concern
                replacement_patterns[structure_id] = {
                    'pattern_type': 'single',
                    'active_insulators': group['insul_etgisid'].tolist(),
                    'replacement_timeline': None
                }
                continue
            
            # Multiple insulators - analyze pattern
            group_sorted = group.sort_values('installed_dt_clean')
            years = group_sorted['installed_year'].dropna()
            materials = group_sorted['insulator_material'].unique()
            types = group_sorted['insulation_type'].unique()
            
            # Pattern detection logic
            if years.nunique() == 1:
                # All same year = simultaneous installation (additions)
                replacement_patterns[structure_id] = {
                    'pattern_type': 'simultaneous_additions',
                    'active_insulators': group_sorted['insul_etgisid'].tolist(),
                    'replacement_timeline': None
                }
            
            elif len(materials) > 1 or len(types) > 1:
                # Material/type changes = likely technology upgrade/replacement
                yearly_groups = group_sorted.groupby('installed_year')
                timeline = []
                
                for year, year_group in yearly_groups:
                    timeline.append({
                        'year': year,
                        'insulators': year_group['insul_etgisid'].tolist(),
                        'materials': year_group['insulator_material'].unique().tolist(),
                        'types': year_group['insulation_type'].unique().tolist()
                    })
                
                replacement_patterns[structure_id] = {
                    'pattern_type': 'replacement_detected',
                    'active_insulators': group_sorted['insul_etgisid'].tolist(),  # All for now
                    'replacement_timeline': timeline
                }
            
            else:
                # Same materials/types, different years = unclear pattern
                replacement_patterns[structure_id] = {
                    'pattern_type': 'unclear_mixed',
                    'active_insulators': group_sorted['insul_etgisid'].tolist(),
                    'replacement_timeline': None
                }
        
        self.insulator_replacement_patterns = replacement_patterns
        
        # Summary statistics
        pattern_counts = {}
        for pattern_info in replacement_patterns.values():
            pattern_type = pattern_info['pattern_type']
            pattern_counts[pattern_type] = pattern_counts.get(pattern_type, 0) + 1
        
        print("Insulator replacement analysis complete:")
        for pattern_type, count in pattern_counts.items():
            print(f"  {pattern_type}: {count:,} structures")
    
    def get_temporal_insulators(self, structure_id: str, failure_timestamp: pd.Timestamp) -> List[str]:
        """
        Get insulators that were active at a specific failure timestamp
        
        This function determines which insulators were actually installed and active
        at the time of a specific failure event, accounting for replacements.
        
        Args:
            structure_id: Structure ETGIS ID
            failure_timestamp: Timestamp of the failure event
            
        Returns:
            List of active insulator IDs at that timestamp
        """
        if structure_id not in self.insulator_replacement_patterns:
            return []
        
        pattern_info = self.insulator_replacement_patterns[structure_id]
        
        # Get all insulators for this structure
        structure_insulators = self.insulators[
            self.insulators['structure_etgisid'] == structure_id
        ].copy()
        
        if len(structure_insulators) == 0:
            return []
        
        # Filter insulators that were installed before the failure
        structure_insulators['installed_dt_clean'] = pd.to_datetime(
            structure_insulators['installed_dt'], errors='coerce'
        )
        
        active_insulators = structure_insulators[
            structure_insulators['installed_dt_clean'] <= failure_timestamp
        ]
        
        if len(active_insulators) == 0:
            return []
        
        # For replacement patterns, return only the most recent insulators
        if pattern_info['pattern_type'] == 'replacement_detected':
            # Get the most recent installation date before failure
            max_install_date = active_insulators['installed_dt_clean'].max()
            most_recent = active_insulators[
                active_insulators['installed_dt_clean'] == max_install_date
            ]
            return most_recent['insul_etgisid'].tolist()
        
        else:
            # For additions or unclear patterns, return all active insulators
            return active_insulators['insul_etgisid'].tolist()

    def aggregate_insulator_features(self):
        """
        Aggregate insulator properties per structure
        
        NOTE: This function now uses temporal awareness for replacement detection.
        For failure modeling, use get_temporal_insulators() instead of static aggregation.
        """
        print("Aggregating insulator features (with replacement awareness)...")
        
        # First detect replacements
        self.detect_insulator_replacements()
        
        # Group by structure (using all insulators for feature aggregation)
        insulator_agg = self.insulators.groupby('structure_etgisid').agg({
            'insul_etgisid': 'count',  # Number of insulators
            'polymer_flag': 'mean',     # Fraction that are polymer
            'insulator_rating': ['mean', 'max'],  # Average and max rating
            'installed_dt': lambda x: (pd.to_datetime(x, errors='coerce').dt.year.min() 
                                     if pd.to_datetime(x, errors='coerce').notna().any() else 2000)
        }).reset_index()
        
        # Flatten column names
        insulator_agg.columns = [
            'structure_etgisid', 'insulator_count', 'polymer_fraction',
            'insulator_rating_mean', 'insulator_rating_max', 'oldest_insulator_year'
        ]
        
        # CRITICAL FIX: Fill NaN values from aggregation (when all insulators on a structure have missing ratings)
        insulator_agg['insulator_rating_mean'] = insulator_agg['insulator_rating_mean'].fillna(0)
        insulator_agg['insulator_rating_max'] = insulator_agg['insulator_rating_max'].fillna(0)
        
        # Calculate oldest insulator age
        insulator_agg['oldest_insulator_age'] = 2025 - insulator_agg['oldest_insulator_year']
        
        # Add replacement pattern indicators as features
        replacement_features = []
        for structure_id, pattern_info in self.insulator_replacement_patterns.items():
            replacement_features.append({
                'structure_etgisid': structure_id,
                'has_replacements': 1 if pattern_info['pattern_type'] == 'replacement_detected' else 0,
                'is_simultaneous': 1 if pattern_info['pattern_type'] == 'simultaneous_additions' else 0
            })
        
        replacement_df = pd.DataFrame(replacement_features)
        
        # Merge replacement features
        insulator_agg = insulator_agg.merge(
            replacement_df, on='structure_etgisid', how='left'
        )
        insulator_agg['has_replacements'] = insulator_agg['has_replacements'].fillna(0)
        insulator_agg['is_simultaneous'] = insulator_agg['is_simultaneous'].fillna(0)
        
        # Merge with structures
        self.structures_processed = self.structures_processed.merge(
            insulator_agg, left_on='etgis_id', right_on='structure_etgisid', how='left'
        )
        
        # Fill missing values for structures without insulators
        insulator_features = ['insulator_count', 'polymer_fraction', 'insulator_rating_mean', 
                            'insulator_rating_max', 'oldest_insulator_age', 'has_replacements', 'is_simultaneous']
        for col in insulator_features:
            self.structures_processed[col] = self.structures_processed[col].fillna(0)
        
        print(f"Added {len(insulator_features)} insulator features (including replacement indicators)")
    
    def process_span_features(self):
        """Extract and process span/edge features"""
        print("Processing span/edge features...")
        
        # Select span features
        span_features = [
            'conductor_type', 'conductor_size', 'ultimate_tension', 'num_phases',
            'span_distance', 'installed_dt', 'section_length', 'arc_length_range',
            'span_direction', 'eta',
            # coordinates if present for length computation
            'from_latitude', 'from_longitude', 'to_latitude', 'to_longitude'
        ]
        
        # Filter available columns
        available_features = [col for col in span_features if col in self.spans.columns]
        spans_subset = self.spans[['from_structure_etgisid', 'to_structure_etgisid'] + available_features].copy()
        
        # Process span age
        if 'installed_dt' in spans_subset.columns:
            spans_subset['installed_year'] = pd.to_datetime(
                spans_subset['installed_dt'], errors='coerce'
            ).dt.year
            spans_subset['span_age_years'] = 2025 - spans_subset['installed_year']
            spans_subset['span_age_years'] = spans_subset['span_age_years'].fillna(
                spans_subset['span_age_years'].median()
            )
        
        # Process categorical features
        if 'conductor_type' in spans_subset.columns:
            spans_subset['conductor_type_encoded'] = pd.Categorical(
                spans_subset['conductor_type'].fillna('UNKNOWN')
            ).codes
        
        # Process span direction (bearing) into sin/cos components
        if 'span_direction' in spans_subset.columns:
            spans_subset['span_direction_numeric'] = pd.to_numeric(
                spans_subset['span_direction'], errors='coerce'
            )
            # Convert degrees to radians and compute sin/cos
            spans_subset['bearing_sin'] = np.sin(np.radians(spans_subset['span_direction_numeric'].fillna(0)))
            spans_subset['bearing_cos'] = np.cos(np.radians(spans_subset['span_direction_numeric'].fillna(0)))
        
        # Compute length_km from coordinates if available
        if all(c in spans_subset.columns for c in ['from_latitude', 'from_longitude', 'to_latitude', 'to_longitude']):
            def hav_km(lat1, lon1, lat2, lon2):
                lat1 = np.radians(lat1)
                lon1 = np.radians(lon1)
                lat2 = np.radians(lat2)
                lon2 = np.radians(lon2)
                dlat = lat2 - lat1
                dlon = lon2 - lon1
                a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
                c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
                return 6371.0088 * c
            spans_subset['length_km'] = hav_km(
                pd.to_numeric(spans_subset['from_latitude'], errors='coerce'),
                pd.to_numeric(spans_subset['from_longitude'], errors='coerce'),
                pd.to_numeric(spans_subset['to_latitude'], errors='coerce'),
                pd.to_numeric(spans_subset['to_longitude'], errors='coerce')
            ).astype(np.float32).fillna(0)

        # Estimate line voltage per span from connected node voltages (max)
        node_volt_map = None
        if 'host_ratedkv' in self.structures_processed.columns:
            node_volt_map = dict(zip(self.structures_processed['etgis_id'], pd.to_numeric(self.structures_processed['host_ratedkv'], errors='coerce')))
            spans_subset['volt_from'] = spans_subset['from_structure_etgisid'].map(node_volt_map)
            spans_subset['volt_to'] = spans_subset['to_structure_etgisid'].map(node_volt_map)
            spans_subset['line_voltage_kv'] = spans_subset[['volt_from','volt_to']].max(axis=1)
            spans_subset['line_voltage_kv'] = spans_subset['line_voltage_kv'].fillna(0).astype(np.float32)
            # Voltage bins (one-hots)
            bins = [0, 60, 115, 230, 500, 1e6]
            labels = ['lt60','60_115','115_230','230_500','gte500']
            cat = pd.cut(spans_subset['line_voltage_kv'], bins=bins, labels=labels, right=False, include_lowest=True)
            for lab in labels:
                spans_subset[f'volt_bin_{lab}'] = (cat == lab).astype(np.int8)
        else:
            spans_subset['line_voltage_kv'] = 0.0

        # Line type unknown -> 2, imputed flag 1 (until source available)
        spans_subset['line_type'] = np.int8(2)
        spans_subset['edge_is_imputed'] = np.int8(1)

        # Process numeric features
        numeric_span_cols = ['conductor_size', 'ultimate_tension', 'num_phases', 
                           'span_distance', 'section_length', 'arc_length_range', 'eta']
        
        for col in numeric_span_cols:
            if col in spans_subset.columns:
                spans_subset[col] = pd.to_numeric(spans_subset[col], errors='coerce').fillna(0)
        
        # Drop raw coordinate columns from features (not used directly)
        for c in ['from_latitude','from_longitude','to_latitude','to_longitude','volt_from','volt_to']:
            if c in spans_subset.columns:
                spans_subset = spans_subset.drop(columns=[c])

        self.spans_processed = spans_subset
        print(f"Processed {len(self.spans_processed)} spans with enriched features")

    def build_edge_index_and_features(self):
        """Build edge connectivity and features from spans"""
        print("Building edge connectivity and features...")
        
        # Create node ID mapping
        self.node_lookup = self.structures_processed[['etgis_id', 'structure_no', 'sap_func_loc_no']].reset_index()
        self.node_lookup.columns = ['node_id', 'etgis_id', 'structure_no', 'sap_func_loc_no']
        
        # Create multiple lookup dictionaries for better matching
        etgis_map = dict(zip(self.node_lookup['etgis_id'], self.node_lookup['node_id']))
        struct_map = dict(zip(self.node_lookup['structure_no'], self.node_lookup['node_id']))
        sap_map = dict(zip(self.node_lookup['sap_func_loc_no'], self.node_lookup['node_id']))
        
        # Filter spans to only include structures in our dataset
        valid_spans = self.spans_processed[
            (self.spans_processed['from_structure_etgisid'].isin(etgis_map.keys())) &
            (self.spans_processed['to_structure_etgisid'].isin(etgis_map.keys()))
        ].copy()
        
        # Map structure IDs to node indices
        valid_spans['from_node'] = valid_spans['from_structure_etgisid'].map(etgis_map)
        valid_spans['to_node'] = valid_spans['to_structure_etgisid'].map(etgis_map)
        
        # Remove any spans with unmapped nodes
        valid_spans = valid_spans.dropna(subset=['from_node', 'to_node'])
        valid_spans['from_node'] = valid_spans['from_node'].astype(int)
        valid_spans['to_node'] = valid_spans['to_node'].astype(int)
        
        # Prepare edge features (exclude ID columns and raw categorical strings)
        # Include encoded versions but exclude raw string columns
        # Include encoded versions but exclude raw string columns
        base_exclude = [
            'from_structure_etgisid', 'to_structure_etgisid',
            'from_node', 'to_node',
            'installed_dt', 'installed_year',
            'conductor_type',            # keep encoded only
            'span_direction', 'span_direction_numeric'
        ]

        # Redundant / low-value columns to drop
        prune_cols = [
            # voltage one-hot bins (keep continuous line_voltage_kv)
            'volt_bin_lt60','volt_bin_60_115','volt_bin_115_230',
            'volt_bin_230_500','volt_bin_gte500',
            # geometric derivatives (keep one of span_length or span_distance)
            'section_length','arc_length_range','eta', 'length_km'
        ]


        # Build final keep list
        edge_feature_cols = [c for c in valid_spans.columns
                             if c not in (set(base_exclude) | set(prune_cols))]
        
        # Verify all selected columns are numeric
        for col in edge_feature_cols:
            if valid_spans[col].dtype == 'object':
                print(f"  Warning: Converting non-numeric column '{col}' to numeric")
                valid_spans[col] = pd.to_numeric(valid_spans[col], errors='coerce').fillna(0)
        
        edge_features_directed = valid_spans[edge_feature_cols].values.astype(np.float32)
        
        # Create edge index (2 x num_edges format) - UNDIRECTED
        edges_from_to = valid_spans[['from_node', 'to_node']].values
        edges_to_from = valid_spans[['to_node', 'from_node']].values  # Reverse for undirected
        
        # Combine edges
        all_edges = np.vstack([edges_from_to, edges_to_from])
        self.edge_index = all_edges.T  # Shape: (2, num_edges)
        
        # Duplicate edge features for undirected graph
        self.edge_features = np.vstack([edge_features_directed, edge_features_directed])
        
        # Store edge feature names
        self.edge_feature_names = edge_feature_cols
        
        print(f"Created {self.edge_index.shape[1]} edges ({len(valid_spans)} spans x 2 for undirected)")
        print(f"Edge features: {self.edge_feature_names}")
        print(f"Edge feature matrix shape: {self.edge_features.shape}")
    
    def compute_temporal_node_features(self, failure_timestamp: pd.Timestamp):
        """
        OPTIMIZED: Compute temporally accurate node features for a specific failure timestamp
        Only updates structures that have temporal insulator changes
        """
        # Start with base structure features (static) - COPY for modification
        temporal_structures = self.structures_processed.copy()
        
        # OPTIMIZATION: Only process structures with replacement patterns that could change
        structures_to_update = []
        for structure_id, pattern_info in self.insulator_replacement_patterns.items():
            if pattern_info['pattern_type'] == 'replacement_detected':
                structures_to_update.append(structure_id)
        
        print(f"    Updating {len(structures_to_update)} structures with temporal changes...")
        
        # FAST UPDATE: Only process structures that actually change temporally
        for structure_id in structures_to_update:
            # Find structure index
            structure_rows = temporal_structures[temporal_structures['etgis_id'] == structure_id]
            if len(structure_rows) == 0:
                continue
                
            idx = structure_rows.index[0]
            
            # Get insulators that were active at failure time
            active_insulators = self.get_temporal_insulators(structure_id, failure_timestamp)
            
            if len(active_insulators) > 0:
                # Get active insulator data
                active_insulator_data = self.insulators[
                    self.insulators['insul_etgisid'].isin(active_insulators)
                ]
                
                if len(active_insulator_data) > 0:
                    # Recompute temporal insulator features
                    temporal_structures.loc[idx, 'insulator_count'] = len(active_insulator_data)
                    temporal_structures.loc[idx, 'polymer_fraction'] = active_insulator_data['polymer_flag'].mean()
                    # CRITICAL FIX: Handle NaN values from aggregation when all active insulators have missing ratings
                    rating_mean = active_insulator_data['insulator_rating'].mean()
                    rating_max = active_insulator_data['insulator_rating'].max()
                    temporal_structures.loc[idx, 'insulator_rating_mean'] = 0 if pd.isna(rating_mean) else rating_mean
                    temporal_structures.loc[idx, 'insulator_rating_max'] = 0 if pd.isna(rating_max) else rating_max
                    
                    # Update oldest insulator age based on active insulators
                    active_install_dates = pd.to_datetime(active_insulator_data['installed_dt'], errors='coerce')
                    if active_install_dates.notna().any():
                        oldest_year = active_install_dates.dt.year.min()
                        temporal_structures.loc[idx, 'oldest_insulator_age'] = 2025 - oldest_year
            else:
                # No insulators active - set to zero
                temporal_structures.loc[idx, 'insulator_count'] = 0
                temporal_structures.loc[idx, 'polymer_fraction'] = 0
                temporal_structures.loc[idx, 'insulator_rating_mean'] = 0
                temporal_structures.loc[idx, 'insulator_rating_max'] = 0
                temporal_structures.loc[idx, 'oldest_insulator_age'] = 0
        
        # Convert to feature matrix using same logic as prepare_node_features
        return self._convert_to_feature_matrix(temporal_structures)
    
    def _convert_to_feature_matrix(self, structures_data):
        """Convert structure dataframe to feature matrix (shared logic)"""
        # Select final feature columns (exclude ID columns and raw categoricals)
        id_cols = ['etgis_id', 'structure_no', 'sap_func_loc_no', 'structure_etgisid']
        raw_categorical = ['structure_type', 'frame_type', 'material_flag', 'pole_tower_flag',
                          'hftd', 'landslide_hazard', 'corrosion_zone']
        raw_binary = ['pge_owned', 'joint_pole_ind', 'underbuild_ind', 'guest_ind', 'multi_pole_flag']
        
        exclude_cols = id_cols + raw_categorical + raw_binary + ['installed_year', 'oldest_insulator_year']
        
        feature_cols = [col for col in structures_data.columns if col not in exclude_cols]
        
        # Manual pruning of weak/duplicative structure features
        # - drop 'peak_wind_2015' (if you always include wx_daily_max_gust from hourly/daily weather)
        # - drop joint/underbuild/guest flags (weak signal)
        # Manual pruning of weak or redundant structure features
        _prune = {
            # --- structural redundancy ---
            'peak_wind_2015',              # redundant with wx_daily_max_gust
            'joint_pole_ind_binary',       # weak signal
            'underbuild_ind_binary',       # weak signal
            'guest_ind_binary',            # weak signal
            'corrosion_atmospheric',       # redundant with corrosion_zone_encoded
            'corrosion_soil',              # redundant with corrosion_zone_encoded
            'pge_owned_binary',            # low variability
        
            # --- network redundancy ---
            'node_density_500m',           # drop, keep 1 km version
            'volt_max_kv',                 # drop, keep volt_mean_kv
            'volt_bin_lt60',
            'volt_bin_60_115',
            'volt_bin_115_230',
            'volt_bin_230_500',
            'volt_bin_gte500',
        
            # --- meteorological redundancy ---
            'nld_sm_10_40cm',              # drop deeper layers, keep surface 0–10 cm
            'nld_sm_40_100cm',
            'nld_sm_100_200cm',
            
            'ltg_glm_flash_count_r1km',
            'ltg_glm_flash_count_r10km',
            
            'acs_poverty_rate',
            'lf_fuel_code_40',
            
            'aspect_deg',
            'tpi_300m',
            'tri_1km',
            
            'dist_flowline_m',
            'dist_waterbody_m',
            'dist_wetland_m',
            'within_30m_riparian',
            'within_100m_riparian',
            
            
            
        }
        feature_cols = [c for c in feature_cols if c not in _prune]



        
        # Data type validation and cleaning (same as original)
        features_data = structures_data[feature_cols].copy()
        
        string_cols_found = []
        fixed_cols = []
        
        for col in feature_cols:
            col_data = features_data[col]
            is_text_like = (
                pd.api.types.is_object_dtype(col_data)
                or pd.api.types.is_string_dtype(col_data)
                or pd.api.types.is_categorical_dtype(col_data)
            )

            if is_text_like:
                string_cols_found.append(col)
                unique_vals = col_data.dropna().unique()[:10]
                
                if len(unique_vals) < 50:
                    features_data[f'{col}_encoded'] = pd.Categorical(col_data.fillna('UNKNOWN')).codes
                    fixed_cols.append(f'{col}_encoded')
                else:
                    features_data[col] = pd.to_numeric(col_data, errors='coerce').fillna(0)
                    fixed_cols.append(col)
            
            elif pd.api.types.is_bool_dtype(col_data):
                features_data[col] = col_data.astype(int)
                fixed_cols.append(col)
            
            else:
                fixed_cols.append(col)
        
        # Use cleaned columns
        if string_cols_found:
            final_feature_cols = [col for col in fixed_cols if col in features_data.columns]
        else:
            final_feature_cols = feature_cols
        
        # Final validation
        for col in final_feature_cols:
            if (
                pd.api.types.is_object_dtype(features_data[col])
                or pd.api.types.is_string_dtype(features_data[col])
                or pd.api.types.is_categorical_dtype(features_data[col])
            ):
                features_data[col] = pd.to_numeric(features_data[col], errors='coerce').fillna(0)
        
        # Remove duplicate FIA encoding if present
        if 'fia_encoded' in features_data.columns:
            first_index = [i for i, c in enumerate(final_feature_cols) if c == 'fia_encoded']
            if len(first_index) > 1:
                # keep only the first occurrence
                first_to_keep = first_index[0]
                final_feature_cols = [c for i, c in enumerate(final_feature_cols)
                                      if not (c == 'fia_encoded' and i != first_to_keep)]
                features_data = features_data.loc[:, ~features_data.columns.duplicated()]
        
        feature_matrix = features_data[final_feature_cols].values.astype(np.float32)
        return feature_matrix, final_feature_cols
    
    def prepare_node_features(self):
        """
        Build the baseline (static) node feature matrix from self.structures_processed.
        This mirrors older pipelines so build_all() and save_data() keep working.
        """
        print("Preparing baseline node feature matrix...")
    
        if getattr(self, "structures_processed", None) is None:
            raise RuntimeError(
                "structures_processed is None. Run preprocess_structures() and "
                "aggregate_insulator_features() before prepare_node_features()."
            )
    
        X, cols = self._convert_to_feature_matrix(self.structures_processed)
        self.node_features = X.astype(np.float32, copy=False)
        self.feature_names = list(cols)
    
        print(f"Created baseline node feature matrix: {self.node_features.shape}")
        print(f"Baseline features ({len(self.feature_names)}): {self.feature_names}")


    def process_failure_events(self):
        """Process failure events, normalize timestamp, filter, and sort."""
        print("Processing failure events...")
    
        import re, datetime as _dt
        df = self.failures.reset_index(drop=True).copy()
        coverage = self._compute_dataset_coverage()
    
        # Stable original-file row index
        df["__row_idx"] = df.index.astype("int64")
    
        # Fix the typo in column name
        if "struture_no_allFailure" in df.columns:
            df = df.rename(columns={"struture_no_allFailure": "structure_no_allFailure"})
    
        # Failure categories (if present)
        if "Cause_driver" in df.columns:
            self.failure_categories = pd.Categorical(df["Cause_driver"].fillna("unknown"))
            self.category_mapping = dict(enumerate(self.failure_categories.categories))
            df["__reason_code"] = self.failure_categories.codes.astype("int32")
        else:
            self.failure_categories = None
            self.category_mapping = None
            df["__reason_code"] = 0
    
        # --------- Robust date/time coercion ----------
        def _coerce_date(val):
            """Accept pd.Timestamp / datetime / string; return date-normalized Timestamp or NaT."""
            if pd.isna(val):
                return pd.NaT
            # already datetime-like
            if isinstance(val, (pd.Timestamp, _dt.datetime, _dt.date)):
                try:
                    return pd.Timestamp(val).normalize()
                except Exception:
                    return pd.NaT
            s = str(val).strip()
            if not s:
                return pd.NaT
            # try best-effort parsing (handles '11/27/2018', '2018-11-27', etc.)
            try:
                return pd.to_datetime(s, errors="coerce").normalize()
            except Exception:
                return pd.NaT
    
        def _coerce_time(val):
            """Accept datetime.time / Timestamp / string like H:MM, HH:MM[, AM/PM]; return time or None."""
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
            # normalize "H:MM" -> "HH:MM"
            if re.fullmatch(r"\d:\d{2}(\s*[AP]M)?", s, flags=re.IGNORECASE):
                s = "0" + s
            # Try strict 24h, then general parser (supports AM/PM too)
            for fmt in ("%H:%M",):
                try:
                    return pd.to_datetime(s, format=fmt, errors="raise").time()
                except Exception:
                    pass
            try:
                return pd.to_datetime(s, errors="raise").time()
            except Exception:
                return None
    
        # Build __ts (drop if either date or time invalid/missing — per your requirement)
        dates = df.get("date_allFailure", pd.Series(index=df.index, dtype=object)).apply(_coerce_date)
        times = df.get("outage_time_out", pd.Series(index=df.index, dtype=object)).apply(_coerce_time)
    
        df["__ts"] = [
            (pd.Timestamp.combine(d.date(), t) if (pd.notna(d) and t is not None) else pd.NaT)
            for d, t in zip(dates, times)
        ]
    
        before = len(df)
        df = df.dropna(subset=["__ts"]).copy()
        dropped = before - len(df)
        if dropped:
            print(f"[EVENTS] Dropped {dropped} events due to missing/invalid date/time.")
    
        # Deterministic chronological order; tiebreak by original row order
        df = df.sort_values(["__ts", "__row_idx"]).reset_index(drop=True)

        df["__event_date"] = pd.to_datetime(df["__ts"]).dt.normalize()

        valid_dates = coverage["valid_dates"]
        weather_dates = coverage["weather_available_dates"]
        nldas_dates = coverage["nldas_available_dates"]
        imputed_dates = coverage["weather_imputed_dates"]

        unsupported_weather = ~df["__event_date"].isin(weather_dates)
        unsupported_nldas = ~df["__event_date"].isin(nldas_dates)
        imputed_weather = df["__event_date"].isin(imputed_dates)
        unsupported_overlap = ~df["__event_date"].isin(valid_dates)

        print(
            "[EVENT_FILTER] "
            f"outside_weather={int(unsupported_weather.sum())} | "
            f"outside_nldas={int(unsupported_nldas.sum())} | "
            f"imputed_weather={int(imputed_weather.sum())}"
        )

        self.event_filter_summary = {
            "dropped_invalid_timestamp": int(dropped),
            "outside_weather": int(unsupported_weather.sum()),
            "outside_nldas": int(unsupported_nldas.sum()),
            "imputed_weather": int(imputed_weather.sum()),
            "kept_valid_events": int((~unsupported_overlap).sum()),
        }
        if imputed_weather.any():
            print(f"[EVENT_FILTER] dropping {int(imputed_weather.sum())} events on imputed-weather days")

        df = df[~unsupported_overlap].copy()
    
        self.failures_processed = df
        print(
            f"Processed {len(self.failures_processed)} failure events "
            f"(first={self.failures_processed['__ts'].min()}, last={self.failures_processed['__ts'].max()})"
        )
        if self.category_mapping:
            print(f"Failure categories ({len(self.category_mapping)}): {list(self.category_mapping.values())}")

    
    def build_failure_graphs(self, existing_state: Optional[dict] = None):
        """
        Build graph data for each failure event with temporal insulator accuracy
        MEMORY EFFICIENT: Saves graphs one by one instead of storing in memory
        
        CRITICAL: This function now accounts for insulator replacements to ensure
        each graph represents the actual grid state at the time of failure.
        """
        print("Building graphs for failure events (with temporal insulator accuracy)...")
        print("Creating structure lookup tables for better matching...")

        # Initialize FeatureManager when available
        if FeatureManager is not None and self.feature_manager is None:
            if not self.feature_root.exists():
                try:
                    self.feature_root.mkdir(parents=True, exist_ok=True)
                except Exception:
                    pass
            print(f"Initializing FeatureManager with root: {self.feature_root}")
            try:
                self.feature_manager = FeatureManager(str(self.feature_root.parent), registry=TEMPORAL_REGISTRY)
            except Exception as e:
                print(f"Warning: FeatureManager initialization failed: {e}")
                self.feature_manager = None
        
        # Create output directory for individual graphs
        if existing_state is None:
            existing_state = self._collect_existing_graph_state()

        graphs_dir = existing_state["graphs_dir"]
        
        temporal_analysis = {'replacements_affected': 0, 'total_temporal_checks': 0}
        saved_graphs = len(existing_state["valid_files"])
        next_graph_index = existing_state["next_index"]
        completed_rows = existing_state["completed_rows"]
        output_dir_size_bytes = self._compute_output_dir_size_bytes()
        print(
            f"[OUTPUT] folder={self.output_dir} | "
            f"current_size_gb={output_dir_size_bytes / (1024**3):.2f} | "
            f"limit_gb={self.max_output_bytes / (1024**3):.2f}"
        )
        
        if completed_rows:
            print(f"[RESUME] continuing with {len(completed_rows)} validated existing graphs")
        
        # Limit events for testing/memory management
        events_to_process = self.failures_processed
        if self.max_events:
            events_to_process = self.failures_processed.head(self.max_events)
            print(f"LIMITING to first {self.max_events} events for testing")
            
        # Use the precomputed timestamp and original row order from process_failure_events
        if "__row_idx" not in events_to_process.columns:
            events_to_process = events_to_process.reset_index().rename(columns={"index": "__row_idx"})
        if "__ts" not in events_to_process.columns:
            raise RuntimeError("Expected '__ts' in failures_processed; run process_failure_events() first")
        
        # Already filtered there; just sort for determinism here too
        events_to_process = events_to_process.sort_values(["__ts", "__row_idx"]).reset_index(drop=True)
        
        # If nothing left after filtering, bail out cleanly
        if len(events_to_process) == 0:
            print("No valid events to process after timestamp filtering. Exiting builder early.")
            return 0  # prevents division-by-zero later
                
        # CACHE: Pre-compute temporal features for unique failure years to avoid recomputation
        print("Pre-computing temporal features for unique failure years...")
        unique_years = sorted(pd.to_datetime(events_to_process["__ts"]).dt.year.dropna().astype(int).unique().tolist())
        print(f"Found {len(unique_years)} unique failure years: {sorted(unique_years)}")
        
        # Pre-compute temporal features for each unique year
        temporal_features_cache = {}
        for year in unique_years:
            cached_temporal = self.load_cached_temporal_node_features(year)
            if cached_temporal is not None:
                print(f"  Loading cached temporal features for {year}...")
                temporal_features_cache[year] = (cached_temporal, self.feature_names)
                continue

            year_timestamp = pd.Timestamp(f'{year}-07-01')  # Mid-year as representative
            print(f"  Computing temporal features for {year}...")
            temporal_features_cache[year] = self.compute_temporal_node_features(year_timestamp)
        
        print(f"Temporal features cache ready for {len(temporal_features_cache)} years")
        
        # Create comprehensive lookup for matching failure events to structures
        node_lookup = self.node_lookup if self.node_lookup is not None else self.structures_processed[['etgis_id', 'structure_no', 'sap_func_loc_no']].reset_index().rename(columns={'index': 'node_id'})
        structure_lookup = {}
        struct_lookup = {}
        nodeid_to_etgis = {}

        for row in node_lookup.itertuples(index=False):
            node_id = int(getattr(row, 'node_id'))
            etl_key = str(getattr(row, 'sap_func_loc_no', '')).strip()
            struct_key = str(getattr(row, 'structure_no', '')).strip()
            etgis_id = getattr(row, 'etgis_id', None)

            if etl_key and etl_key != 'nan':
                structure_lookup[etl_key] = node_id
            if struct_key and struct_key != 'nan':
                struct_lookup[struct_key] = node_id
            if etgis_id is not None and str(etgis_id).strip() and str(etgis_id).strip() != 'nan':
                nodeid_to_etgis[node_id] = etgis_id

        print(f"Created lookup tables: {len(structure_lookup)} ETL keys, {len(struct_lookup)} structure keys")
        
        successful_matches = 0
        matching_details = {'etl_match': 0, 'struct_match': 0, 'no_match': 0}
        
        remaining_events = events_to_process[~events_to_process["__row_idx"].isin(completed_rows)].copy()
        print(f"[RESUME] Remaining events to build: {len(remaining_events)} / {len(events_to_process)}")
        event_iter = remaining_events.iterrows()
        if sys.stdout.isatty() or sys.stderr.isatty():
            event_iter = tqdm(
                event_iter,
                total=len(remaining_events),
                desc="Processing failure events",
            )

        for event_idx, failure_event in event_iter:
            
            failure_timestamp = pd.Timestamp(failure_event['__ts'])
            
            # Optionally compute outage_time_in if duration exists
            dur = pd.to_numeric(failure_event.get('outage_durn_mins', ''), errors='coerce')
            if pd.notna(failure_timestamp) and not np.isnan(dur):
                outage_time_in = failure_timestamp + pd.to_timedelta(dur, unit='m')
            else:
                outage_time_in = None
            
                        
            # Try to match failure event to structure
            etl_key = str(failure_event.get('ETL_no_allFailure', '')).strip()
            struct_key = str(failure_event.get('structure_no_allFailure', '')).strip()
            
            failed_node_id = None
            match_method = None
            failed_structure_id = None
            
            # Primary matching: ETL number
            if etl_key and etl_key in structure_lookup:
                failed_node_id = structure_lookup[etl_key]
                match_method = 'etl'
                matching_details['etl_match'] += 1
                failed_structure_id = nodeid_to_etgis.get(failed_node_id, self.structures_processed.iloc[failed_node_id]['etgis_id'])
            # Secondary matching: Structure number
            elif struct_key and struct_key in struct_lookup:
                failed_node_id = struct_lookup[struct_key]
                match_method = 'struct'
                matching_details['struct_match'] += 1
                failed_structure_id = nodeid_to_etgis.get(failed_node_id, self.structures_processed.iloc[failed_node_id]['etgis_id'])
            else:
                matching_details['no_match'] += 1
                # Print first few unmatched for debugging
                if matching_details['no_match'] <= 5:
                    print(f"  Unmatched event {event_idx}: ETL='{etl_key}', Struct='{struct_key}'")
                continue  # Skip if we can't match the failure to a structure
            
            successful_matches += 1
            
            # TEMPORAL ANALYSIS: Get active insulators at failure time
            temporal_analysis['total_temporal_checks'] += 1
            active_insulators = self.get_temporal_insulators(failed_structure_id, failure_timestamp)
            
            # Check if this structure has replacement patterns
            if (failed_structure_id in self.insulator_replacement_patterns and 
                self.insulator_replacement_patterns[failed_structure_id]['pattern_type'] == 'replacement_detected'):
                temporal_analysis['replacements_affected'] += 1
            
            # USE CACHED TEMPORAL NODE FEATURES for performance for insulators
            failure_year = failure_timestamp.year
            temporal_node_features, _ = temporal_features_cache[failure_year]

            snapshot = self.feature_manager.get_snapshot(
                node_ids=self.node_lookup['node_id'].values,
                event_date=failure_timestamp,
                node_lookup=self.node_lookup[['node_id', 'etgis_id']]
            )

            if snapshot is None or snapshot.get('node', None) is None:
                raise ValueError("FeatureManager returned no node snapshot")
            
            # 1) get snapshot df
            snap_df = snapshot["node"]
            
            # --- NEW: print entry banner for this event (lightweight every time) ---
            print(f"\n[GRAPH] event_idx={event_idx} ts={failure_timestamp} -> snapshot cols={len(snap_df.columns)} "
                  f"| index_name={snap_df.index.name} | rows={len(snap_df)}")
            
            # --- NEW: if node_id is already the index, move it to a column ---
            if snap_df.index.name == "node_id":
                snap_df = snap_df.reset_index()
            
            # Ensure we align by node_id (the ids you passed in)
            if "node_id" not in snap_df.columns:
                # fallbacks if provider named it differently (shouldn't be needed, but safe)
                for idcol in ("etgis_id", "structure_id"):
                    if idcol in snap_df.columns:
                        print(f"[GRAPH] renaming id column {idcol} -> node_id for alignment")
                        snap_df = snap_df.rename(columns={idcol: "node_id"})
                        break
            
            # If we still don't have node_id, raise (prevents silent NaNs)
            if "node_id" not in snap_df.columns:
                raise ValueError("Snapshot is missing 'node_id' column; cannot align features.")
            
            # Keep a copy of original columns for later diffs
            _cols_before_align = list(snap_df.columns)
            
            # Use an ordered merge to guarantee exact row order and avoid all-NaNs
            ordered_ids = self.node_lookup[["node_id"]].copy()
            snap_df = ordered_ids.merge(snap_df, on="node_id", how="left").set_index("node_id")
            
            # --- NEW: column diagnostics right after alignment ---
            must_have = ["month_sin", "month_cos"]
            nice_to_have = ["eb_bird_presence"]
            present_now = set(snap_df.columns)
            missing_now = [c for c in (must_have + nice_to_have) if c not in present_now]
            print(f"[GRAPH][post-align] cols={len(snap_df.columns)} "
                  f"| missing_must={ [c for c in must_have if c not in present_now] } "
                  f"| has_eb_presence={'eb_bird_presence' in present_now}")
            
            # For the very first event (or resume point), print a richer snapshot
            if event_idx == remaining_events.index[0]:
                print("\n[DEBUG] FeatureManager snapshot columns (first event BEFORE any local transform):")
                cols = list(snap_df.columns)
                print(f"Total snapshot cols: {len(cols)}")
                print(cols[:80])
            
                fams = {
                    "terrain": [c for c in cols if c in ("elev_m","slope_deg","aspect_deg","tpi_300m","tri_300m","tpi_1km","tri_1km","relief_1km","aspect_sin","aspect_cos")],
                    "riparian": [c for c in cols if c in ("dist_flowline_m","dist_waterbody_m","dist_wetland_m","riparian_proximity_m","within_30m_riparian","within_100m_riparian")],
                    "nlcd": [c for c in cols if c.startswith("nlcd_") or c in ("source_landcover","source_tcc")],
                    "usdm": [c for c in cols if c.startswith("usdm_")] + [c for c in ("dm_class","usdm_dm_class") if c in cols],
                    "weather": [c for c in cols if c.startswith("wx_")],
                    "nldas": [c for c in cols if c.startswith("nld_")],
                    "ebird": [c for c in cols if c.startswith("eb_")],
                    "ltg": [c for c in cols if c.startswith("ltg_") or c == "ltg_count_10km"],
                }
                for k,v in fams.items():
                    print(f"[DEBUG][fam:{k}] count={len(v)} sample={v[:10]}")
            
                # Quick null fractions for a few key columns
                for c in ["ltg_count_10km", "usdm_usdm_severity", "nlcd_landcover", "nlcd_canopy_pct"] + must_have:
                    if c in snap_df.columns:
                        frac = 1.0 - float(snap_df[c].isna().mean())
                        print(f"[DEBUG][non-null] {c}: {frac:.3f}")
            
            # 2) aggregate eBird: SUM across species into one feature (diagnose both before & after)
            eb_cols = [c for c in snap_df.columns if c.startswith("eb_")]
            if eb_cols:
                print(f"[EBIRD][aggregate] species_cols={len(eb_cols)} (sample {eb_cols[:5]})")
                # If eb_bird_presence already exists, retain it; else create from species
                if "eb_bird_presence" not in snap_df.columns:
                    snap_df["eb_bird_presence"] = snap_df[eb_cols].sum(axis=1, skipna=True)
            
                # Drop species columns but keep the aggregate
                to_drop = [c for c in eb_cols if c != "eb_bird_presence"]
                pre = set(snap_df.columns)
                snap_df = snap_df.drop(columns=to_drop)
                print(f"[EBIRD][aggregate] dropped_species={len(to_drop)} -> cols_change={len(pre)}->{len(snap_df.columns)}")
            
            # 3) encode drought class (string) to numeric and drop original
            if "dm_class" in snap_df.columns:
                map_dm = {"None": np.nan, "D0": 0, "D1": 1, "D2": 2, "D3": 3, "D4": 4}
                snap_df["usdm_dm_class"] = snap_df["dm_class"].map(map_dm)
                snap_df = snap_df.drop(columns=["dm_class"])
                print("[USDM] added usdm_dm_class and dropped dm_class")
            
            # 3a) DROP NLCD string provenance columns (prevents pointless all-NaN cols)
            drop_provenance = [c for c in ("source_landcover", "source_tcc") if c in snap_df.columns]
            if drop_provenance:
                snap_df = snap_df.drop(columns=drop_provenance)
                print(f"[NLCD] dropped provenance columns: {drop_provenance}")

            # Keep critical event-level features present even when upstream providers have sparse coverage.
            stable_defaults = {
                "ltg_count_10km": np.float32(0.0),
                "eb_bird_presence": np.float32(0.0),
            }
            for col, default in stable_defaults.items():
                if col not in snap_df.columns:
                    snap_df[col] = default
                    print(f"[SCHEMA][inject] added missing {col} with default {float(default):.1f}")
                elif snap_df[col].isna().all():
                    snap_df[col] = default
                    print(f"[SCHEMA][fill] replaced all-NaN {col} with default {float(default):.1f}")
            
            # 4) align order to node index (this preserves row order with our graph nodes)
            snap_df = snap_df.reindex(self.node_lookup['node_id'].values)
            
            # --- PRUNE (your list, cleaned, and guarded to NOT drop month_* or eb aggregate) ---
            must_have = ["month_sin", "month_cos"]
            _keep_always = set(must_have + ["eb_bird_presence"])
            
            _snapshot_prune = [
                # network bins coming from FeatureManager
                "volt_bin_lt60","volt_bin_60_115","volt_bin_115_230","volt_bin_230_500","volt_bin_gte500",
                "volt_max_kv",              # if you only keep volt_mean_kv
                "node_density_500m",        # if you only keep 1km density
            
                # nldas deep layers & far lightning rings
                "nld_sm_10_40cm","nld_sm_40_100cm","nld_sm_100_200cm",
                "ltg_glm_flash_count_r1km","ltg_glm_flash_count_r10km","ltg_swdi_tile_cg_count","ltg_glm_flash_count_r2km",
            
                # terrain extras
                "aspect_deg","tpi_300m","tri_1km","relief_1km","tpi_1km",
            
                # duplicates / less useful
                "multi_pole_flag_binary",
            
                # detailed hydro distances if you keep only the composite
                "dist_flowline_m","dist_waterbody_m","dist_wetland_m","within_30m_riparian","within_100m_riparian",
            
                # optional removals per your earlier preference
                "wx_daily_mean_ws","usdm_dm_class","lf_fuel_code_40","acs_poverty_rate","etgis_id",
            
                # NOTE: remove these from prune to keep them; comment back in if you want to drop
                "aspect_sin","aspect_cos","elev_m",
            ]
            # never allow pruning of the protected set
            _snapshot_prune = [c for c in _snapshot_prune if c not in _keep_always]
            
            pre_cols = set(snap_df.columns)
            to_prune = [c for c in _snapshot_prune if c in pre_cols]
            snap_df = snap_df.drop(columns=to_prune, errors="ignore")
            post_cols = set(snap_df.columns)
            actually_dropped = sorted(list(pre_cols - post_cols))
            print(f"[PRUNE] requested={len(_snapshot_prune)} present={len(to_prune)} dropped={len(actually_dropped)} "
                  f"| cols {len(pre_cols)}->{len(post_cols)}")
            if any(c in actually_dropped for c in must_have):
                print("[PRUNE][ERROR] Month cyclics were dropped by prune list!")
                raise RuntimeError("Prune list removed month_sin/month_cos unexpectedly")
            
            # 5) coerce any residual non-numeric columns to numeric (safe for extension dtypes)
            from pandas.api.types import is_numeric_dtype
            non_num = [c for c in snap_df.columns if not is_numeric_dtype(snap_df[c].dtype)]
            if non_num:
                print(f"[CAST] coercing to numeric with errors='coerce': {non_num[:10]} (total {len(non_num)})")
                snap_df[non_num] = snap_df[non_num].apply(pd.to_numeric, errors="coerce")
            
            # ---------- SCHEMA ALIGN (NO IMPUTE) + SKIP IF ALL-NaN COLS ----------
            # Freeze canonical schema on the 1st *accepted* event; enforce thereafter
            if self.feature_schema is None:
                # seed the schema with whatever survived prune for this event
                # (must-haves should already be present; if not, inject as NaN so we can catch/skip later)
                for c in must_have:
                    if c not in snap_df.columns:
                        print(f"[SCHEMA][WARN] injecting missing required column: {c}")
                        snap_df[c] = np.nan
                self.feature_schema = list(snap_df.columns)
                print(f"[SCHEMA] tentatively frozen with {len(self.feature_schema)} columns")
            else:
                # add missing expected columns as NaN; drop extras; order columns
                missing = [c for c in self.feature_schema if c not in snap_df.columns]
                extra   = [c for c in snap_df.columns if c not in self.feature_schema]
                if missing or extra:
                    print(f"[SCHEMA][align] add_missing={len(missing)} drop_extra={len(extra)}")
                    for c in missing:
                        snap_df[c] = np.nan
                    if extra:
                        snap_df = snap_df.drop(columns=extra, errors="ignore")
                snap_df = snap_df.reindex(columns=self.feature_schema)
            
            # If ANY column is completely NaN for this event → SKIP this event (no zeros)
            all_nan_cols = [c for c in snap_df.columns if snap_df[c].isna().all()]
            if all_nan_cols:
                show = all_nan_cols[:8]
                more = len(all_nan_cols) - len(show)
                more_msg = f" (+{more} more)" if more > 0 else ""
                print(f"[EVENT:SKIP] event_idx={event_idx} ts={failure_timestamp} has all-NaN columns: {show}{more_msg}. Skipping.")
                if hasattr(self, "skipped_events"):
                    self.skipped_events.append((event_idx, pd.Timestamp(failure_timestamp), "all_nan_columns", all_nan_cols))
                continue  # ← skip building this graph
            
            # ---------- IMPUTATION (MEDIAN; PARTIAL NaNs ONLY) ----------
            # Build impute map once (first accepted event) from medians; do not use zeros
            if self.impute_values is None:
                impute = {}
                for c in self.feature_schema:
                    s = pd.to_numeric(snap_df[c], errors="coerce")
                    if s.notna().any():
                        med = np.nanmedian(s.to_numpy(dtype="float32"))
                        if not np.isnan(med):
                            impute[c] = np.float32(med)
                self.impute_values = impute
                few = {k: float(v) for k, v in list(self.impute_values.items())[:6]}
                print(f"[IMPUTE] frozen medians for {len(self.impute_values)} cols; sample={few}")
            
            # Apply imputation only where we have a value and there are NaNs (partial gaps)
            for c in snap_df.columns:
                if not is_numeric_dtype(snap_df[c]):
                    snap_df[c] = pd.to_numeric(snap_df[c], errors="coerce")
                if c in self.impute_values and snap_df[c].isna().any():
                    snap_df[c] = snap_df[c].fillna(self.impute_values[c])
            
            # Final safety: if any NaNs remain, skip this event
            if snap_df.isna().any().any():
                cols_still_nan = [c for c in snap_df.columns if snap_df[c].isna().any()]
                print(f"[EVENT:SKIP] residual NaNs after impute in columns: {cols_still_nan}. "
                      f"Skipping event_idx={event_idx} ts={failure_timestamp}.")
                if hasattr(self, "skipped_events"):
                    self.skipped_events.append((event_idx, pd.Timestamp(failure_timestamp), "residual_nans", cols_still_nan))
                continue
            
            # Ensure float32 and log a few key coverage stats
            snap_df = snap_df.astype("float32", copy=False)
            missing_final = [c for c in must_have if c not in snap_df.columns]
            print(f"[GRAPH][pre-array] cols={len(snap_df.columns)} "
                  f"| missing_required={missing_final} | has_eb={'eb_bird_presence' in snap_df.columns}")
            for c in (["ltg_count_10km","usdm_usdm_severity","nlcd_landcover","nlcd_canopy_pct"] + must_have):
                if c in snap_df.columns:
                    nn = 1.0 - float(snap_df[c].isna().mean())
                    print(f"[GRAPH][non-null@event] {c}: {nn:.3f}")
            
            # 7) convert to array and concat
            snap_arr = snap_df.to_numpy()
            print(f"[GRAPH] snap feature block shape={snap_arr.shape}")
            
            # Defensive: same rows as nodes
            if snap_arr.shape[0] != len(self.node_lookup):
                raise RuntimeError(f"[GRAPH] row count mismatch: snap_arr={snap_arr.shape[0]} vs nodes={len(self.node_lookup)}")
            
            # 7b) concatenate with existing temporal features
            temporal_node_features = np.concatenate([temporal_node_features, snap_arr], axis=1)
            
            # 8) record names once (post-aggregation) + print the list we freeze
            if self.node_feature_names is None:
                self.node_feature_names = list(self.feature_names) + list(snap_df.columns)
                print(f"[GRAPH][feature_names.frozen] total={len(self.node_feature_names)} "
                      f"| includes_month={set(must_have) <= set(self.node_feature_names)} "
                      f"| includes_eb={'eb_bird_presence' in self.node_feature_names}")
            else:
                # Check that we’re not silently changing width across events
                if len(self.node_feature_names) != (len(self.feature_names) + snap_arr.shape[1]):
                    raise RuntimeError(
                        "[GRAPH][ERROR] feature width drift across events: "
                        f"frozen={len(self.node_feature_names)} vs current="
                        f"{(len(self.feature_names) + snap_arr.shape[1])}"
                    )

            # Create binary failure labels (one-hot vector) - keep as requested
            failure_labels = np.zeros(len(self.structures_processed), dtype=np.int32)
            failure_labels[failed_node_id] = 1
            
            # Create failure reason labels (encoded scalar for multi-task learning)
            reason_code = int(failure_event.get('__reason_code', 0))
            
            # OPTIMIZED: Store temporal node features + metadata, use shared edges
            graph_data = {
                'event_id': event_idx,  # loop index (depends on current sorting)
                # NEW: keep a stable pointer to the CSV row regardless of sorting
                'source_row': int(failure_event['__row_idx']) if '__row_idx' in failure_event else None,
                'outage_time_in': outage_time_in,
                'failed_node_id': failed_node_id,
                'failure_labels': failure_labels,  # Binary array as requested
                'failure_reason': reason_code,      # Scalar for multi-task learning
                'event_date': failure_event.get('date_allFailure', ''),
                'failure_timestamp': failure_timestamp,
                'cause_driver': failure_event.get('Cause_driver', 'unknown'),
                'match_method': match_method,
                'etl_key': etl_key,
                'struct_key': struct_key,
                'failed_structure_id': failed_structure_id,
                'active_insulators_at_failure': active_insulators,
                # TEMPORAL: Each graph gets its own node features (accurate for timestamp)
                'node_features': temporal_node_features,
                # SHARED: edge_index and edge_features saved as templates (don't change per graph)
                # These will be loaded separately to save space
            }
            
            # Save immediately to disk and free memory
            graph_file = graphs_dir / f'{self.graph_output_prefix}{next_graph_index:04d}.npy'
            projected_size = output_dir_size_bytes + temporal_node_features.nbytes + failure_labels.nbytes + 4096
            if projected_size > self.max_output_bytes:
                self.output_limit_hit = True
                print(
                    f"[OUTPUT_LIMIT] stopping before {graph_file.name}: "
                    f"projected_size_gb={projected_size / (1024**3):.2f} exceeds "
                    f"limit_gb={self.max_output_bytes / (1024**3):.2f}"
                )
                break
            np.save(graph_file, graph_data)
            output_dir_size_bytes += graph_file.stat().st_size
            saved_graphs += 1
            next_graph_index += 1
            self.completed_graph_rows.add(int(graph_data["source_row"]))
        
        print(f"Successfully saved {saved_graphs} graphs out of {len(events_to_process)} failure events")
        if len(events_to_process) > 0:
            print(f"Match rate: {successful_matches/len(events_to_process)*100:.1f}%")
        else:
            print("Match rate: N/A (no events)")
        print(f"Matching breakdown: ETL={matching_details['etl_match']}, "
              f"Struct={matching_details['struct_match']}, No match={matching_details['no_match']}")
        
        # Print temporal analysis results
        print(f"\nTEMPORAL INSULATOR ANALYSIS:")
        print(f"  Total structures checked: {temporal_analysis['total_temporal_checks']:,}")
        print(f"  Structures with replacement patterns affecting failure: {temporal_analysis['replacements_affected']:,}")
        if temporal_analysis['total_temporal_checks'] > 0:
            print(f"  Replacement impact rate: {temporal_analysis['replacements_affected']/temporal_analysis['total_temporal_checks']*100:.1f}%")
        print(f"  -> This ensures your GNN sees the correct insulator state at each failure time")
        
        return saved_graphs
    
    def save_data(self, num_graphs: int):
        """Save processed data and metadata"""
        print("Saving metadata and templates...")
        
        # Save metadata
        # Determine node/edge feature names
        node_feature_names = self.node_feature_names if self.node_feature_names is not None else self.feature_names
        # If edge feature names are missing (resume without metadata), attempt to infer from schema or array width
        edge_feature_names = self.edge_feature_names
        if edge_feature_names is None:
            try:
                import json as _json
                schema_path = self.output_dir / 'edge_features_schema.json'
                if schema_path.exists():
                    with open(schema_path, 'r', encoding='utf-8') as _f:
                        _sch = _json.load(_f)
                    edge_feature_names = _sch.get('columns', None)
            except Exception:
                edge_feature_names = None
        if edge_feature_names is None:
            # Fallback to generic names by width
            width = self.edge_features.shape[1] if isinstance(self.edge_features, np.ndarray) else 0
            edge_feature_names = [f'edge_feat_{i}' for i in range(width)]

        metadata = {
            'num_nodes': len(self.structures_processed),
            'num_edges': self.edge_index.shape[1],
            'num_node_features': len(node_feature_names),
            'num_edge_features': len(edge_feature_names),
            'num_graphs': num_graphs,
            'feature_names': node_feature_names,
            'edge_feature_names': edge_feature_names,
            'category_mapping': self.category_mapping,
            'node_lookup': self.node_lookup.to_dict('records'),
            'max_events_processed': self.max_events,
            'coverage_summary': {
                'weather_root': self.coverage_summary.get('weather_root') if self.coverage_summary else None,
                'nldas_root': self.coverage_summary.get('nldas_root') if self.coverage_summary else None,
                'valid_start': str(self.coverage_summary.get('valid_start')) if self.coverage_summary else None,
                'valid_end': str(self.coverage_summary.get('valid_end')) if self.coverage_summary else None,
            },
            'data_processing_root': str(self.data_processing_root),
            'feature_root': str(self.feature_root),
            'event_filter_summary': getattr(self, 'event_filter_summary', {}),
            'shard_info': getattr(self, 'shard_info', None),
            'output_limit_hit': self.output_limit_hit,
            'skipped_events': [
                {
                    'event_idx': int(event_idx),
                    'timestamp': str(ts),
                    'reason': reason,
                    'columns': cols,
                }
                for event_idx, ts, reason, cols in self.skipped_events
            ],
        }
        
        with open(self.output_dir / 'metadata.pkl', 'wb') as f:
            pickle.dump(metadata, f)
        
        # Save SHARED templates only when they are missing in this output directory.
        # Sharded runs materialize these upfront, so rewriting them just adds I/O and
        # can interfere with memory-mapped readers on shared filesystems.
        shared_arrays = [
            ('edge_index_shared.npy', self.edge_index),
            ('edge_features_shared.npy', self.edge_features),
            ('node_features_baseline.npy', self.node_features),
        ]
        for filename, array in shared_arrays:
            target = self.output_dir / filename
            if target.exists():
                print(f"Shared template already present, keeping existing file: {target.name}")
                continue
            np.save(target, array)

        # Write features manifest if FeatureManager used
        if self.feature_manager is not None and node_feature_names is not None:
            try:
                from graph_builder.feature_manager import FeatureManager as _FM
                _FM("").write_manifest(str(self.output_dir), node_feature_names, self.edge_feature_names)
            except Exception:
                pass
        
        print(f"Saved metadata for {num_graphs} graphs")
        print(f"Saved SHARED edge data (major space savings!)")
        print(f"Each graph now contains: temporal node_features + failure_labels + metadata")
        print(f"Load edge_index_shared.npy and edge_features_shared.npy for complete graphs")
        print(f"Individual graphs saved in: {self.output_dir / 'graphs'}")
    
    def check_existing_progress(self):
        """Check what has already been completed and can be resumed"""
        existing_state = self._collect_existing_graph_state()
        progress = {
            'shared_edges_exist': False,
            'graphs_exist': False,
            'metadata_exists': False,
            'existing_graph_count': len(existing_state['valid_files']),
            'existing_state': existing_state,
        }
        
        # Check for shared edge files
        edge_index_file = self.output_dir / 'edge_index_shared.npy'
        edge_features_file = self.output_dir / 'edge_features_shared.npy'
        progress['shared_edges_exist'] = edge_index_file.exists() and edge_features_file.exists()
        
        # Check for metadata
        metadata_file = self.output_dir / 'metadata.pkl'
        progress['metadata_exists'] = metadata_file.exists()
        
        # Check for existing graphs
        progress['graphs_exist'] = progress['existing_graph_count'] > 0
            
        return progress
    
    def build_all(self):
        """Run the complete graph building pipeline with resume capability"""
        print("=== PGE Graph Builder ===")
        
        # Check existing progress
        progress = self.check_existing_progress()
        
        if progress['shared_edges_exist'] and progress['graphs_exist'] and progress['metadata_exists']:
            print("[RESUME] found existing build artifacts")
            print("   Shared edge files: yes")
            print(f"   Graph files: yes ({progress['existing_graph_count']} graphs)")
            print("   Metadata: yes")
            expected = len(self.failures_processed) if hasattr(self, 'failures_processed') and self.failures_processed is not None else None
            if expected is not None and progress['existing_graph_count'] >= expected:
                print("   Skipping graph building - using existing files")
                return progress['existing_graph_count']
            print("   Existing build is partial; will resume remaining events.")
        
        if progress['shared_edges_exist']:
            print("[RESUME] found shared edge files; loading them for resume")
            # Load existing shared data
            edge_index = np.load(self._resolve_shared_asset_path('edge_index_shared.npy'))
            edge_features = np.load(self._resolve_shared_asset_path('edge_features_shared.npy'))
            # Always restore shared arrays on the instance
            self.edge_index = edge_index
            self.edge_features = edge_features
            
            # Load existing metadata if available
            if progress['metadata_exists']:
                with open(self._resolve_shared_asset_path('metadata.pkl'), 'rb') as f:
                    metadata = pickle.load(f)
                print(f"   • Loaded existing metadata with {metadata['num_node_features']} node features")
                self.edge_feature_names = metadata.get('edge_feature_names', None)
                self.node_feature_names = metadata.get('feature_names', None)
                sample_file = progress['existing_state']['valid_files'][0] if progress['existing_state']['valid_files'] else None
                if sample_file is not None and self.node_feature_names is not None:
                    try:
                        sample_payload = np.load(sample_file, allow_pickle=True).item()
                        sample_width = int(sample_payload["node_features"].shape[1])
                        if len(self.node_feature_names) != sample_width:
                            print(
                                "[RESUME] ignoring stale metadata feature names "
                                f"(metadata={len(self.node_feature_names)} vs sample_graph={sample_width})"
                            )
                            self.node_feature_names = None
                    except Exception as exc:
                        print(f"[RESUME] could not validate metadata feature width against {sample_file.name}: {exc}")
                # Restore node lookup for downstream mapping
                try:
                    self.node_lookup = pd.DataFrame(metadata.get('node_lookup', []))
                except Exception:
                    self.node_lookup = None
            else:
                # No metadata: attempt to populate feature names from schema and create node_lookup
                schema_path = self._resolve_shared_asset_path('edge_features_schema.json')
                try:
                    if schema_path.exists():
                        import json as _json
                        with open(schema_path, 'r', encoding='utf-8') as _f:
                            _sch = _json.load(_f)
                        self.edge_feature_names = _sch.get('columns', None)
                except Exception:
                    self.edge_feature_names = None
                # Build node_lookup from structures later after load_data()
            
            print("   Skipping heavy edge processing - using existing shared files")
            
            loaded_runtime = self.load_shared_runtime_state()
            if not loaded_runtime:
                # Minimal data prep still needed for event processing & lookups
                # (structures, insulators aggregation, baseline features, failures)
                try:
                    self.load_data()
                    self.preprocess_structures()
                    self.aggregate_insulator_features()
                    self.prepare_node_features()
                    self.process_failure_events()
                    # If node_lookup missing, build it from structures to ensure consistent indexing
                    if self.node_lookup is None:
                        self.node_lookup = self.structures_processed[['etgis_id', 'structure_no', 'sap_func_loc_no']].reset_index()
                        self.node_lookup.columns = ['node_id', 'etgis_id', 'structure_no', 'sap_func_loc_no']
                except Exception as e:
                    print(f"   Warning during lightweight prep: {e}")
        else:
            print("[BUILD] starting from scratch")
            # Load and process data
            self.load_data()
            self.preprocess_structures()
            self.aggregate_insulator_features()
            self.process_span_features()
            self.build_edge_index_and_features()
            self.prepare_node_features()
            self.process_failure_events()
        
        # Check if we need to build graphs
        if progress['graphs_exist']:
            total_expected = len(self.failures_processed) if self.max_events is None else min(len(self.failures_processed), self.max_events)
            
            if progress['existing_graph_count'] >= total_expected:
                print(f"[RESUME] found complete graph set ({progress['existing_graph_count']}/{total_expected})")
                print("   Skipping graph building")
                num_graphs = progress['existing_graph_count']
            else:
                print(f"[RESUME] graph build progress {progress['existing_graph_count']}/{total_expected}")
                num_graphs = self.build_failure_graphs(existing_state=progress['existing_state'])
        else:
            print("[BUILD] starting graph generation")
            # Build graphs for each failure event (saves directly to disk)
            num_graphs = self.build_failure_graphs(existing_state=progress['existing_state'])
        
        # Save/update metadata and templates so resume runs keep accurate counts.
        self.save_data(num_graphs)
        
        print("=== Graph building complete! ===")
        return num_graphs

def main():
    raise SystemExit(
        "PGEGraphBuilder is retained as internal support code for the public release "
        "and is not intended to be run directly."
    )

class OptimizedGraphLoader:
    """
    Helper class to efficiently load the optimized graph data
    Combines shared edges with temporal node features and failure data
    """
    
    def __init__(self, processed_graphs_dir: str):
        self.processed_dir = Path(processed_graphs_dir)
        self.edge_index = None
        self.edge_features = None
        self.metadata = None
        
    def load_shared_data(self):
        """Load shared edge data and metadata once"""
        if self.edge_index is None:
            print("Loading shared edge data...")
            self.edge_index = np.load(self.processed_dir / 'edge_index_shared.npy')
            self.edge_features = np.load(self.processed_dir / 'edge_features_shared.npy')
            
            with open(self.processed_dir / 'metadata.pkl', 'rb') as f:
                self.metadata = pickle.load(f)
                
            print(f"Loaded shared edges: {self.edge_index.shape[1]:,} edges")
    
    def load_graph(self, graph_idx: int):
        """
        Load a complete graph by combining shared edges with temporal data
        
        Args:
            graph_idx: Index of the graph to load (0-based)
            
        Returns:
            dict: Complete graph with temporal node_features, shared edges, failure data
        """
        # Load shared data if not already loaded
        if self.edge_index is None:
            self.load_shared_data()
            
        # Load specific graph data
        graphs_dir = self.processed_dir / 'graphs'
        graph_file = graphs_dir / f'graph_{graph_idx:04d}.npy'
        
        if not graph_file.exists():
            raise FileNotFoundError(f"Graph {graph_idx} not found: {graph_file}")
            
        graph_data = np.load(graph_file, allow_pickle=True).item()
        
        # Combine with shared edge data
        complete_graph = {
            **graph_data,  # Temporal node features + failure data + metadata
            'edge_index': self.edge_index,      # Shared edges
            'edge_features': self.edge_features  # Shared edge features
        }
        
        return complete_graph
    
    def get_graph_info(self):
        """Get information about available graphs"""
        if self.metadata is None:
            self.load_shared_data()
            
        graphs_dir = self.processed_dir / 'graphs'
        graph_files = list(graphs_dir.glob('graph_*.npy'))
        
        return {
            'num_graphs': len(graph_files),
            'num_nodes': self.metadata['num_nodes'],
            'num_edges': self.metadata['num_edges'],
            'num_node_features': self.metadata['num_node_features'],
            'num_edge_features': self.metadata['num_edge_features'],
            'feature_names': self.metadata['feature_names'],
            'edge_feature_names': self.metadata['edge_feature_names']
        }

def load_optimized_graph_example():
    raise SystemExit(
        "OptimizedGraphLoader is retained for internal compatibility and does not ship "
        "with a runnable local-path example."
    )

if __name__ == "__main__":
    main()
