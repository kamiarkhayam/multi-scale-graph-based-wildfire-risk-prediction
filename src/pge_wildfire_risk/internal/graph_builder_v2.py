"""
PGE Power Grid Graph Builder v2

Augments the original graph builder with an option to construct a
connectivity-augmented edge set while preserving the original physical graph.

This module does NOT modify the original `graph_builder.py` logic or files.
Instead it:
  - Reuses the same input CSVs (`clean_structure.csv`, `clean_span.csv`, etc.)
  - Builds the physical graph exactly as v1 does
  - Optionally runs topology repair + component-level MST augmentation
  - Writes separate augmented edge files alongside the original outputs:
        edge_index_augmented.npy
        edge_features_augmented.npy
        edge_is_inferred.npy
        edge_inferred_kind.npy
"""

from __future__ import annotations

import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from graph_builder_fixed import PGEGraphBuilder as _BaseBuilder


class PGEGraphBuilderV2(_BaseBuilder):
    """
    Connectivity-aware variant of `PGEGraphBuilder`.

    - Keeps original physical edges and features intact.
    - Adds a minimal set of inferred edges to ensure the graph is connected.
    - All inferred edges are explicitly flagged in `edge_is_inferred` and
      `edge_inferred_kind`.
    """

    # Distance thresholds in meters (rough order-of-magnitude; can be tuned)
    TOPOLOGY_REPAIR_MAX_M = 100.0       # tiny gaps / snapping scale
    SUBSTATION_RADIUS_M = 300.0         # within-substation / switchyard scale
    INTER_COMPONENT_MAX_KM = 5.0        # upper bound for true ties (very conservative)

    def _haversine_km(self, lat1, lon1, lat2, lon2) -> float:
        """Great-circle distance in km between two points (degrees)."""
        lat1 = np.radians(lat1)
        lon1 = np.radians(lon1)
        lat2 = np.radians(lat2)
        lon2 = np.radians(lon2)
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        return float(6371.0088 * c)

    # ---------------- Connected components utilities ----------------

    def _compute_components(self, edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
        """
        Compute connected component labels for an undirected graph.

        Iterates over ALL edges in edge_index. Union-find works correctly with
        duplicates (e.g. (u,v) and (v,u)), so no assumption about column layout.
        """
        parent = np.arange(num_nodes, dtype=np.int64)

        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def union(u, v):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[rv] = ru

        for col in range(edge_index.shape[1]):
            u, v = int(edge_index[0, col]), int(edge_index[1, col])
            if 0 <= u < num_nodes and 0 <= v < num_nodes:
                union(u, v)

        # Compress and remap to contiguous component ids
        roots = np.array([find(i) for i in range(num_nodes)], dtype=np.int64)
        _, comp = np.unique(roots, return_inverse=True)
        return comp

    # ---------------- Topology repair (micro-gaps) ----------------

    def _topology_repair_edges(
        self, edge_index: np.ndarray, num_nodes: int
    ) -> List[Tuple[int, int, str]]:
        """
        Add minimal very-short edges between degree-1 nodes that are nearly
        coincident and voltage-compatible, ONLY when they connect different
        components. Uses union-find to avoid redundant repairs.
        """
        deg = np.bincount(edge_index.reshape(-1), minlength=num_nodes)
        boundary = np.where(deg <= 1)[0]
        if boundary.size == 0:
            return []

        coords = self.structures_processed[["latitude", "longitude", "host_ratedkv"]].copy()
        lat = pd.to_numeric(coords["latitude"], errors="coerce").to_numpy()
        lon = pd.to_numeric(coords["longitude"], errors="coerce").to_numpy()
        kv = pd.to_numeric(coords["host_ratedkv"], errors="coerce").fillna(0).to_numpy()

        comp = self._compute_components(edge_index, num_nodes)
        parent = np.arange(num_nodes, dtype=np.int64)

        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def union(u, v):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[rv] = ru
                return True
            return False

        repairs: List[Tuple[int, int, str]] = []
        max_km = self.TOPOLOGY_REPAIR_MAX_M / 1000.0
        b_nodes = boundary.tolist()
        n_b = len(b_nodes)

        for i in range(n_b):
            u = b_nodes[i]
            for j in range(i + 1, n_b):
                v = b_nodes[j]
                if find(u) == find(v):
                    continue
                if np.isnan(lat[u]) or np.isnan(lat[v]):
                    continue
                d_km = self._haversine_km(lat[u], lon[u], lat[v], lon[v])
                if d_km > max_km:
                    continue
                if abs(kv[u] - kv[v]) > 10.0:
                    continue
                if union(u, v):
                    repairs.append((u, v, "topology_repair"))

        return repairs

    # ---------------- Voltage / region compatibility ----------------

    def _is_substation_like(self, node_idx: int, deg: np.ndarray) -> bool:
        """Heuristic: substation-like if higher degree or special structure type."""
        row = self.structures_processed.iloc[node_idx]
        stype = str(row.get("structure_type", "")).upper()
        pt_flag = str(row.get("pole_tower_flag", "")).upper()
        high_deg = deg[node_idx] >= 4
        looks_sub = any(k in stype for k in ("SUBSTATION", "SWITCH", "BUS"))
        towerish = pt_flag in ("TOWER", "STEEL")
        return looks_sub or (high_deg and towerish)

    def _voltage_compatible(self, vu: float, vv: float, sub_u: bool, sub_v: bool) -> bool:
        """Hard voltage compatibility rules."""
        if np.isnan(vu) or np.isnan(vv):
            return False
        # Same-voltage continuation (within small tolerance)
        if abs(vu - vv) <= 10.0:
            return True
        # Whitelisted transformer-like pairs
        pair = tuple(sorted((round(vu), round(vv))))
        transformer_pairs = {
            (60, 115),
            (115, 230),
            (230, 500),
        }
        if pair in transformer_pairs and (sub_u or sub_v):
            return True
        return False

    # ---------------- Component-level augmentation ----------------

    def _build_augmented_edges(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build an augmented edge set that ensures connectivity with minimal
        inferred edges, following the component-level MST strategy.

        Returns
        -------
        edge_index_aug : (2, E_aug) int64
        edge_features_aug : (E_aug, F+2) float32  (extra flags can be appended)
        edge_is_inferred : (E_aug,) int8
        edge_inferred_kind : (E_aug,) int8 (0=physical, 1=topology_repair, 2=true_tie, 3=fallback_tie)
        """
        if self.edge_index is None or self.edge_features is None:
            raise RuntimeError("edge_index / edge_features must be built before augmentation.")

        num_nodes = len(self.structures_processed)

        # Start with physical edges
        edge_index = self.edge_index.astype(np.int64, copy=True)
        edge_features = self.edge_features.astype(np.float32, copy=True)
        num_edges = edge_index.shape[1]

        edge_is_inferred = np.zeros(num_edges, dtype=np.int8)
        edge_inferred_kind = np.zeros(num_edges, dtype=np.int8)  # 0 = physical

        # Degrees and coordinates
        deg = np.bincount(edge_index.reshape(-1), minlength=num_nodes)
        coords = self.structures_processed[["latitude", "longitude", "host_ratedkv"]].copy()
        lat = pd.to_numeric(coords["latitude"], errors="coerce").to_numpy()
        lon = pd.to_numeric(coords["longitude"], errors="coerce").to_numpy()
        kv = pd.to_numeric(coords["host_ratedkv"], errors="coerce").fillna(0).to_numpy()

        # Region/context from raw structures (for cost penalties)
        etgis = self.structures_processed["etgis_id"]

        def _get_region_col(col: str) -> np.ndarray:
            if self.structures is None or col not in self.structures.columns:
                return np.full(num_nodes, "", dtype=object)
            return (
                self.structures.set_index("etgis_id")[col]
                .reindex(etgis)
                .fillna("")
                .astype(str)
                .values
            )

        div_arr = _get_region_col("division")
        wc_arr = _get_region_col("work_center")
        county_arr = _get_region_col("county")
        tline_arr = _get_region_col("host_tline_nm")

        # ---- 1) Micro topology repair edges (minimal: only connect components) ----
        repair_edges = self._topology_repair_edges(edge_index, num_nodes)
        repair_pairs = [(u, v) for (u, v, kind) in repair_edges]

        if repair_pairs:
            new_edges = []
            for (u, v) in repair_pairs:
                new_edges.append((u, v))
                new_edges.append((v, u))

            new_edges_arr = np.array(new_edges, dtype=np.int64).T
            # Reuse a simple feature vector: zeros with edge_is_inferred flag separate
            fdim = edge_features.shape[1]
            new_feats = np.zeros((new_edges_arr.shape[1], fdim), dtype=np.float32)

            edge_index = np.concatenate([edge_index, new_edges_arr], axis=1)
            edge_features = np.vstack([edge_features, new_feats])
            add_flags = np.ones(new_edges_arr.shape[1], dtype=np.int8)
            add_kinds = np.full(new_edges_arr.shape[1], 1, dtype=np.int8)  # 1 = topology_repair
            edge_is_inferred = np.concatenate([edge_is_inferred, add_flags])
            edge_inferred_kind = np.concatenate([edge_inferred_kind, add_kinds])

        # Recompute degrees after repairs (needed for boundary selection and heuristics)
        deg = np.bincount(edge_index.reshape(-1), minlength=num_nodes)

        # ---- 2) Component-level augmentation ----
        comp = self._compute_components(edge_index, num_nodes)
        n_comp = int(comp.max()) + 1
        if n_comp <= 1:
            return edge_index, edge_features, edge_is_inferred, edge_inferred_kind

        # Boundary candidates: prefer low-degree (degree <= 3); fallback to all nodes if empty
        BOUNDARY_DEGREE_MAX = 3
        boundary_per_comp: Dict[int, List[int]] = {}
        for node_idx, c in enumerate(comp):
            if deg[node_idx] <= BOUNDARY_DEGREE_MAX:
                boundary_per_comp.setdefault(int(c), []).append(node_idx)
        for cid in range(n_comp):
            if cid not in boundary_per_comp or not boundary_per_comp[cid]:
                boundary_per_comp[cid] = np.where(comp == cid)[0].tolist()

        # Precompute component centroids for coarse screening
        cent_lat = np.zeros(n_comp, dtype=np.float64)
        cent_lon = np.zeros(n_comp, dtype=np.float64)
        for cid in range(n_comp):
            idx = np.where(comp == cid)[0]
            if idx.size == 0:
                continue
            cent_lat[cid] = np.nanmean(lat[idx])
            cent_lon[cid] = np.nanmean(lon[idx])

        # Candidate edges between components: keep best per (ci, cj)
        cand_cost: Dict[Tuple[int, int], Tuple[float, int, int]] = {}

        for ci in range(n_comp):
            for cj in range(ci + 1, n_comp):
                # Coarse distance filter on centroids
                d_cent = self._haversine_km(cent_lat[ci], cent_lon[ci], cent_lat[cj], cent_lon[cj])
                if d_cent > self.INTER_COMPONENT_MAX_KM:
                    continue

                bi = boundary_per_comp.get(ci, [])
                bj = boundary_per_comp.get(cj, [])
                if not bi or not bj:
                    continue

                best_local: Tuple[float, int, int] | None = None
                for u in bi:
                    if np.isnan(lat[u]):
                        continue
                    for v in bj:
                        if np.isnan(lat[v]):
                            continue
                        d_km = self._haversine_km(lat[u], lon[u], lat[v], lon[v])
                        # Ignore if unrealistically long
                        if d_km > self.INTER_COMPONENT_MAX_KM:
                            continue

                        sub_u = self._is_substation_like(u, deg)
                        sub_v = self._is_substation_like(v, deg)
                        if not self._voltage_compatible(kv[u], kv[v], sub_u, sub_v):
                            continue

                        # Cost: distance + voltage + type + region + line_name
                        voltage_pen = abs(kv[u] - kv[v])
                        type_pen = 0.0 if (sub_u or sub_v) else 1.0

                        # Region penalty: same division/work_center/county = bonus
                        region_pen = 0.0
                        if div_arr[u] and div_arr[v]:
                            region_pen += 0.0 if div_arr[u] == div_arr[v] else 0.5
                        if wc_arr[u] and wc_arr[v]:
                            region_pen += 0.0 if wc_arr[u] == wc_arr[v] else 0.3
                        if county_arr[u] and county_arr[v]:
                            region_pen += 0.0 if county_arr[u] == county_arr[v] else 0.5

                        # Line name: strong bonus if equal, mild penalty if different
                        line_pen = 0.0
                        tu, tv = str(tline_arr[u]).strip(), str(tline_arr[v]).strip()
                        if tu and tv:
                            if tu == tv:
                                line_pen = -0.5
                            else:
                                line_pen = 0.2

                        # SUBSTATION_RADIUS_M: bonus for within-substation scale
                        sub_radius_km = self.SUBSTATION_RADIUS_M / 1000.0
                        sub_bonus = 0.0
                        if d_km <= sub_radius_km and (sub_u or sub_v):
                            sub_bonus = -0.3

                        cost = (
                            d_km
                            + 0.01 * voltage_pen
                            + type_pen
                            + region_pen
                            + line_pen
                            + sub_bonus
                        )

                        if best_local is None or cost < best_local[0]:
                            best_local = (cost, u, v)

                if best_local is not None:
                    cand_cost[(ci, cj)] = best_local

        if not cand_cost:
            return edge_index, edge_features, edge_is_inferred, edge_inferred_kind

        # ---- 3) MST over component graph ----
        # Build edges between components with weights
        comp_edges: List[Tuple[float, int, int, int, int]] = []
        for (ci, cj), (cost, u, v) in cand_cost.items():
            comp_edges.append((cost, ci, cj, u, v))
        comp_edges.sort(key=lambda x: x[0])

        comp_parent = np.arange(n_comp, dtype=np.int64)

        def comp_find(x):
            while comp_parent[x] != x:
                comp_parent[x] = comp_parent[comp_parent[x]]
                x = comp_parent[x]
            return x

        def comp_union(a, b):
            ra, rb = comp_find(a), comp_find(b)
            if ra != rb:
                comp_parent[rb] = ra
                return True
            return False

        mst_edges: List[Tuple[int, int]] = []
        for cost, ci, cj, u, v in comp_edges:
            if comp_union(ci, cj):
                mst_edges.append((u, v))
                if len(mst_edges) >= n_comp - 1:
                    break

        if mst_edges:
            aug_edges = []
            for (u, v) in mst_edges:
                aug_edges.append((u, v))
                aug_edges.append((v, u))
            aug_arr = np.array(aug_edges, dtype=np.int64).T
            fdim = edge_features.shape[1]
            aug_feats = np.zeros((aug_arr.shape[1], fdim), dtype=np.float32)

            edge_index = np.concatenate([edge_index, aug_arr], axis=1)
            edge_features = np.vstack([edge_features, aug_feats])
            add_flags = np.ones(aug_arr.shape[1], dtype=np.int8)
            add_kinds = np.full(aug_arr.shape[1], 2, dtype=np.int8)  # 2 = true_tie (component-level)
            edge_is_inferred = np.concatenate([edge_is_inferred, add_flags])
            edge_inferred_kind = np.concatenate([edge_inferred_kind, add_kinds])

        # ---- 4) Fallback centroid MST to guarantee a connected augmented graph ----
        comp_after = self._compute_components(edge_index, num_nodes)
        n_comp_after = int(comp_after.max()) + 1
        if n_comp_after > 1:
            comp_nodes = [np.where(comp_after == cid)[0] for cid in range(n_comp_after)]
            rep_nodes = np.zeros(n_comp_after, dtype=np.int64)
            cent_lat = np.zeros(n_comp_after, dtype=np.float64)
            cent_lon = np.zeros(n_comp_after, dtype=np.float64)

            for cid, idx in enumerate(comp_nodes):
                valid_idx = idx[~np.isnan(lat[idx]) & ~np.isnan(lon[idx])]
                if valid_idx.size == 0:
                    valid_idx = idx
                cent_lat[cid] = np.nanmean(lat[valid_idx])
                cent_lon[cid] = np.nanmean(lon[valid_idx])
                if valid_idx.size == 0:
                    rep_nodes[cid] = 0
                else:
                    d = np.array([self._haversine_km(lat[i], lon[i], cent_lat[cid], cent_lon[cid]) for i in valid_idx])
                    rep_nodes[cid] = int(valid_idx[int(np.argmin(d))])

            selected = np.zeros(n_comp_after, dtype=bool)
            selected[0] = True
            min_dist = np.full(n_comp_after, np.inf, dtype=np.float64)
            parent = np.full(n_comp_after, -1, dtype=np.int64)

            for j in range(1, n_comp_after):
                min_dist[j] = self._haversine_km(cent_lat[0], cent_lon[0], cent_lat[j], cent_lon[j])
                parent[j] = 0

            fallback_pairs: List[Tuple[int, int]] = []
            for _ in range(n_comp_after - 1):
                candidates = np.where(~selected)[0]
                if candidates.size == 0:
                    break
                next_idx = int(candidates[np.argmin(min_dist[candidates])])
                selected[next_idx] = True
                fallback_pairs.append((int(rep_nodes[parent[next_idx]]), int(rep_nodes[next_idx])))

                for j in np.where(~selected)[0]:
                    d = self._haversine_km(cent_lat[next_idx], cent_lon[next_idx], cent_lat[j], cent_lon[j])
                    if d < min_dist[j]:
                        min_dist[j] = d
                        parent[j] = next_idx

            if fallback_pairs:
                fallback_edges = []
                for (u, v) in fallback_pairs:
                    fallback_edges.append((u, v))
                    fallback_edges.append((v, u))
                fallback_arr = np.array(fallback_edges, dtype=np.int64).T
                fdim = edge_features.shape[1]
                fallback_feats = np.zeros((fallback_arr.shape[1], fdim), dtype=np.float32)

                edge_index = np.concatenate([edge_index, fallback_arr], axis=1)
                edge_features = np.vstack([edge_features, fallback_feats])
                add_flags = np.ones(fallback_arr.shape[1], dtype=np.int8)
                add_kinds = np.full(fallback_arr.shape[1], 3, dtype=np.int8)
                edge_is_inferred = np.concatenate([edge_is_inferred, add_flags])
                edge_inferred_kind = np.concatenate([edge_inferred_kind, add_kinds])

        return edge_index, edge_features, edge_is_inferred, edge_inferred_kind

    def _write_connectivity_artifacts(
        self,
        output_dir: str | Path,
        edge_index: np.ndarray,
        edge_features: np.ndarray,
        num_graphs: int,
    ) -> dict:
        """Persist connectivity-augmented shared edge artifacts and return a summary."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.edge_index = edge_index
        self.edge_features = edge_features
        num_nodes = len(self.structures_processed)
        original_components = int(self._compute_components(edge_index, num_nodes).max()) + 1
        edge_index_aug, edge_features_aug, edge_is_inf, edge_kind = self._build_augmented_edges()

        final_comp = self._compute_components(edge_index_aug, num_nodes)
        n_components = int(final_comp.max()) + 1
        inferred_edges = int(edge_is_inf.sum())
        topology_repair_edges = int((edge_kind == 1).sum())
        true_tie_edges = int((edge_kind == 2).sum())
        fallback_tie_edges = int((edge_kind == 3).sum())
        print(
            f"[V2] Connectivity augmentation complete: "
            f"{edge_index.shape[1]} -> {edge_index_aug.shape[1]} edges "
            f"({inferred_edges} inferred). "
            f"Components {original_components} -> {n_components}"
        )

        np.save(output_dir / "edge_index_augmented.npy", edge_index_aug)
        np.save(output_dir / "edge_features_augmented.npy", edge_features_aug)
        np.save(output_dir / "edge_is_inferred.npy", edge_is_inf)
        np.save(output_dir / "edge_inferred_kind.npy", edge_kind)

        aug_meta = {
            "num_nodes": len(self.structures_processed),
            "num_edges_physical": int(edge_index.shape[1]),
            "num_edges_augmented": int(edge_index_aug.shape[1]),
            "num_graphs": num_graphs,
            "original_component_count": original_components,
            "final_component_count": n_components,
            "inferred_edges_added": inferred_edges,
            "topology_repair_edges": topology_repair_edges,
            "true_tie_edges": true_tie_edges,
            "fallback_tie_edges": fallback_tie_edges,
        }
        with open(output_dir / "metadata_connectivity_v2.pkl", "wb") as f:
            pickle.dump(aug_meta, f)

        return aug_meta

    def prepare_shared_assets(self, shared_dir: str | Path) -> dict:
        """
        Build and persist only the shared graph artifacts needed by sharded jobs.

        This prepares the physical and connectivity-augmented edge templates once,
        plus a compact JSON manifest describing the valid event universe that will
        later be partitioned into shards.
        """
        shared_dir = Path(shared_dir)
        shared_dir.mkdir(parents=True, exist_ok=True)

        print(f"[V3][PREP] preparing shared assets in {shared_dir}")
        self.load_data()
        self.preprocess_structures()
        self.aggregate_insulator_features()
        self.process_span_features()
        self.build_edge_index_and_features()
        self.prepare_node_features()
        self.process_failure_events()
        runtime_state_path = self.save_shared_runtime_state(shared_dir)
        temporal_cache = self.save_temporal_feature_cache(shared_dir)

        np.save(shared_dir / "edge_index_shared.npy", self.edge_index)
        np.save(shared_dir / "edge_features_shared.npy", self.edge_features)
        np.save(shared_dir / "node_features_baseline.npy", self.node_features)

        with open(shared_dir / "edge_features_schema.json", "w", encoding="utf-8") as f:
            json.dump({"columns": self.edge_feature_names}, f, indent=2)

        connectivity = self._write_connectivity_artifacts(
            output_dir=shared_dir,
            edge_index=self.edge_index,
            edge_features=self.edge_features,
            num_graphs=0,
        )

        valid_events = self.failures_processed
        shared_manifest = {
            "shared_dir": str(shared_dir),
            "data_dir": str(self.data_dir),
            "data_processing_root": str(self.data_processing_root),
            "feature_root": str(self.feature_root),
            "num_nodes": int(len(self.structures_processed)),
            "num_edges_physical": int(self.edge_index.shape[1]),
            "num_edge_features": int(self.edge_features.shape[1]),
            "num_baseline_node_features": int(self.node_features.shape[1]),
            "num_valid_events": int(len(valid_events)),
            "valid_event_start": str(valid_events["__ts"].min()) if len(valid_events) else None,
            "valid_event_end": str(valid_events["__ts"].max()) if len(valid_events) else None,
            "runtime_state_path": str(runtime_state_path),
            "temporal_cache": temporal_cache,
            "coverage_summary": {
                "weather_root": self.coverage_summary.get("weather_root") if self.coverage_summary else None,
                "nldas_root": self.coverage_summary.get("nldas_root") if self.coverage_summary else None,
                "valid_start": str(self.coverage_summary.get("valid_start")) if self.coverage_summary else None,
                "valid_end": str(self.coverage_summary.get("valid_end")) if self.coverage_summary else None,
            },
            "event_filter_summary": getattr(self, "event_filter_summary", {}),
            "connectivity_summary": connectivity,
        }
        with open(shared_dir / "shared_manifest.json", "w", encoding="utf-8") as f:
            json.dump(shared_manifest, f, indent=2)

        return shared_manifest

    # ---------------- Public entrypoint ----------------

    def build_all_with_connectivity(self) -> int:
        """
        Run the standard v1 pipeline, then build and persist augmented edges
        that make the graph connected (if possible) without touching the
        original physical edge files.
        """
        num_graphs = self.build_all()

        # Load physical shared edges
        edge_index = np.load(self.output_dir / "edge_index_shared.npy")
        edge_features = np.load(self.output_dir / "edge_features_shared.npy")
        # Restore structures_processed for coordinates / voltages
        if getattr(self, "structures_processed", None) is None:
            # Minimal reload if not already in memory
            self.load_data()
            self.preprocess_structures()
            self.aggregate_insulator_features()

        self._write_connectivity_artifacts(
            output_dir=self.output_dir,
            edge_index=edge_index,
            edge_features=edge_features,
            num_graphs=num_graphs,
        )

        return num_graphs


def main():
    raise SystemExit(
        "PGEGraphBuilderV2 is retained as internal support code for the public release "
        "and is not intended to be run directly."
    )


if __name__ == "__main__":
    main()

