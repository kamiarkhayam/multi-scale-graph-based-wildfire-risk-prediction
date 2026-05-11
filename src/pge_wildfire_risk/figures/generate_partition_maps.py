"""Generate the regional partition maps used in the paper."""

from __future__ import annotations

import colorsys
import os
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import contextily as cx

from generate_system_map import (
    add_inset,
    add_north_arrow,
    add_scale_bar,
    build_geometries,
    load_data,
)
from repo_paths import analysis_root, artifact_dir


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = analysis_root() / "publication_maps"
COARSE_ROOT = Path(os.environ.get("PGE_PUBLIC_COARSE_ROOT", artifact_dir("coarse_datasets")))

K_TO_DIR = {
    10: COARSE_ROOT / "coarse_line_etl_k010",
    50: COARSE_ROOT / "coarse_line_etl_k050",
    150: COARSE_ROOT / "coarse_line_etl_k150",
}


def _circular_distance(a: float, b: float) -> float:
    diff = abs(a - b) % 1.0
    return min(diff, 1.0 - diff)


def make_partition_color_map(
    g_nodes: gpd.GeoDataFrame,
    g_spans: gpd.GeoDataFrame,
    k: int,
) -> dict[int, tuple[float, float, float]]:
    partition_ids = sorted(int(pid) for pid in g_nodes["partition_id"].dropna().unique())
    n = max(len(partition_ids), 1)
    rng = np.random.default_rng(13 + k)

    adjacency: dict[int, set[int]] = defaultdict(set)
    if {"from_part", "to_part"}.issubset(g_spans.columns):
        span_pairs = g_spans[["from_part", "to_part"]].dropna()
        for row in span_pairs.itertuples(index=False):
            left = int(row.from_part)
            right = int(row.to_part)
            if left < 0 or right < 0 or left == right:
                continue
            adjacency[left].add(right)
            adjacency[right].add(left)

    centroids = (
        g_nodes.groupby("partition_id")
        .agg(cx=("geometry", lambda geom: geom.x.mean()), cy=("geometry", lambda geom: geom.y.mean()))
        .reset_index()
    )
    centroid_map = {
        int(row.partition_id): (float(row.cx), float(row.cy))
        for row in centroids.itertuples(index=False)
    }

    ordering = sorted(
        partition_ids,
        key=lambda pid: (
            -len(adjacency.get(pid, set())),
            -centroid_map.get(pid, (0.0, 0.0))[1],
            centroid_map.get(pid, (0.0, 0.0))[0],
        ),
    )

    candidate_hues = list(np.linspace(0.0, 1.0, n, endpoint=False))
    rng.shuffle(candidate_hues)
    assigned_hues: dict[int, float] = {}

    for idx, pid in enumerate(ordering):
        if idx == 0:
            assigned_hues[pid] = candidate_hues.pop(0)
            continue

        neighbor_hues = [assigned_hues[nbr] for nbr in adjacency.get(pid, set()) if nbr in assigned_hues]
        if not neighbor_hues:
            assigned_hues[pid] = candidate_hues.pop(0)
            continue

        best_pos = 0
        best_score = (-1.0, -1.0)
        for pos, hue in enumerate(candidate_hues):
            min_neighbor_dist = min(_circular_distance(hue, nbr_hue) for nbr_hue in neighbor_hues)
            mean_neighbor_dist = float(np.mean([_circular_distance(hue, nbr_hue) for nbr_hue in neighbor_hues]))
            score = (min_neighbor_dist, mean_neighbor_dist)
            if score > best_score:
                best_score = score
                best_pos = pos
        assigned_hues[pid] = candidate_hues.pop(best_pos)

    lightness = 0.53 if k >= 150 else 0.55
    saturation = 0.79 if k >= 150 else 0.76
    colors: dict[int, tuple[float, float, float]] = {}
    for pid, hue in assigned_hues.items():
        colors[pid] = colorsys.hls_to_rgb(hue, lightness, saturation)
    return colors


def load_partition_nodes(k: int, nodes: pd.DataFrame) -> pd.DataFrame:
    part_path = K_TO_DIR[k] / "node_to_part.npy"
    if not part_path.exists():
        raise FileNotFoundError(f"Missing partition file for K={k}: {part_path}")
    node_to_part = np.load(part_path)
    if len(node_to_part) != len(nodes):
        raise RuntimeError(
            f"Partition length mismatch for K={k}: {len(node_to_part)} partition ids vs {len(nodes)} nodes"
        )

    out = nodes.copy()
    out["node_id"] = np.arange(len(out), dtype=np.int64)
    out["partition_id"] = node_to_part.astype(np.int64)
    return out


def attach_partition_to_spans(spans: pd.DataFrame, nodes_with_parts: pd.DataFrame) -> pd.DataFrame:
    part_lookup = nodes_with_parts[["etgis_id", "partition_id"]].copy()
    part_lookup["etgis_id"] = part_lookup["etgis_id"].astype(str)

    spans = spans.copy()
    spans["from_structure_etgisid"] = spans["from_structure_etgisid"].astype(str)
    spans["to_structure_etgisid"] = spans["to_structure_etgisid"].astype(str)
    spans = spans.merge(
        part_lookup.rename(columns={"etgis_id": "from_structure_etgisid", "partition_id": "from_part"}),
        on="from_structure_etgisid",
        how="left",
    )
    spans = spans.merge(
        part_lookup.rename(columns={"etgis_id": "to_structure_etgisid", "partition_id": "to_part"}),
        on="to_structure_etgisid",
        how="left",
    )
    spans["span_partition"] = np.where(
        spans["from_part"].notna() & spans["to_part"].notna() & (spans["from_part"] == spans["to_part"]),
        spans["from_part"],
        -1,
    ).astype(int)
    return spans


def _plot_partition_network(
    ax: plt.Axes,
    g_nodes: gpd.GeoDataFrame,
    g_spans: gpd.GeoDataFrame,
    k: int,
) -> None:
    color_map = make_partition_color_map(g_nodes, g_spans, k)

    if not g_spans.empty:
        g_spans.plot(
            ax=ax,
            color="white",
            linewidth=1.55,
            alpha=0.95,
            zorder=4,
        )
        g_spans.plot(
            ax=ax,
            color="#878787",
            linewidth=0.42 if k >= 150 else 0.48,
            alpha=0.32 if k >= 150 else 0.28,
            zorder=5,
        )

    colored_spans = g_spans[g_spans["span_partition"] >= 0]
    width = {10: 1.16, 50: 0.92, 150: 0.62}[k]
    node_size = {10: 3.2, 50: 2.4, 150: 1.4}[k]
    node_alpha = {10: 0.84, 50: 0.76, 150: 0.62}[k]

    for part_id in range(k):
        segs = colored_spans[colored_spans["span_partition"] == part_id]
        if not segs.empty:
            segs.plot(
                ax=ax,
                color=color_map[part_id],
                linewidth=width,
                alpha=0.90 if k < 150 else 0.82,
                zorder=6,
            )

    for part_id in range(k):
        pts = g_nodes[g_nodes["partition_id"] == part_id]
        if not pts.empty:
            pts.plot(
                ax=ax,
                color=color_map[part_id],
                markersize=node_size,
                alpha=node_alpha,
                edgecolor="none",
                zorder=7,
            )

    centroid_frame = (
        g_nodes.groupby("partition_id")
        .agg(cx=("geometry", lambda geom: geom.x.mean()), cy=("geometry", lambda geom: geom.y.mean()))
        .reset_index()
    )
    centroid_size = {10: 30, 50: 18, 150: 8}[k]
    for row in centroid_frame.itertuples(index=False):
        part_id = int(row.partition_id)
        ax.scatter(
            row.cx,
            row.cy,
            s=centroid_size,
            c=[color_map[part_id]],
            edgecolors="white",
            linewidths=0.35,
            alpha=0.95,
            zorder=8,
        )


def _common_extent(g_nodes: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = g_nodes.total_bounds
    dx = x1 - x0
    dy = y1 - y0
    xpad_left = 0.055 * dx
    xpad_right = 0.105 * dx
    ypad_bottom = 0.075 * dy
    ypad_top = 0.085 * dy
    return x0 - xpad_left, y0 - ypad_bottom, x1 + xpad_right, y1 + ypad_top


def plot_single_partition_map(
    k: int,
    nodes: pd.DataFrame,
    spans: pd.DataFrame,
    ca_tracts: gpd.GeoDataFrame,
    output_png: Path,
    output_pdf: Path,
) -> None:
    plt.rcParams["font.family"] = "DejaVu Serif"

    nodes_part = load_partition_nodes(k, nodes)
    spans_part = attach_partition_to_spans(spans, nodes_part)
    g_nodes, g_spans = build_geometries(nodes_part, spans_part)
    ca_outline = ca_tracts.dissolve()

    fig = plt.figure(figsize=(16.0, 11.7), dpi=300)
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
    bounds = _common_extent(g_nodes)
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])

    try:
        cx.add_basemap(ax, source=cx.providers.CartoDB.VoyagerNoLabels, attribution=False, zoom=7)
    except Exception:
        ax.set_facecolor("#b8dff5")

    ca_outline_3857 = ca_outline.to_crs(epsg=3857)
    ca_outline_3857.plot(ax=ax, facecolor="none", edgecolor="#7a7a7a", linewidth=0.8, zorder=3, alpha=0.7)
    _plot_partition_network(ax, g_nodes, g_spans, k)

    add_north_arrow(ax)
    add_scale_bar(ax)
    add_inset(ax, ca_outline, bounds)
    ax.text(
        0.988,
        0.012,
        "Basemap: CARTO Voyager (no labels); inset: CARTO Positron",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#555555",
        zorder=25,
    )

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(2.0)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(output_pdf, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_partition_triptych(
    ks: list[int],
    nodes: pd.DataFrame,
    spans: pd.DataFrame,
    ca_tracts: gpd.GeoDataFrame,
    output_png: Path,
    output_pdf: Path,
) -> None:
    plt.rcParams["font.family"] = "DejaVu Serif"
    ca_outline = ca_tracts.dissolve()

    prepared: dict[int, tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]] = {}
    bounds_ref: tuple[float, float, float, float] | None = None
    for k in ks:
        nodes_part = load_partition_nodes(k, nodes)
        spans_part = attach_partition_to_spans(spans, nodes_part)
        g_nodes, g_spans = build_geometries(nodes_part, spans_part)
        prepared[k] = (g_nodes, g_spans)
        if bounds_ref is None:
            bounds_ref = _common_extent(g_nodes)

    if bounds_ref is None:
        raise RuntimeError("No partition maps prepared.")

    fig, axes = plt.subplots(1, len(ks), figsize=(18.0, 6.6), dpi=300)
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])

    ca_outline_3857 = ca_outline.to_crs(epsg=3857)

    for ax, k in zip(axes, ks):
        g_nodes, g_spans = prepared[k]
        ax.set_xlim(bounds_ref[0], bounds_ref[2])
        ax.set_ylim(bounds_ref[1], bounds_ref[3])
        try:
            cx.add_basemap(ax, source=cx.providers.CartoDB.VoyagerNoLabels, attribution=False, zoom=7)
        except Exception:
            ax.set_facecolor("#b8dff5")

        ca_outline_3857.plot(ax=ax, facecolor="none", edgecolor="#7a7a7a", linewidth=0.7, zorder=3, alpha=0.65)
        _plot_partition_network(ax, g_nodes, g_spans, k)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("black")
            spine.set_linewidth(1.8)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(output_pdf, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nodes, spans, ca_tracts = load_data()

    for k in (10, 50, 150):
        plot_single_partition_map(
            k,
            nodes,
            spans,
            ca_tracts,
            OUT_DIR / f"pge_partition_map_k{k:03d}_v4.png",
            OUT_DIR / f"pge_partition_map_k{k:03d}_v4.pdf",
        )

    plot_partition_triptych(
        [10, 50, 150],
        nodes,
        spans,
        ca_tracts,
        OUT_DIR / "pge_partition_triptych_k010_k050_k150_v4.png",
        OUT_DIR / "pge_partition_triptych_k010_k050_k150_v4.pdf",
    )


if __name__ == "__main__":
    main()
