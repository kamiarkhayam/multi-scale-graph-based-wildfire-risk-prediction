"""Generate the study-system map used in the paper."""

from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import pandas as pd
from shapely.geometry import LineString
import contextily as cx

from repo_paths import analysis_root, artifact_dir, data_dir


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = data_dir()
MAP_DIR = Path(os.environ.get("PGE_PUBLIC_MAP_ROOT", artifact_dir("map_data")))
OUT_DIR = analysis_root() / "publication_maps"


SPAN_COLORS = {
    "60-70 kV": "#7A3EB1",
    "115 kV": "#3D8B5C",
    "230 kV": "#232323",
    "500 kV": "#2FA7D8",
    "Other": "#8A8A8A",
}

NODE_COLORS = {
    "Wood Pole": "#111111",
    "Concrete Pole": "#E32222",
    "Steel Support": "#106C7A",
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, gpd.GeoDataFrame]:
    nodes = pd.read_csv(DATA_DIR / "clean_structure.csv", low_memory=False)
    spans = pd.read_csv(DATA_DIR / "clean_span.csv", low_memory=False)
    ca_tracts = gpd.read_file(MAP_DIR / "tl_2023_06_tract.shp")
    return nodes, spans, ca_tracts


def classify_nodes(nodes: pd.DataFrame) -> pd.DataFrame:
    nodes = nodes.copy()
    structure_type = nodes.get("structure_type", pd.Series("", index=nodes.index)).fillna("").astype(str)
    material_flag = nodes.get("material_flag", pd.Series("", index=nodes.index)).fillna("").astype(str).str.upper()

    node_class = np.where(
        structure_type.str.contains("Concrete Pole", case=False, na=False),
        "Concrete Pole",
        np.where(material_flag.eq("WOOD"), "Wood Pole", np.where(material_flag.eq("STEEL"), "Steel Support", "Other")),
    )
    nodes["node_class"] = node_class
    return nodes


def classify_spans(spans: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    nodes_lookup = nodes[["etgis_id", "host_ratedkv"]].copy()
    nodes_lookup["host_ratedkv"] = pd.to_numeric(nodes_lookup["host_ratedkv"], errors="coerce")

    spans = spans.copy()
    spans = spans.merge(
        nodes_lookup.rename(columns={"etgis_id": "from_structure_etgisid", "host_ratedkv": "from_kv"}),
        on="from_structure_etgisid",
        how="left",
    )
    spans = spans.merge(
        nodes_lookup.rename(columns={"etgis_id": "to_structure_etgisid", "host_ratedkv": "to_kv"}),
        on="to_structure_etgisid",
        how="left",
    )
    spans["kv"] = spans["from_kv"].fillna(spans["to_kv"])

    kv = pd.to_numeric(spans["kv"], errors="coerce")
    spans["span_class"] = np.select(
        [
            kv.isin([60, 70]),
            kv.eq(115),
            kv.eq(230),
            kv.eq(500),
        ],
        [
            "60-70 kV",
            "115 kV",
            "230 kV",
            "500 kV",
        ],
        default="Other",
    )
    return spans


def build_geometries(nodes: pd.DataFrame, spans: pd.DataFrame) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    g_nodes = gpd.GeoDataFrame(
        nodes,
        geometry=gpd.points_from_xy(
            pd.to_numeric(nodes["longitude"], errors="coerce"),
            pd.to_numeric(nodes["latitude"], errors="coerce"),
        ),
        crs="EPSG:4326",
    ).dropna(subset=["geometry"])

    valid = spans[
        [
            "from_longitude",
            "from_latitude",
            "to_longitude",
            "to_latitude",
        ]
    ].apply(pd.to_numeric, errors="coerce")
    mask = valid.notna().all(axis=1)
    spans_valid = spans.loc[mask].copy()
    coords = valid.loc[mask]
    spans_valid["geometry"] = [
        LineString([(x1, y1), (x2, y2)])
        for x1, y1, x2, y2 in zip(
            coords["from_longitude"],
            coords["from_latitude"],
            coords["to_longitude"],
            coords["to_latitude"],
        )
    ]
    g_spans = gpd.GeoDataFrame(spans_valid, geometry="geometry", crs="EPSG:4326")

    return g_nodes.to_crs(epsg=3857), g_spans.to_crs(epsg=3857)


def add_north_arrow(ax: plt.Axes) -> None:
    cx0, cy0 = 0.10, 0.855
    scale_x = 0.16
    scale_y = 0.105
    pts = np.array(
        [
            [0.0, 1.0],
            [-0.18, 0.18],
            [-0.06, 0.34],
            [0.0, 0.24],
            [0.06, 0.34],
            [0.18, 0.18],
        ]
    )
    pts[:, 0] = cx0 + pts[:, 0] * scale_x
    pts[:, 1] = cy0 + pts[:, 1] * scale_y
    ax.add_patch(
        Polygon(
            pts,
            closed=True,
            facecolor="black",
            edgecolor="black",
            transform=ax.transAxes,
            zorder=20,
        )
    )
    ax.text(
        cx0,
        cy0 + 1.08 * scale_y,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=18,
        color="black",
        zorder=21,
    )


def add_scale_bar(ax: plt.Axes, miles_segments: list[int] | None = None) -> None:
    if miles_segments is None:
        miles_segments = [25, 25, 50, 50]

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    width = x1 - x0
    height = y1 - y0

    meter_per_mile = 1609.344
    seg_meters = [m * meter_per_mile for m in miles_segments]
    total = sum(seg_meters)

    start_x = x0 + 0.040 * width
    start_y = y0 + 0.050 * height
    bar_h = 0.010 * height

    colors = ["black", "white", "black", "white"]
    max_right = x1 - 0.035 * width
    if start_x + total > max_right:
        start_x = max_right - total

    cur_x = start_x
    for seg, color in zip(seg_meters, colors):
        ax.add_patch(
            Rectangle(
                (cur_x, start_y),
                seg,
                bar_h,
                facecolor=color,
                edgecolor="black",
                linewidth=1.6,
                zorder=20,
            )
        )
        cur_x += seg

    ticks_miles = [0, 25, 50, 100, 150]
    for tick in ticks_miles:
        tick_x = start_x + tick * meter_per_mile
        ax.text(
            tick_x,
            start_y + bar_h + 0.012 * height,
            f"{tick}",
            ha="center",
            va="bottom",
            fontsize=14,
            zorder=21,
        )

    ax.text(
        start_x + total + 0.008 * width,
        start_y + bar_h / 2,
        "Miles",
        ha="left",
        va="center",
        fontsize=16,
        zorder=21,
    )


def add_inset(ax: plt.Axes, ca_outline: gpd.GeoDataFrame, main_bounds_3857: tuple[float, float, float, float]) -> None:
    ax_inset = ax.inset_axes([0.665, 0.745, 0.33, 0.275], transform=ax.transAxes)

    ca_outline_3857 = ca_outline.to_crs(epsg=3857)
    x0, y0, x1, y1 = ca_outline_3857.total_bounds
    dx = x1 - x0
    dy = y1 - y0
    inset_xlim = (x0 - 0.95 * dx, x1 + 1.05 * dx)
    inset_ylim = (y0 - 0.45 * dy, y1 + 0.55 * dy)
    ax_inset.set_xlim(*inset_xlim)
    ax_inset.set_ylim(*inset_ylim)

    try:
        cx.add_basemap(ax_inset, source=cx.providers.CartoDB.PositronNoLabels, attribution=False, zoom=4)
    except Exception:
        ax_inset.set_facecolor("#e5e5e5")

    ca_outline_3857.plot(ax=ax_inset, facecolor="none", edgecolor="#555555", linewidth=1.0, zorder=5)
    bx0, by0, bx1, by1 = main_bounds_3857
    ax_inset.add_patch(
        Rectangle(
            (bx0, by0),
            bx1 - bx0,
            by1 - by0,
            fill=False,
            edgecolor="black",
            linewidth=2.0,
            zorder=6,
        )
    )

    label_specs = [
        (-13385000, 4545000, "California"),
        (-12905000, 4665000, "Nevada"),
    ]
    for lx, ly, txt in label_specs:
        ax_inset.text(
            lx,
            ly,
            txt,
            fontsize=10.8,
            color="#666666",
            ha="center",
            va="center",
            zorder=7,
        )

    ax_inset.set_xticks([])
    ax_inset.set_yticks([])
    for spine in ax_inset.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(1.8)


def add_custom_legend(ax: plt.Axes) -> None:
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NODE_COLORS["Wood Pole"], markersize=7, label="Wood Pole"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NODE_COLORS["Concrete Pole"], markersize=7, label="Concrete Pole"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NODE_COLORS["Steel Support"], markersize=7, label="Steel Support"),
        Line2D([0], [0], color=SPAN_COLORS["60-70 kV"], linewidth=2.0, label="60-70 kV Line"),
        Line2D([0], [0], color=SPAN_COLORS["115 kV"], linewidth=2.0, label="115 kV Line"),
        Line2D([0], [0], color=SPAN_COLORS["230 kV"], linewidth=2.0, label="230 kV Line"),
        Line2D([0], [0], color=SPAN_COLORS["500 kV"], linewidth=2.0, label="500 kV Line"),
    ]
    leg = ax.legend(
        handles=handles,
        title="Legend",
        loc="lower left",
        bbox_to_anchor=(0.012, 0.115),
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="black",
        facecolor="white",
        borderpad=0.55,
        labelspacing=0.55,
        handlelength=1.2,
        handletextpad=0.6,
        fontsize=13,
        title_fontsize=21,
    )
    leg.get_frame().set_linewidth(1.8)
    leg.set_zorder(30)


def plot_system_map(output_png: Path, output_pdf: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Serif"

    nodes, spans, ca_tracts = load_data()
    nodes = classify_nodes(nodes)
    spans = classify_spans(spans, nodes)
    g_nodes, g_spans = build_geometries(nodes, spans)
    ca_outline = ca_tracts.dissolve()

    fig = plt.figure(figsize=(16.0, 11.7), dpi=300)
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])

    x0, y0, x1, y1 = g_nodes.total_bounds
    dx = x1 - x0
    dy = y1 - y0
    xpad_left = 0.055 * dx
    xpad_right = 0.105 * dx
    ypad_bottom = 0.075 * dy
    ypad_top = 0.085 * dy
    ax.set_xlim(x0 - xpad_left, x1 + xpad_right)
    ax.set_ylim(y0 - ypad_bottom, y1 + ypad_top)

    try:
        cx.add_basemap(ax, source=cx.providers.CartoDB.VoyagerNoLabels, attribution=False, zoom=7)
    except Exception:
        ax.set_facecolor("#b8dff5")

    # Subtle California outline beneath the network for cleaner geographic context.
    ca_outline_3857 = ca_outline.to_crs(epsg=3857)
    ca_outline_3857.plot(ax=ax, facecolor="none", edgecolor="#7a7a7a", linewidth=0.8, zorder=3, alpha=0.7)

    if not g_spans.empty:
        g_spans.plot(
            ax=ax,
            color="white",
            linewidth=1.45,
            alpha=0.92,
            zorder=4,
        )

    span_order = ["60-70 kV", "115 kV", "230 kV", "500 kV", "Other"]
    span_widths = {"60-70 kV": 0.62, "115 kV": 0.82, "230 kV": 1.12, "500 kV": 1.32, "Other": 0.20}
    for cls in span_order:
        subset = g_spans[g_spans["span_class"] == cls]
        if subset.empty:
            continue
        subset.plot(
            ax=ax,
            color=SPAN_COLORS[cls],
            linewidth=span_widths[cls],
            alpha=0.94 if cls != "Other" else 0.18,
            zorder=5 if cls != "Other" else 4,
        )

    node_specs = [
        ("Steel Support", 0.80, 0.22, 6),
        ("Wood Pole", 0.95, 0.28, 7),
        ("Concrete Pole", 13.0, 1.0, 8),
    ]
    for cls, size, alpha, zorder in node_specs:
        subset = g_nodes[g_nodes["node_class"] == cls]
        if subset.empty:
            continue
        subset.plot(
            ax=ax,
            markersize=size,
            color=NODE_COLORS[cls],
            alpha=alpha,
            edgecolor="white" if cls == "Concrete Pole" else "none",
            linewidth=0.35 if cls == "Concrete Pole" else 0.0,
            zorder=zorder,
        )

    add_custom_legend(ax)
    add_north_arrow(ax)
    add_scale_bar(ax)
    add_inset(
        ax,
        ca_outline,
        (x0 - xpad_left, y0 - ypad_bottom, x1 + xpad_right, y1 + ypad_top),
    )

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
    print(f"Saved map to {output_png}")
    print(f"Saved map to {output_pdf}")


def main() -> None:
    output_png = OUT_DIR / "pge_system_publication_map_v2.png"
    output_pdf = OUT_DIR / "pge_system_publication_map_v2.pdf"
    plot_system_map(output_png, output_pdf)


if __name__ == "__main__":
    main()
