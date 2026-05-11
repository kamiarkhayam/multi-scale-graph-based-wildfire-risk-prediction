"""Generate the mapped failure and ignition event figures used in the paper."""

from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from generate_system_map import add_inset, add_north_arrow, add_scale_bar, build_geometries
from repo_paths import analysis_root, artifact_dir, data_dir


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = data_dir()
MAP_DIR = Path(os.environ.get("PGE_PUBLIC_MAP_ROOT", artifact_dir("map_data")))
OUT_DIR = analysis_root() / "publication_maps"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, gpd.GeoDataFrame]:
    nodes = pd.read_csv(DATA_DIR / "clean_structure.csv", low_memory=False)
    spans = pd.read_csv(DATA_DIR / "clean_span.csv", low_memory=False)
    events = pd.read_csv(DATA_DIR / "Tx_ignitions_outage_clean.csv", low_memory=False)
    ca_tracts = gpd.read_file(MAP_DIR / "tl_2023_06_tract.shp")
    return nodes, spans, events, ca_tracts


def map_events_to_structures(nodes: pd.DataFrame, events: pd.DataFrame, flag_col: str) -> pd.DataFrame:
    etl_lookup: dict[str, str] = {}
    struct_lookup: dict[str, str] = {}
    for _, row in nodes[["etgis_id", "sap_func_loc_no", "structure_no"]].dropna(subset=["etgis_id"]).iterrows():
        etgis = str(row["etgis_id"])
        etl = str(row.get("sap_func_loc_no", "")).strip()
        struct_no = str(row.get("structure_no", "")).strip()
        if etl and etl != "nan":
            etl_lookup.setdefault(etl, etgis)
        if struct_no and struct_no != "nan":
            struct_lookup.setdefault(struct_no, etgis)

    def map_row(row: pd.Series) -> str | None:
        etl = str(row.get("ETL_no_allFailure", "")).strip()
        struct_no = str(row.get("struture_no_allFailure", "")).strip()
        if etl in etl_lookup:
            return etl_lookup[etl]
        if struct_no in struct_lookup:
            return struct_lookup[struct_no]
        return None

    use = events.copy()
    use["event_flag"] = pd.to_numeric(use[flag_col], errors="coerce").fillna(0)
    use = use[use["event_flag"] > 0].copy()
    use["etgis_id"] = use.apply(map_row, axis=1)
    use = use[use["etgis_id"].notna()].copy()

    counts = (
        use["etgis_id"]
        .value_counts()
        .rename("event_count")
        .reset_index()
        .rename(columns={"index": "etgis_id"})
    )
    return counts


def scale_bubbles(counts: pd.Series, min_size: float, max_size: float) -> np.ndarray:
    vals = counts.to_numpy(dtype=float)
    roots = np.sqrt(vals)
    lo = np.min(roots)
    hi = np.quantile(roots, 0.98)
    hi = max(hi, lo + 1e-6)
    clipped = np.clip(roots, lo, hi)
    scaled = min_size + (clipped - lo) / (hi - lo) * (max_size - min_size)
    return scaled


def add_bubble_legend(ax: plt.Axes, title: str, sizes: list[int], color: str) -> None:
    size_handles = []
    for count in sizes:
        ms = np.sqrt(18 + count * 8.0)
        size_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="white",
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.8,
                alpha=0.85,
                markersize=ms,
                linewidth=0,
                label=f"{count}",
            )
        )

    handles = [
        Line2D([0], [0], color="#5F5F5F", linewidth=1.0, alpha=0.45, label="PG&E network"),
        *size_handles,
    ]

    leg = ax.legend(
        handles=handles,
        title=title,
        loc="lower left",
        bbox_to_anchor=(0.012, 0.115),
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="black",
        facecolor="white",
        borderpad=0.6,
        labelspacing=0.75,
        handlelength=1.3,
        handletextpad=0.7,
        fontsize=13,
        title_fontsize=21,
    )
    leg.get_frame().set_linewidth(1.8)
    leg.set_zorder(30)


def plot_bubble_map(
    g_nodes: gpd.GeoDataFrame,
    g_spans: gpd.GeoDataFrame,
    ca_outline: gpd.GeoDataFrame,
    counts: pd.DataFrame,
    bubble_color: str,
    legend_title: str,
    legend_sizes: list[int],
    output_png: Path,
    output_pdf: Path,
) -> None:
    plt.rcParams["font.family"] = "DejaVu Serif"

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
        import contextily as cx

        cx.add_basemap(ax, source=cx.providers.CartoDB.VoyagerNoLabels, attribution=False, zoom=7)
    except Exception:
        ax.set_facecolor("#d5ecf4")

    ca_outline_3857 = ca_outline.to_crs(epsg=3857)
    ca_outline_3857.plot(ax=ax, facecolor="none", edgecolor="#7a7a7a", linewidth=0.8, zorder=3, alpha=0.7)

    if not g_spans.empty:
        g_spans.plot(ax=ax, color="white", linewidth=1.35, alpha=0.88, zorder=4)
        g_spans.plot(ax=ax, color="#5E5E5E", linewidth=0.95, alpha=0.55, zorder=5)

    mapped = g_nodes.merge(counts, on="etgis_id", how="inner")
    mapped["bubble_size"] = scale_bubbles(mapped["event_count"], min_size=30, max_size=230)
    mapped.plot(
        ax=ax,
        markersize=mapped["bubble_size"],
        color=bubble_color,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.65,
        zorder=8,
    )

    add_bubble_legend(ax, legend_title, legend_sizes, bubble_color)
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
    nodes, spans, events, ca_tracts = load_data()
    g_nodes, g_spans = build_geometries(nodes, spans)
    ca_outline = ca_tracts.dissolve()

    failure_counts = map_events_to_structures(nodes, events, "failure_ind")
    ignition_counts = map_events_to_structures(nodes, events, "ignition_ind")

    plot_bubble_map(
        g_nodes,
        g_spans,
        ca_outline,
        failure_counts,
        bubble_color="#C62828",
        legend_title="Failure Events\nper Structure",
        legend_sizes=[1, 10, 50, 100],
        output_png=OUT_DIR / "pge_failure_bubble_map_v1.png",
        output_pdf=OUT_DIR / "pge_failure_bubble_map_v1.pdf",
    )
    plot_bubble_map(
        g_nodes,
        g_spans,
        ca_outline,
        ignition_counts,
        bubble_color="#F28E2B",
        legend_title="Ignition Events\nper Structure",
        legend_sizes=[1, 2, 4, 7],
        output_png=OUT_DIR / "pge_ignition_bubble_map_v1.png",
        output_pdf=OUT_DIR / "pge_ignition_bubble_map_v1.pdf",
    )


if __name__ == "__main__":
    main()
