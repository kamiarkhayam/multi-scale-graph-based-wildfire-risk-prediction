"""Generate the main comparison and ablation figures used in the paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from repo_paths import analysis_root

ANALYSIS = analysis_root()
BASE = ANALYSIS.parent
OUTDIR = ANALYSIS / "espr_results_figures_v2"
DATA_OUTDIR = OUTDIR / "plot_data"

FAILURE_BROAD = ANALYSIS / "failure_temporal_hourly_compare_long.csv"
IGNITION_BROAD = ANALYSIS / "ignition_feature_engineered_compare_long.csv"
FAILURE_PIPELINE = ANALYSIS / "failure_publication_feature_engineered_pipeline_compare_long.csv"
IGNITION_PIPELINE = ANALYSIS / "ignition_publication_hourly_pipeline_compare_long.csv"
FAILURE_REMOTE_GRAPH_ROOT = ANALYSIS / "remote_failure_graph_versions"
IGNITION_VARIANTS = ANALYSIS / "ignition_publication_pipeline" / "ignition_publication_pipeline_all_variants.csv"

HORIZON_ORDER = [1, 3, 7, 14, 30]
HORIZON_LABELS = ["1d", "3d", "7d", "14d", "30d"]
K_ORDER = [10, 50, 150]
IGNITION_VARIANT_HORIZON_ORDER = [3, 7, 14, 30]
IGNITION_VARIANT_HORIZON_LABELS = ["3d", "7d", "14d", "30d"]

MODEL_ORDER = [
    "mgnn_hier",
    "mgnn",
    "cnn",
    "mlp",
    "balanced_rf",
    "catboost",
    "ngboost",
    "xgboost",
]
MODEL_LABELS = {
    "mgnn_hier": "Hierarchical MGNN",
    "mgnn": "MGNN ensemble",
    "cnn": "CNN",
    "mlp": "MLP",
    "balanced_rf": "Balanced RF",
    "catboost": "CatBoost",
    "ngboost": "NGBoost",
    "xgboost": "XGBoost",
}
MODEL_COLORS = {
    "mgnn_hier": "#0B6E4F",
    "mgnn": "#1B9E77",
    "cnn": "#377EB8",
    "mlp": "#984EA3",
    "balanced_rf": "#FF7F00",
    "catboost": "#E41A1C",
    "ngboost": "#A65628",
    "xgboost": "#C2185B",
}
MODEL_MARKERS = {
    "mgnn_hier": "o",
    "mgnn": "o",
    "cnn": "s",
    "mlp": "^",
    "balanced_rf": "s",
    "catboost": "D",
    "ngboost": "v",
    "xgboost": "P",
}
MODEL_ABBREVIATIONS = {
    "mgnn_hier": "HM",
    "mgnn": "MG",
    "cnn": "CNN",
    "mlp": "MLP",
    "balanced_rf": "BRF",
    "catboost": "CAT",
    "ngboost": "NGB",
    "xgboost": "XGB",
}
GRAPH_MODEL_KEYS = ["mgnn_hier", "mgnn"]
NON_GRAPH_MODEL_KEYS = ["cnn", "mlp", "balanced_rf", "catboost", "ngboost", "xgboost"]

SECTION41_METRIC_ORDER = [
    "stage_a_precision@5",
    "stage_a_recall@5",
    "stage_a_hit@1",
    "stage_a_hit@5",
    "stage_a_hit@10",
    "stage_b_stage_a_survival_rate",
    "stage_b_precision@5",
    "stage_b_recall@5",
    "stage_b_hit@1",
    "stage_b_hit@5",
    "stage_b_hit@10",
]
SECTION41_METRIC_LABELS = {
    "stage_a_precision@5": "Stage A Precision@5",
    "stage_a_recall@5": "Stage A Recall@5",
    "stage_a_hit@1": "Stage A Hit@1",
    "stage_a_hit@5": "Stage A Hit@5",
    "stage_a_hit@10": "Stage A Hit@10",
    "stage_b_stage_a_survival_rate": "Survival@A",
    "stage_b_precision@5": "Stage B Precision@5",
    "stage_b_recall@5": "Stage B Recall@5",
    "stage_b_hit@1": "Stage B Hit@1",
    "stage_b_hit@5": "Stage B Hit@5",
    "stage_b_hit@10": "Stage B Hit@10",
}
SECTION42_FAILURE_METRICS = ["pr_auc", "precision@5", "hit@5"]
SECTION42_IGNITION_METRICS = ["recall@5", "precision@5", "hit@5"]
SECTION42_METRIC_LABELS = {
    "pr_auc": "PR-AUC",
    "precision@5": "Prec@5",
    "hit@5": "Hit@5",
    "recall@5": "Recall@5",
}
FAILURE_HIER_VERSION_ORDER = [
    "v12_full",
    "v13_indicator",
    "v14_full",
    "v15a_full",
    "v15b_full",
    "v15c_full",
    "v15d_full",
    "v16_full",
    "v17a_full",
    "v17b_full",
    "v18_full",
    "v19a_full",
    "v19b_full",
    "v20a_full",
    "v20b_full",
]
FAILURE_HIER_VERSION_LABELS = {
    "v12_full": "Early hierarchy prototype",
    "v13_indicator": "Indicator hierarchy prototype",
    "v14_full": "Full hierarchy prototype",
    "v15a_full": "Hierarchy prototype A",
    "v15b_full": "Hierarchy prototype B",
    "v15c_full": "Hierarchy prototype C",
    "v15d_full": "Hierarchy prototype D",
    "v16_full": "Late hierarchy prototype",
    "v17a_full": "Group + rank reranker",
    "v17b_full": "Group + binary reranker",
    "v18_full": "Short-horizon specialist",
    "v19a_full": "Hard-negative reranker",
    "v19b_full": "Calibrated reranker",
    "v20a_full": "Two-stage precision reranker",
    "v20b_full": "Two-stage abstention reranker",
}
FAILURE_HIER_LABEL_STYLES = {
    "Group + binary reranker": {"color": MODEL_COLORS["mgnn_hier"], "weight": "bold"},
    "Short-horizon specialist": {"color": MODEL_COLORS["mgnn"], "weight": "bold"},
    "Hard-negative reranker": {"color": MODEL_COLORS["mgnn"], "weight": "bold"},
    "Two-stage abstention reranker": {"color": "#4A7C59", "weight": "bold"},
}
FAILURE_HIER_STAGE_ORDER = [
    "Hierarchy-only proposals",
    "Graph proposals + reranking",
    "Short-horizon specialist",
    "Hard-negative precision reranking",
    "Two-stage precision reranking",
]
FAILURE_HIER_STAGE_GROUPS = {
    "Hierarchy-only proposals": [
        "v12_full",
        "v13_indicator",
        "v14_full",
        "v15a_full",
        "v15b_full",
        "v15c_full",
        "v15d_full",
        "v16_full",
    ],
    "Graph proposals + reranking": ["v17a_full", "v17b_full"],
    "Short-horizon specialist": ["v18_full"],
    "Hard-negative precision reranking": ["v19a_full", "v19b_full"],
    "Two-stage precision reranking": ["v20a_full", "v20b_full"],
}
FAILURE_HIER_STAGE_LABEL_STYLES = {
    "Graph proposals + reranking": {"color": MODEL_COLORS["mgnn_hier"], "weight": "bold"},
    "Short-horizon specialist": {"color": MODEL_COLORS["mgnn"], "weight": "bold"},
    "Hard-negative precision reranking": {"color": MODEL_COLORS["mgnn"], "weight": "bold"},
    "Two-stage precision reranking": {"color": "#4A7C59", "weight": "bold"},
}
FAILURE_LOCAL_VARIANT_ORDER = [
    "Global baseline",
    "Global K150 graph",
    "Local conditioned K150",
    "Adaptive local K150",
]
FAILURE_LOCAL_LABEL_STYLES = {
    "Global baseline": {"color": MODEL_COLORS["balanced_rf"], "weight": "bold"},
    "Global K150 graph": {"color": MODEL_COLORS["mgnn"], "weight": "bold"},
    "Local conditioned K150": {"color": MODEL_COLORS["mgnn_hier"], "weight": "bold"},
    "Adaptive local K150": {"color": "#4A7C59", "weight": "bold"},
}
IGNITION_REGIONAL_VARIANT_ORDER = [
    "Recall-oriented graph K10",
    "Recall-oriented graph K50",
    "Hybrid graph ensemble K10",
    "Hybrid graph ensemble K50",
    "Rerank-oriented graph K10",
    "Rerank-oriented graph K50",
    "Hierarchy-aware graph K10",
    "Hierarchy-aware graph K50",
]
IGNITION_REGIONAL_LABEL_STYLES = {
    "Recall-oriented graph K10": {"color": MODEL_COLORS["mgnn"], "weight": "bold"},
    "Recall-oriented graph K50": {"color": MODEL_COLORS["mgnn"], "weight": "bold"},
    "Hybrid graph ensemble K10": {"color": "#66A61E", "weight": "bold"},
    "Hybrid graph ensemble K50": {"color": "#66A61E", "weight": "bold"},
    "Rerank-oriented graph K10": {"color": "#B8860B", "weight": "bold"},
    "Rerank-oriented graph K50": {"color": "#B8860B", "weight": "bold"},
    "Hierarchy-aware graph K10": {"color": "#0A7F62", "weight": "bold"},
    "Hierarchy-aware graph K50": {"color": MODEL_COLORS["mgnn_hier"], "weight": "bold"},
}
IGNITION_LOCAL_VARIANT_ORDER = [
    "Global baseline",
    "Global K150 graph",
    "Local hybrid refinement",
    "Restricted local hybrid",
]
IGNITION_LOCAL_LABEL_STYLES = {
    "Global baseline": {"color": MODEL_COLORS["balanced_rf"], "weight": "bold"},
    "Global K150 graph": {"color": MODEL_COLORS["mgnn"], "weight": "bold"},
    "Local hybrid refinement": {"color": MODEL_COLORS["mgnn_hier"], "weight": "bold"},
    "Restricted local hybrid": {"color": "#4A7C59", "weight": "bold"},
}


def setup_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.labelsize": 15,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 12.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.8,
            "axes.linewidth": 0.9,
        }
    )


def ensure_dirs() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    DATA_OUTDIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUTDIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTDIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUTDIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")


def load_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(FAILURE_BROAD),
        pd.read_csv(IGNITION_BROAD),
        pd.read_csv(FAILURE_PIPELINE),
        pd.read_csv(IGNITION_PIPELINE),
    )


def _select_variant_from_pipeline(
    df: pd.DataFrame,
    *,
    selection_metric: str,
    value_metric: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    sel = df[df["metric"] == selection_metric].copy()
    val = df[df["metric"] == value_metric].copy()
    for pipeline_kind in sorted(sel["pipeline_kind"].unique()):
        sel_pipe = sel[sel["pipeline_kind"] == pipeline_kind].set_index("horizon_days")
        val_pipe = val[val["pipeline_kind"] == pipeline_kind].set_index("horizon_days")
        for horizon in HORIZON_ORDER:
            sel_row = sel_pipe.loc[horizon]
            use_augmented = float(sel_row["augmented"]) >= float(sel_row["original"])
            variant = "augmented" if use_augmented else "original"
            chosen_value = float(val_pipe.loc[horizon, variant])
            chosen_sel = float(sel_row[variant])
            rows.append(
                {
                    "pipeline_kind": pipeline_kind,
                    "horizon_days": horizon,
                    "selected_variant": variant,
                    "selection_metric": selection_metric,
                    "value_metric": value_metric,
                    "selection_value": chosen_sel,
                    "value": chosen_value,
                }
            )
    return pd.DataFrame(rows)


def make_selected_pipeline_plot_data(
    failure_pipeline: pd.DataFrame,
    ignition_pipeline: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    failure_stagea = _select_variant_from_pipeline(
        failure_pipeline,
        selection_metric="stage_b_hit@5",
        value_metric="stage_a_precision@5",
    )
    failure_stageb = _select_variant_from_pipeline(
        failure_pipeline,
        selection_metric="stage_b_hit@5",
        value_metric="stage_b_hit@5",
    )
    ignition_stagea = _select_variant_from_pipeline(
        ignition_pipeline,
        selection_metric="stage_b_stage_a_survival_rate",
        value_metric="stage_a_recall@5",
    )
    ignition_survival = _select_variant_from_pipeline(
        ignition_pipeline,
        selection_metric="stage_b_stage_a_survival_rate",
        value_metric="stage_b_stage_a_survival_rate",
    )

    failure_stagea.to_csv(DATA_OUTDIR / "s4_1a_failure_stagea_precision5_selected.csv", index=False)
    failure_stageb.to_csv(DATA_OUTDIR / "s4_1b_failure_stageb_hit5_selected.csv", index=False)
    ignition_stagea.to_csv(DATA_OUTDIR / "s4_1c_ignition_stagea_recall5_selected.csv", index=False)
    ignition_survival.to_csv(DATA_OUTDIR / "s4_1d_ignition_survival_selected.csv", index=False)

    selection_manifest = pd.concat(
        [
            failure_stageb.assign(task="failure", display_metric="stage_b_hit@5"),
            ignition_survival.assign(task="ignition", display_metric="stage_b_stage_a_survival_rate"),
        ],
        ignore_index=True,
    )
    selection_manifest.to_csv(DATA_OUTDIR / "selected_pipeline_variants_by_horizon.csv", index=False)

    summary_table = (
        failure_stagea.rename(columns={"value": "stage_a_value", "selected_variant": "stage_a_selected_variant"})[
            ["pipeline_kind", "horizon_days", "stage_a_selected_variant", "stage_a_value"]
        ]
        .merge(
            failure_stageb.rename(
                columns={"value": "end_to_end_value", "selected_variant": "end_to_end_selected_variant"}
            )[
                ["pipeline_kind", "horizon_days", "end_to_end_selected_variant", "end_to_end_value"]
            ],
            on=["pipeline_kind", "horizon_days"],
            how="outer",
        )
        .assign(task="failure", stage_a_metric="stage_a_precision@5", end_to_end_metric="stage_b_hit@5")
    )
    ignition_table = (
        ignition_stagea.rename(columns={"value": "stage_a_value", "selected_variant": "stage_a_selected_variant"})[
            ["pipeline_kind", "horizon_days", "stage_a_selected_variant", "stage_a_value"]
        ]
        .merge(
            ignition_survival.rename(
                columns={"value": "end_to_end_value", "selected_variant": "end_to_end_selected_variant"}
            )[
                ["pipeline_kind", "horizon_days", "end_to_end_selected_variant", "end_to_end_value"]
            ],
            on=["pipeline_kind", "horizon_days"],
            how="outer",
        )
        .assign(task="ignition", stage_a_metric="stage_a_recall@5", end_to_end_metric="stage_b_stage_a_survival_rate")
    )
    pd.concat([summary_table, ignition_table], ignore_index=True).to_csv(
        DATA_OUTDIR / "s4_1_selected_pipeline_summary_table.csv",
        index=False,
    )

    return {
        "failure_stagea": failure_stagea,
        "failure_stageb": failure_stageb,
        "ignition_stagea": ignition_stagea,
        "ignition_survival": ignition_survival,
    }


def _selected_variant_lookup(
    df: pd.DataFrame,
    *,
    selection_metric: str,
) -> dict[tuple[str, int], str]:
    sel = df[df["metric"] == selection_metric].copy()
    lookup: dict[tuple[str, int], str] = {}
    for pipeline_kind in sorted(sel["pipeline_kind"].unique()):
        pipe = sel[sel["pipeline_kind"] == pipeline_kind].set_index("horizon_days")
        for horizon in HORIZON_ORDER:
            row = pipe.loc[horizon]
            lookup[(pipeline_kind, horizon)] = (
                "augmented" if float(row["augmented"]) >= float(row["original"]) else "original"
            )
    return lookup


def make_section41_metric_gap_data(
    df: pd.DataFrame,
    *,
    task_name: str,
    selection_metric: str,
) -> tuple[np.ndarray, pd.DataFrame]:
    selected_variant = _selected_variant_lookup(df, selection_metric=selection_metric)
    rows = []
    for metric in SECTION41_METRIC_ORDER:
        sub = df[df["metric"] == metric].copy()
        if sub.empty:
            continue
        sub = sub.set_index(["pipeline_kind", "horizon_days"])
        for horizon in HORIZON_ORDER:
            graph_variant = selected_variant[("graph", horizon)]
            baseline_variant = selected_variant[("baseline", horizon)]
            graph_value = float(sub.loc[("graph", horizon), graph_variant])
            baseline_value = float(sub.loc[("baseline", horizon), baseline_variant])
            if "mean_best_rank" in metric:
                gap = baseline_value - graph_value
            else:
                gap = graph_value - baseline_value
            rows.append(
                {
                    "task": task_name,
                    "metric": metric,
                    "metric_label": SECTION41_METRIC_LABELS[metric],
                    "horizon_days": horizon,
                    "graph_selected_variant": graph_variant,
                    "baseline_selected_variant": baseline_variant,
                    "graph_value": graph_value,
                    "baseline_value": baseline_value,
                    "graph_minus_baseline": gap,
                }
            )
    out = pd.DataFrame(rows)
    metric_labels = [SECTION41_METRIC_LABELS[m] for m in SECTION41_METRIC_ORDER if m in out["metric"].unique()]
    matrix = (
        out.pivot_table(index="metric_label", columns="horizon_days", values="graph_minus_baseline", aggfunc="mean")
        .reindex(index=metric_labels, columns=HORIZON_ORDER)
        .to_numpy(dtype=float)
    )
    out.to_csv(DATA_OUTDIR / f"s4_1_{task_name}_selected_metric_gap_table.csv", index=False)
    return matrix, out


def _plot_selected_lines(
    plot_df: pd.DataFrame,
    *,
    pipeline_to_model: dict[str, str],
    y_label: str,
    stem: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    x = np.arange(len(HORIZON_ORDER))
    for pipeline_kind, model_key in pipeline_to_model.items():
        line_df = plot_df[plot_df["pipeline_kind"] == pipeline_kind].set_index("horizon_days").reindex(HORIZON_ORDER)
        ax.plot(
            x,
            line_df["value"].to_numpy(dtype=float),
            color=MODEL_COLORS[model_key],
            marker=MODEL_MARKERS[model_key],
            linewidth=3.0,
            markersize=7.0,
            markerfacecolor=MODEL_COLORS[model_key],
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=MODEL_LABELS[model_key],
        )

    ax.set_xticks(x, HORIZON_LABELS)
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel(y_label)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y")
    ax.legend(frameon=False, ncol=1, loc="upper left")
    fig.tight_layout(pad=0.55)
    save_figure(fig, stem)
    plt.close(fig)


def _best_variant_matrix_failure(
    df: pd.DataFrame,
    *,
    metric: str,
) -> np.ndarray:
    subset = df[df["metric"] == metric].copy()
    subset["col_key"] = subset["horizon_days"].astype(str) + "_k" + subset["k_value"].astype(str)
    piv = (
        subset.pivot_table(
            index=["model_label", "col_key"],
            columns="dataset_variant",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
    )
    piv["best"] = piv[["original", "augmented"]].max(axis=1)
    col_keys = [f"{h}_k{k}" for h in HORIZON_ORDER for k in K_ORDER]
    matrix = (
        piv.pivot_table(index="model_label", columns="col_key", values="best", aggfunc="mean")
        .reindex(index=MODEL_ORDER, columns=col_keys)
        .to_numpy(dtype=float)
    )
    return matrix


def _best_variant_matrix_ignition(
    df: pd.DataFrame,
    *,
    metric: str,
) -> np.ndarray:
    subset = df[df["metric"] == metric].copy()
    subset["best"] = subset[["original", "augmented"]].max(axis=1)
    subset["col_key"] = subset["horizon_days"].astype(str) + "_k" + subset["k_value"].astype(str)
    col_keys = [f"{h}_k{k}" for h in HORIZON_ORDER for k in K_ORDER]
    matrix = (
        subset.pivot_table(index="model_label", columns="col_key", values="best", aggfunc="mean")
        .reindex(index=MODEL_ORDER, columns=col_keys)
        .to_numpy(dtype=float)
    )
    return matrix


def _color_model_ticks(ax: plt.Axes) -> None:
    for tick in ax.get_yticklabels():
        label = tick.get_text()
        key = next((k for k, v in MODEL_LABELS.items() if v == label), None)
        if key is None:
            continue
        tick.set_color(MODEL_COLORS[key])
        if key in {"mgnn_hier", "mgnn", "balanced_rf", "cnn"}:
            tick.set_fontweight("bold")


def _style_named_ticks(ax: plt.Axes, styles: dict[str, dict[str, str]]) -> None:
    for tick in ax.get_yticklabels():
        style = styles.get(tick.get_text())
        if not style:
            continue
        if "color" in style:
            tick.set_color(style["color"])
        if "weight" in style:
            tick.set_fontweight(style["weight"])


def _add_horizon_top_axis(
    ax: plt.Axes,
    *,
    group_size: int,
    labels: list[str] | None = None,
) -> None:
    top_labels = labels or HORIZON_LABELS
    centers = [idx * group_size + (group_size - 1) / 2 for idx in range(len(top_labels))]
    top = ax.secondary_xaxis("top")
    top.set_xticks(centers, top_labels)
    top.tick_params(axis="x", labelsize=10.5, pad=5, length=0, colors="#4A4A4A")
    top.spines["top"].set_visible(False)
    return None


def _variant_vmax(data: np.ndarray, *, floor: float = 0.1, ceil: float = 1.0) -> float:
    vmax = float(np.nanmax(data))
    vmax = max(vmax, floor)
    return min(vmax, ceil)


def _draw_benchmark_heatmap(
    data: np.ndarray,
    *,
    cmap: str,
    vmin: float,
    vmax: float,
    colorbar_label: str,
    stem: str,
) -> None:
    row_labels = [MODEL_LABELS[k] for k in MODEL_ORDER]
    col_labels = [str(k) for _h in HORIZON_ORDER for k in K_ORDER]
    fig, ax = plt.subplots(figsize=(12.8, 4.85))
    masked = np.ma.masked_invalid(data)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("#F2F2F2")
    im = ax.imshow(masked, aspect="auto", cmap=cmap_obj, vmin=vmin, vmax=vmax)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_xticks(np.arange(len(col_labels)), col_labels)
    ax.tick_params(axis="x", labelrotation=0, pad=1, labelsize=9.0, length=0, colors="#3A3A3A")
    ax.tick_params(axis="y", pad=5, length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    _add_horizon_top_axis(ax, group_size=3)
    for boundary in range(2, len(col_labels), 3):
        ax.axvline(boundary + 0.5, color="white", linewidth=1.7)
    for j in range(data.shape[1]):
        col = data[:, j]
        if not np.isfinite(col).any():
            continue
        i = int(np.nanargmax(col))
        ax.scatter(j, i, s=26, c="white", edgecolors="black", linewidths=0.5, zorder=3)
    _color_model_ticks(ax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    cbar.ax.tick_params(labelsize=10.0, length=0)
    cbar.ax.set_ylabel(colorbar_label, rotation=270, labelpad=12, fontsize=11.0)
    fig.tight_layout(pad=0.28)
    save_figure(fig, stem)
    plt.close(fig)


def _draw_frontier_benchmark_heatmap(
    data: np.ndarray,
    labels: np.ndarray,
    *,
    cmap: str,
    vmin: float,
    vmax: float,
    colorbar_label: str,
    stem: str,
) -> None:
    row_labels = ["Best graph", "Best non-graph"]
    row_styles = {
        "Best graph": {"color": MODEL_COLORS["mgnn_hier"], "weight": "bold"},
        "Best non-graph": {"color": MODEL_COLORS["balanced_rf"], "weight": "bold"},
    }
    col_labels = [str(k) for _h in HORIZON_ORDER for k in K_ORDER]
    fig, ax = plt.subplots(figsize=(12.8, 2.9))
    masked = np.ma.masked_invalid(data)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("#F2F2F2")
    im = ax.imshow(masked, aspect="auto", cmap=cmap_obj, vmin=vmin, vmax=vmax)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_xticks(np.arange(len(col_labels)), col_labels)
    ax.tick_params(axis="x", labelrotation=0, pad=1, labelsize=9.3, length=0, colors="#3A3A3A")
    ax.tick_params(axis="y", pad=8, length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    _add_horizon_top_axis(ax, group_size=len(K_ORDER))
    for boundary in range(len(K_ORDER) - 1, len(col_labels), len(K_ORDER)):
        ax.axvline(boundary + 0.5, color="white", linewidth=1.7)
    _style_named_ticks(ax, row_styles)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            label = labels[i, j]
            if not np.isfinite(value):
                continue
            norm = 0.0 if vmax == vmin else (value - vmin) / (vmax - vmin)
            txt_color = "white" if norm > 0.58 else "#2E2E2E"
            ax.text(
                j,
                i,
                str(label),
                ha="center",
                va="center",
                fontsize=8.8,
                fontweight="bold",
                color=txt_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    cbar.ax.tick_params(labelsize=10.0, length=0)
    cbar.ax.set_ylabel(colorbar_label, rotation=270, labelpad=12, fontsize=11.0)
    fig.tight_layout(pad=0.28)
    save_figure(fig, stem)
    plt.close(fig)


def _draw_k50_metric_benchmark_heatmap(
    data: np.ndarray,
    *,
    metrics: list[str],
    colorbar_label: str,
    stem: str,
) -> None:
    row_labels = [MODEL_LABELS[k] for k in MODEL_ORDER]
    col_labels = [SECTION42_METRIC_LABELS[m] for _h in HORIZON_ORDER for m in metrics]
    fig, ax = plt.subplots(figsize=(10.8, 4.9))
    masked = np.ma.masked_invalid(data)
    cmap_obj = plt.get_cmap("YlGnBu").copy()
    cmap_obj.set_bad("#F2F2F2")
    vmax = float(np.nanmax(data))
    im = ax.imshow(masked, aspect="auto", cmap=cmap_obj, vmin=0.0, vmax=vmax)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_xticks(np.arange(len(col_labels)), col_labels)
    ax.tick_params(axis="x", labelrotation=0, pad=1, labelsize=9.2, length=0, colors="#3A3A3A")
    ax.tick_params(axis="y", pad=5, length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    _add_horizon_top_axis(ax, group_size=len(metrics))
    for boundary in range(len(metrics) - 1, len(col_labels), len(metrics)):
        ax.axvline(boundary + 0.5, color="white", linewidth=1.7)
    for j in range(data.shape[1]):
        col = data[:, j]
        if not np.isfinite(col).any():
            continue
        i = int(np.nanargmax(col))
        ax.scatter(j, i, s=26, c="white", edgecolors="black", linewidths=0.5, zorder=3)
    _color_model_ticks(ax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    cbar.ax.tick_params(labelsize=10.0, length=0)
    cbar.ax.set_ylabel(colorbar_label, rotation=270, labelpad=12, fontsize=11.0)
    fig.tight_layout(pad=0.28)
    save_figure(fig, stem)
    plt.close(fig)


def make_benchmark_context_data(
    failure_broad: pd.DataFrame,
    ignition_broad: pd.DataFrame,
) -> dict[str, np.ndarray]:
    failure_best = _best_variant_matrix_failure(failure_broad, metric="pr_auc")
    ignition_best = _best_variant_matrix_ignition(ignition_broad, metric="recall@5")

    col_labels = [f"{h}_k{k}" for h in HORIZON_ORDER for k in K_ORDER]
    pd.DataFrame(failure_best, index=MODEL_ORDER, columns=col_labels).to_csv(
        DATA_OUTDIR / "s4_2a_failure_pr_auc_model_benchmark_best_variant.csv"
    )
    pd.DataFrame(ignition_best, index=MODEL_ORDER, columns=col_labels).to_csv(
        DATA_OUTDIR / "s4_2b_ignition_recall5_model_benchmark_best_variant.csv"
    )
    return {"failure_best": failure_best, "ignition_best": ignition_best}


def make_section42_frontier_data(
    context: dict[str, np.ndarray],
) -> dict[str, object]:
    def _frontier(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        graph_idx = [MODEL_ORDER.index(k) for k in GRAPH_MODEL_KEYS]
        non_idx = [MODEL_ORDER.index(k) for k in NON_GRAPH_MODEL_KEYS]
        graph_block = matrix[graph_idx, :]
        non_block = matrix[non_idx, :]

        graph_best_pos = np.nanargmax(graph_block, axis=0)
        non_best_pos = np.nanargmax(non_block, axis=0)

        graph_values = graph_block[graph_best_pos, np.arange(matrix.shape[1])]
        non_values = non_block[non_best_pos, np.arange(matrix.shape[1])]

        graph_labels = np.array([MODEL_ABBREVIATIONS[GRAPH_MODEL_KEYS[i]] for i in graph_best_pos], dtype=object)
        non_labels = np.array([MODEL_ABBREVIATIONS[NON_GRAPH_MODEL_KEYS[i]] for i in non_best_pos], dtype=object)

        frontier_matrix = np.vstack([graph_values, non_values])
        frontier_labels = np.vstack([graph_labels, non_labels])
        gap = graph_values - non_values
        return frontier_matrix, frontier_labels, gap

    failure_frontier, failure_labels, failure_gap = _frontier(context["failure_best"])
    ignition_frontier, ignition_labels, ignition_gap = _frontier(context["ignition_best"])

    cols = [f"{h}_k{k}" for h in HORIZON_ORDER for k in K_ORDER]
    pd.DataFrame(
        failure_frontier,
        index=["best_graph", "best_non_graph"],
        columns=cols,
    ).to_csv(DATA_OUTDIR / "s4_2a_failure_frontier_values.csv")
    pd.DataFrame(
        failure_labels,
        index=["best_graph_model", "best_non_graph_model"],
        columns=cols,
    ).to_csv(DATA_OUTDIR / "s4_2a_failure_frontier_labels.csv")
    pd.DataFrame([failure_gap], index=["graph_minus_non_graph"], columns=cols).to_csv(
        DATA_OUTDIR / "s4_2a_failure_frontier_gap.csv"
    )

    pd.DataFrame(
        ignition_frontier,
        index=["best_graph", "best_non_graph"],
        columns=cols,
    ).to_csv(DATA_OUTDIR / "s4_2b_ignition_frontier_values.csv")
    pd.DataFrame(
        ignition_labels,
        index=["best_graph_model", "best_non_graph_model"],
        columns=cols,
    ).to_csv(DATA_OUTDIR / "s4_2b_ignition_frontier_labels.csv")
    pd.DataFrame([ignition_gap], index=["graph_minus_non_graph"], columns=cols).to_csv(
        DATA_OUTDIR / "s4_2b_ignition_frontier_gap.csv"
    )

    return {
        "failure_frontier": failure_frontier,
        "failure_labels": failure_labels,
        "failure_gap": failure_gap,
        "ignition_frontier": ignition_frontier,
        "ignition_labels": ignition_labels,
        "ignition_gap": ignition_gap,
    }


def _best_variant_k50_metric_matrix_failure(
    df: pd.DataFrame,
    metrics: list[str],
) -> tuple[np.ndarray, list[str]]:
    pieces = []
    col_labels: list[str] = []
    for horizon in HORIZON_ORDER:
        for metric in metrics:
            sub = df[
                (df["k_value"] == 50)
                & (df["horizon_days"] == horizon)
                & (df["metric"] == metric)
            ].copy()
            piv = (
                sub.pivot_table(
                    index="model_label",
                    columns="dataset_variant",
                    values="value",
                    aggfunc="mean",
                )
                .reindex(index=MODEL_ORDER)
            )
            pieces.append(piv[["original", "augmented"]].max(axis=1).to_numpy(dtype=float))
            col_labels.append(SECTION42_METRIC_LABELS[metric])
    return np.column_stack(pieces), col_labels


def _best_variant_k50_metric_matrix_ignition(
    df: pd.DataFrame,
    metrics: list[str],
) -> tuple[np.ndarray, list[str]]:
    pieces = []
    col_labels: list[str] = []
    for horizon in HORIZON_ORDER:
        for metric in metrics:
            sub = df[
                (df["k_value"] == 50)
                & (df["horizon_days"] == horizon)
                & (df["metric"] == metric)
            ].copy()
            sub["best"] = sub[["original", "augmented"]].max(axis=1)
            best = (
                sub.pivot_table(index="model_label", values="best", aggfunc="mean")
                .reindex(index=MODEL_ORDER)["best"]
                .to_numpy(dtype=float)
            )
            pieces.append(best)
            col_labels.append(SECTION42_METRIC_LABELS[metric])
    return np.column_stack(pieces), col_labels


def make_section42_metric_benchmark_data(
    failure_broad: pd.DataFrame,
    ignition_broad: pd.DataFrame,
) -> dict[str, object]:
    failure_matrix, failure_cols = _best_variant_k50_metric_matrix_failure(
        failure_broad,
        SECTION42_FAILURE_METRICS,
    )
    ignition_matrix, ignition_cols = _best_variant_k50_metric_matrix_ignition(
        ignition_broad,
        SECTION42_IGNITION_METRICS,
    )

    failure_columns = [
        f"{h}_{m}" for h in HORIZON_ORDER for m in [SECTION42_METRIC_LABELS[x] for x in SECTION42_FAILURE_METRICS]
    ]
    ignition_columns = [
        f"{h}_{m}" for h in HORIZON_ORDER for m in [SECTION42_METRIC_LABELS[x] for x in SECTION42_IGNITION_METRICS]
    ]
    pd.DataFrame(failure_matrix, index=MODEL_ORDER, columns=failure_columns).to_csv(
        DATA_OUTDIR / "s4_2a_failure_k50_metric_benchmark.csv"
    )
    pd.DataFrame(ignition_matrix, index=MODEL_ORDER, columns=ignition_columns).to_csv(
        DATA_OUTDIR / "s4_2b_ignition_k50_metric_benchmark.csv"
    )

    return {
        "failure_matrix": failure_matrix,
        "failure_cols": failure_cols,
        "ignition_matrix": ignition_matrix,
        "ignition_cols": ignition_cols,
    }


def _failure_delta_matrix(df: pd.DataFrame, *, metric: str) -> np.ndarray:
    subset = df[df["metric"] == metric].copy()
    piv = (
        subset.pivot_table(
            index=["model_label", "horizon_days", "k_value"],
            columns="dataset_variant",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
    )
    piv["delta"] = piv["augmented"] - piv["original"]
    piv["col_key"] = piv["horizon_days"].astype(str) + "_k" + piv["k_value"].astype(str)
    col_keys = [f"{h}_k{k}" for h in HORIZON_ORDER for k in K_ORDER]
    matrix = (
        piv.pivot_table(index="model_label", columns="col_key", values="delta", aggfunc="mean")
        .reindex(index=MODEL_ORDER, columns=col_keys)
        .to_numpy(dtype=float)
    )
    return matrix


def _ignition_delta_matrix(df: pd.DataFrame, *, metric: str) -> np.ndarray:
    subset = df[df["metric"] == metric].copy()
    subset["col_key"] = subset["horizon_days"].astype(str) + "_k" + subset["k_value"].astype(str)
    col_keys = [f"{h}_k{k}" for h in HORIZON_ORDER for k in K_ORDER]
    matrix = (
        subset.pivot_table(
            index="model_label",
            columns="col_key",
            values="delta_augmented_minus_original",
            aggfunc="mean",
        )
        .reindex(index=MODEL_ORDER, columns=col_keys)
        .to_numpy(dtype=float)
    )
    return matrix


def _draw_delta_heatmap(
    data: np.ndarray,
    *,
    row_labels: list[str],
    x_labels: list[str],
    y_label: str,
    x_label: str,
    stem: str,
    annotate: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(12.6, 4.85) if data.shape[0] > 2 else (7.2, 3.95))
    masked = np.ma.masked_invalid(data)
    cmap_obj = plt.get_cmap("RdBu_r").copy()
    cmap_obj.set_bad("#F2F2F2")
    vmax = max(0.02, float(np.nanmax(np.abs(data))))
    vmax = min(vmax, 0.08)
    im = ax.imshow(masked, aspect="auto", cmap=cmap_obj, vmin=-vmax, vmax=vmax)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_xticks(np.arange(len(x_labels)), x_labels)
    if len(x_labels) == 15:
        ax.tick_params(axis="x", labelsize=9.0, pad=1, length=0, colors="#3A3A3A")
        ax.tick_params(axis="y", pad=5, length=0)
        ax.set_xlabel("")
        ax.set_ylabel("")
        _add_horizon_top_axis(ax, group_size=3)
        for boundary in range(2, len(x_labels), 3):
            ax.axvline(boundary + 0.5, color="white", linewidth=1.7)
        _color_model_ticks(ax)
    else:
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
    if annotate:
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data[i, j]
                if not np.isfinite(value):
                    continue
                ax.text(
                    j,
                    i,
                    f"{value * 100:+.1f} pp",
                    ha="center",
                    va="center",
                    fontsize=11.5,
                    color="white" if abs(value) > 0.02 else "black",
                )
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.ax.tick_params(labelsize=10.0, length=0)
    cbar.ax.set_ylabel("Delta", rotation=270, labelpad=12, fontsize=11.0)
    fig.tight_layout(pad=0.28)
    save_figure(fig, stem)
    plt.close(fig)


def _draw_section41_metric_gap_heatmap(
    data: np.ndarray,
    *,
    row_labels: list[str],
    stem: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 7.1))
    masked = np.ma.masked_invalid(data)
    cmap_obj = plt.get_cmap("RdBu_r").copy()
    cmap_obj.set_bad("#F2F2F2")
    vmax = max(0.02, float(np.nanmax(np.abs(data))))
    vmax = min(vmax, 0.12)
    im = ax.imshow(masked, aspect="auto", cmap=cmap_obj, vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(len(HORIZON_LABELS)), HORIZON_LABELS)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Selected pipeline metric")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            if not np.isfinite(value):
                continue
            text = f"{value * 100:+.1f}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=10.8,
                color="white" if abs(value) > 0.04 else "black",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.set_ylabel("Graph advantage", rotation=270, labelpad=16)
    fig.tight_layout(pad=0.45)
    save_figure(fig, stem)
    plt.close(fig)


def make_ablation_data(
    failure_broad: pd.DataFrame,
    ignition_broad: pd.DataFrame,
    failure_pipeline: pd.DataFrame,
    ignition_pipeline: pd.DataFrame,
) -> dict[str, np.ndarray]:
    failure_pr_auc_delta = _failure_delta_matrix(failure_broad, metric="pr_auc")
    ignition_recall_delta = _ignition_delta_matrix(ignition_broad, metric="recall@5")
    failure_stageb_delta = (
        failure_pipeline[failure_pipeline["metric"] == "stage_b_hit@5"]
        .pivot_table(
            index="pipeline_kind",
            columns="horizon_days",
            values="delta_augmented_minus_original",
            aggfunc="mean",
        )
        .reindex(index=["graph", "baseline"], columns=HORIZON_ORDER)
        .to_numpy(dtype=float)
    )
    ignition_survival_delta = (
        ignition_pipeline[ignition_pipeline["metric"] == "stage_b_stage_a_survival_rate"]
        .pivot_table(
            index="pipeline_kind",
            columns="horizon_days",
            values="delta_augmented_minus_original",
            aggfunc="mean",
        )
        .reindex(index=["graph", "baseline"], columns=HORIZON_ORDER)
        .to_numpy(dtype=float)
    )

    col_keys = [f"{h}_k{k}" for h in HORIZON_ORDER for k in K_ORDER]
    pd.DataFrame(failure_pr_auc_delta, index=MODEL_ORDER, columns=col_keys).to_csv(
        DATA_OUTDIR / "s4_3a_failure_pr_auc_feature_ablation_delta.csv"
    )
    pd.DataFrame(ignition_recall_delta, index=MODEL_ORDER, columns=col_keys).to_csv(
        DATA_OUTDIR / "s4_3b_ignition_recall5_feature_ablation_delta.csv"
    )
    pd.DataFrame(
        failure_stageb_delta,
        index=["graph", "baseline"],
        columns=HORIZON_LABELS,
    ).to_csv(DATA_OUTDIR / "s4_3c_failure_stageb_hit5_feature_ablation_delta.csv")
    pd.DataFrame(
        ignition_survival_delta,
        index=["graph", "baseline"],
        columns=HORIZON_LABELS,
    ).to_csv(DATA_OUTDIR / "s4_3d_ignition_survival_feature_ablation_delta.csv")

    return {
        "failure_pr_auc_delta": failure_pr_auc_delta,
        "ignition_recall_delta": ignition_recall_delta,
        "failure_stageb_delta": failure_stageb_delta,
        "ignition_survival_delta": ignition_survival_delta,
    }


def make_failure_variant_data() -> dict[str, np.ndarray | pd.DataFrame]:
    hierarchy_rows: list[dict[str, object]] = []
    for stem in FAILURE_HIER_VERSION_ORDER:
        obj = json.loads((FAILURE_REMOTE_GRAPH_ROOT / f"{stem}.json").read_text())
        for row in obj.get("summary_rows", []):
            metrics = row.get("node_eval_metrics") or row.get("metrics") or {}
            hierarchy_rows.append(
                {
                    "variant_file": stem,
                    "variant_label": FAILURE_HIER_VERSION_LABELS[stem],
                    "horizon_days": int(row["horizon_days"]),
                    "hit@10": float(metrics.get("hit@10", metrics.get("node_hit@10", np.nan))),
                    "candidate_coverage": float(metrics.get("candidate_coverage", np.nan)),
                    "mrr": float(metrics.get("mrr", np.nan)),
                }
            )
    hierarchy_df = pd.DataFrame(hierarchy_rows)
    hierarchy_hit_pivot = hierarchy_df.pivot_table(
        index="variant_file",
        columns="horizon_days",
        values="hit@10",
        aggfunc="mean",
    ).reindex(index=FAILURE_HIER_VERSION_ORDER, columns=HORIZON_ORDER)
    hierarchy_cov_pivot = hierarchy_df.pivot_table(
        index="variant_file",
        columns="horizon_days",
        values="candidate_coverage",
        aggfunc="mean",
    ).reindex(index=FAILURE_HIER_VERSION_ORDER, columns=HORIZON_ORDER)

    hierarchy_stage_matrix = []
    hierarchy_stage_cov_matrix = []
    for stage_label in FAILURE_HIER_STAGE_ORDER:
        stems = FAILURE_HIER_STAGE_GROUPS[stage_label]
        hit_stage = hierarchy_hit_pivot.loc[stems].max(axis=0, skipna=True)
        cov_stage = hierarchy_cov_pivot.loc[stems].max(axis=0, skipna=True)
        hierarchy_stage_matrix.append(hit_stage.to_numpy(dtype=float))
        hierarchy_stage_cov_matrix.append(cov_stage.to_numpy(dtype=float))
    hierarchy_matrix = np.vstack(hierarchy_stage_matrix)
    hierarchy_cov_matrix = np.vstack(hierarchy_stage_cov_matrix)

    v21 = json.loads((FAILURE_REMOTE_GRAPH_ROOT / "v21_full.json").read_text())
    v22 = json.loads((FAILURE_REMOTE_GRAPH_ROOT / "v22_full.json").read_text())
    rows_local: list[dict[str, object]] = []
    v22_by_h = {int(r["horizon_days"]): r for r in v22.get("summary_rows", [])}
    for row in v21.get("summary_rows", []):
        horizon = int(row["horizon_days"])
        rows_local.extend(
            [
                {
                    "model_label": "Global baseline",
                    "horizon_days": horizon,
                    "hit@5": float(row["source_global_best_test_metrics"]["hit@5"]),
                },
                {
                    "model_label": "Global K150 graph",
                    "horizon_days": horizon,
                    "hit@5": float(row["source_global_gnn_test_metrics"]["hit@5"]),
                },
                {
                    "model_label": "Local conditioned K150",
                    "horizon_days": horizon,
                    "hit@5": float(row["local_k150_metrics"]["hit@5"]),
                },
                {
                    "model_label": "Adaptive local K150",
                    "horizon_days": horizon,
                    "hit@5": float(v22_by_h[horizon]["local_k150_metrics"]["hit@5"]),
                },
            ]
        )
    local_df = pd.DataFrame(rows_local)
    local_matrix = (
        local_df.pivot_table(
            index="model_label",
            columns="horizon_days",
            values="hit@5",
            aggfunc="mean",
        )
        .reindex(index=FAILURE_LOCAL_VARIANT_ORDER, columns=HORIZON_ORDER)
        .to_numpy(dtype=float)
    )

    pd.DataFrame(
        hierarchy_matrix,
        index=FAILURE_HIER_STAGE_ORDER,
        columns=HORIZON_LABELS,
    ).to_csv(DATA_OUTDIR / "s4_3e_failure_hierarchy_variant_hit10.csv")
    pd.DataFrame(
        hierarchy_cov_matrix,
        index=FAILURE_HIER_STAGE_ORDER,
        columns=HORIZON_LABELS,
    ).to_csv(DATA_OUTDIR / "s4_3e_failure_hierarchy_variant_coverage.csv")
    pd.DataFrame(
        local_matrix,
        index=FAILURE_LOCAL_VARIANT_ORDER,
        columns=HORIZON_LABELS,
    ).to_csv(DATA_OUTDIR / "s4_3f_failure_local_k150_variant_hit5.csv")

    return {
        "hierarchy_matrix": hierarchy_matrix,
        "hierarchy_cov_matrix": hierarchy_cov_matrix,
        "local_matrix": local_matrix,
    }


def make_ignition_variant_data() -> dict[str, np.ndarray]:
    df = pd.read_csv(IGNITION_VARIANTS)
    panel_b = df[df["panel"] == "B"].copy()
    panel_b["horizon_days"] = panel_b["time_resolution"].str.replace("d", "", regex=False).astype(int)
    panel_b["k_value"] = panel_b["spatial_resolution"].str.extract(r"(\d+)").astype(int)
    panel_b["row_label"] = panel_b.apply(
        lambda r: {
            ("ig_v3", 10): "Recall-oriented graph K10",
            ("ig_v3", 50): "Recall-oriented graph K50",
            ("ig_v4", 10): "Hybrid graph ensemble K10",
            ("ig_v4", 50): "Hybrid graph ensemble K50",
            ("ig_v5", 10): "Rerank-oriented graph K10",
            ("ig_v5", 50): "Rerank-oriented graph K50",
            ("ig_v6", 10): "Hierarchy-aware graph K10",
            ("ig_v6", 50): "Hierarchy-aware graph K50",
        }[(r["model_name"], int(r["k_value"]))],
        axis=1,
    )
    panel_b["col_key"] = panel_b["horizon_days"].astype(str) + "_k" + panel_b["k_value"].astype(str)
    regional_cols = [f"{h}_k{k}" for h in IGNITION_VARIANT_HORIZON_ORDER for k in (10, 50)]
    regional_matrix = (
        panel_b.pivot_table(
            index="row_label",
            columns="col_key",
            values="recall@5",
            aggfunc="mean",
        )
        .reindex(index=IGNITION_REGIONAL_VARIANT_ORDER, columns=regional_cols)
        .to_numpy(dtype=float)
    )

    panel_c = df[df["panel"] == "C"].copy()
    panel_c["horizon_days"] = panel_c["time_resolution"].str.replace("d", "", regex=False).astype(int)
    panel_c["row_label"] = panel_c["model_name"].map(
        {
            "best_global_baseline": "Global baseline",
            "global_k150_gnn": "Global K150 graph",
            "ig_v7_local_k150": "Local hybrid refinement",
            "ig_v8_local_k150": "Restricted local hybrid",
        }
    )
    local_matrix = (
        panel_c.pivot_table(
            index="row_label",
            columns="horizon_days",
            values="hit@5",
            aggfunc="mean",
        )
        .reindex(index=IGNITION_LOCAL_VARIANT_ORDER, columns=IGNITION_VARIANT_HORIZON_ORDER)
        .to_numpy(dtype=float)
    )

    pd.DataFrame(
        regional_matrix,
        index=IGNITION_REGIONAL_VARIANT_ORDER,
        columns=[f"{label}_K{k}" for label in IGNITION_VARIANT_HORIZON_LABELS for k in (10, 50)],
    ).to_csv(DATA_OUTDIR / "s4_3g_ignition_regional_graph_variant_recall5.csv")
    pd.DataFrame(
        local_matrix,
        index=IGNITION_LOCAL_VARIANT_ORDER,
        columns=IGNITION_VARIANT_HORIZON_LABELS,
    ).to_csv(DATA_OUTDIR / "s4_3h_ignition_local_k150_variant_hit5.csv")

    return {
        "regional_matrix": regional_matrix,
        "local_matrix": local_matrix,
    }


def _draw_variant_horizon_heatmap(
    data: np.ndarray,
    *,
    row_labels: list[str],
    x_labels: list[str],
    stem: str,
    colorbar_label: str,
    cmap: str = "YlGn",
    vmin: float = 0.0,
    vmax: float | None = None,
    row_styles: dict[str, dict[str, str]] | None = None,
) -> None:
    fig_h = max(4.1, 0.42 * len(row_labels) + 0.95)
    fig, ax = plt.subplots(figsize=(7.0, fig_h))
    masked = np.ma.masked_invalid(data)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("#F2F2F2")
    use_vmax = vmax if vmax is not None else _variant_vmax(data)
    im = ax.imshow(masked, aspect="auto", cmap=cmap_obj, vmin=vmin, vmax=use_vmax)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_xticks(np.arange(len(x_labels)), x_labels)
    ax.tick_params(axis="x", labelsize=10.0, pad=1, length=0, colors="#3A3A3A")
    ax.tick_params(axis="y", pad=5, length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    if row_styles:
        _style_named_ticks(ax, row_styles)
    for j in range(data.shape[1]):
        col = data[:, j]
        if not np.isfinite(col).any():
            continue
        i = int(np.nanargmax(col))
        ax.scatter(j, i, s=28, c="white", edgecolors="black", linewidths=0.55, zorder=3)
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    cbar.ax.tick_params(labelsize=10.0, length=0)
    cbar.ax.set_ylabel(colorbar_label, rotation=270, labelpad=12, fontsize=11.0)
    fig.tight_layout(pad=0.28)
    save_figure(fig, stem)
    plt.close(fig)


def _draw_variant_grouped_heatmap(
    data: np.ndarray,
    *,
    row_labels: list[str],
    bottom_labels: list[str],
    top_labels: list[str],
    group_size: int,
    stem: str,
    colorbar_label: str,
    cmap: str = "YlGn",
    vmin: float = 0.0,
    vmax: float | None = None,
    row_styles: dict[str, dict[str, str]] | None = None,
) -> None:
    fig_h = max(4.2, 0.42 * len(row_labels) + 0.95)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))
    masked = np.ma.masked_invalid(data)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("#F2F2F2")
    use_vmax = vmax if vmax is not None else _variant_vmax(data)
    im = ax.imshow(masked, aspect="auto", cmap=cmap_obj, vmin=vmin, vmax=use_vmax)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.set_xticks(np.arange(len(bottom_labels)), bottom_labels)
    ax.tick_params(axis="x", labelsize=9.5, pad=1, length=0, colors="#3A3A3A")
    ax.tick_params(axis="y", pad=5, length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    _add_horizon_top_axis(ax, group_size=group_size, labels=top_labels)
    for boundary in range(group_size - 1, len(bottom_labels), group_size):
        ax.axvline(boundary + 0.5, color="white", linewidth=1.7)
    if row_styles:
        _style_named_ticks(ax, row_styles)
    for j in range(data.shape[1]):
        col = data[:, j]
        if not np.isfinite(col).any():
            continue
        i = int(np.nanargmax(col))
        ax.scatter(j, i, s=28, c="white", edgecolors="black", linewidths=0.55, zorder=3)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    cbar.ax.tick_params(labelsize=10.0, length=0)
    cbar.ax.set_ylabel(colorbar_label, rotation=270, labelpad=12, fontsize=11.0)
    fig.tight_layout(pad=0.28)
    save_figure(fig, stem)
    plt.close(fig)


def write_manifest() -> None:
    manifest = OUTDIR / "results_figure_manifest.md"
    manifest.write_text(
        "\n".join(
            [
                "# ESPR Results Figures v2",
                "",
                "Figures are exported as single-panel assets with no in-figure panel labels or titles.",
                "Panel identity and caption context are intended to be supplied in LaTeX.",
                "",
                "## 4.1 Final End-to-End Pipeline Results",
                "- `s4_1a_failure_stagea_precision5_selected`",
                "- `s4_1b_failure_stageb_hit5_selected`",
                "- `s4_1c_ignition_stagea_recall5_selected`",
                "- `s4_1d_ignition_survival_selected`",
                "- `s4_1e_failure_selected_metric_gap_heatmap`",
                "- `s4_1f_ignition_selected_metric_gap_heatmap`",
                "",
                "## 4.2 Regional Screening Benchmark Across Model Families",
                "- main figures: `s4_2a_failure_allres_pr_auc_benchmark`, `s4_2b_ignition_allres_recall5_benchmark`",
                "- supporting figures: `s4_2a_failure_k50_metric_benchmark`, `s4_2b_ignition_k50_metric_benchmark`",
                "- accompanying numeric tables are generated in `espr_results_tables_v1/`",
                "",
                "## 4.3 Ablation and Variant Analysis",
                "### 4.3.1 Feature Augmentation Ablation",
                "- `s4_3a_failure_pr_auc_feature_ablation_delta`",
                "- `s4_3b_ignition_recall5_feature_ablation_delta`",
                "- `s4_3c_failure_stageb_hit5_feature_ablation_delta`",
                "- `s4_3d_ignition_survival_feature_ablation_delta`",
                "### 4.3.2 Graph and Pipeline Variant Analysis",
                "- `s4_3e_failure_hierarchy_variant_hit10`",
                "- `s4_3f_failure_local_k150_variant_hit5`",
                "- `s4_3g_ignition_regional_graph_variant_recall5`",
                "- `s4_3h_ignition_local_k150_variant_hit5`",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    setup_style()
    ensure_dirs()
    failure_broad, ignition_broad, failure_pipeline, ignition_pipeline = load_results()

    selected = make_selected_pipeline_plot_data(failure_pipeline, ignition_pipeline)
    _plot_selected_lines(
        selected["failure_stagea"],
        pipeline_to_model={"graph": "mgnn", "baseline": "balanced_rf"},
        y_label="Stage A Precision@5",
        stem="s4_1a_failure_stagea_precision5_selected",
    )
    _plot_selected_lines(
        selected["failure_stageb"],
        pipeline_to_model={"graph": "mgnn", "baseline": "balanced_rf"},
        y_label="Stage B Hit@5",
        stem="s4_1b_failure_stageb_hit5_selected",
    )
    _plot_selected_lines(
        selected["ignition_stagea"],
        pipeline_to_model={"graph": "mgnn_hier", "baseline": "cnn"},
        y_label="Stage A Recall@5",
        stem="s4_1c_ignition_stagea_recall5_selected",
    )
    _plot_selected_lines(
        selected["ignition_survival"],
        pipeline_to_model={"graph": "mgnn_hier", "baseline": "cnn"},
        y_label="Survival@A",
        stem="s4_1d_ignition_survival_selected",
    )
    failure_gap_matrix, failure_gap_table = make_section41_metric_gap_data(
        failure_pipeline,
        task_name="failure",
        selection_metric="stage_b_hit@5",
    )
    ignition_gap_matrix, ignition_gap_table = make_section41_metric_gap_data(
        ignition_pipeline,
        task_name="ignition",
        selection_metric="stage_b_stage_a_survival_rate",
    )
    _draw_section41_metric_gap_heatmap(
        failure_gap_matrix,
        row_labels=failure_gap_table["metric_label"].drop_duplicates().tolist(),
        stem="s4_1e_failure_selected_metric_gap_heatmap",
    )
    _draw_section41_metric_gap_heatmap(
        ignition_gap_matrix,
        row_labels=ignition_gap_table["metric_label"].drop_duplicates().tolist(),
        stem="s4_1f_ignition_selected_metric_gap_heatmap",
    )

    context = make_benchmark_context_data(failure_broad, ignition_broad)
    _draw_benchmark_heatmap(
        context["failure_best"],
        cmap="YlGn",
        vmin=0.15,
        vmax=1.0,
        colorbar_label="PR-AUC",
        stem="s4_2a_failure_allres_pr_auc_benchmark",
    )
    _draw_benchmark_heatmap(
        context["ignition_best"],
        cmap="YlOrBr",
        vmin=0.0,
        vmax=0.38,
        colorbar_label="Recall@5",
        stem="s4_2b_ignition_allres_recall5_benchmark",
    )
    frontier = make_section42_frontier_data(context)
    _draw_frontier_benchmark_heatmap(
        frontier["failure_frontier"],
        frontier["failure_labels"],
        cmap="YlGn",
        vmin=0.02,
        vmax=1.0,
        colorbar_label="PR-AUC",
        stem="s4_2a_failure_allres_frontier_pr_auc",
    )
    _draw_frontier_benchmark_heatmap(
        frontier["ignition_frontier"],
        frontier["ignition_labels"],
        cmap="YlOrBr",
        vmin=0.0,
        vmax=0.45,
        colorbar_label="Recall@5",
        stem="s4_2b_ignition_allres_frontier_recall5",
    )

    section42 = make_section42_metric_benchmark_data(failure_broad, ignition_broad)
    _draw_k50_metric_benchmark_heatmap(
        section42["failure_matrix"],
        metrics=SECTION42_FAILURE_METRICS,
        colorbar_label="Failure score",
        stem="s4_2a_failure_k50_metric_benchmark",
    )
    _draw_k50_metric_benchmark_heatmap(
        section42["ignition_matrix"],
        metrics=SECTION42_IGNITION_METRICS,
        colorbar_label="Ignition score",
        stem="s4_2b_ignition_k50_metric_benchmark",
    )

    ablation = make_ablation_data(
        failure_broad, ignition_broad, failure_pipeline, ignition_pipeline
    )
    _draw_delta_heatmap(
        ablation["failure_pr_auc_delta"],
        row_labels=[MODEL_LABELS[k] for k in MODEL_ORDER],
        x_labels=[str(k) for _h in HORIZON_ORDER for k in K_ORDER],
        y_label="Model family",
        x_label="Coarse resolution K within horizon",
        stem="s4_3a_failure_pr_auc_feature_ablation_delta",
    )
    _draw_delta_heatmap(
        ablation["ignition_recall_delta"],
        row_labels=[MODEL_LABELS[k] for k in MODEL_ORDER],
        x_labels=[str(k) for _h in HORIZON_ORDER for k in K_ORDER],
        y_label="Model family",
        x_label="Coarse resolution K within horizon",
        stem="s4_3b_ignition_recall5_feature_ablation_delta",
    )
    _draw_delta_heatmap(
        ablation["failure_stageb_delta"],
        row_labels=["Graph", "Baseline"],
        x_labels=HORIZON_LABELS,
        y_label="Selected pipeline",
        x_label="Forecast horizon",
        stem="s4_3c_failure_stageb_hit5_feature_ablation_delta",
        annotate=True,
    )
    _draw_delta_heatmap(
        ablation["ignition_survival_delta"],
        row_labels=["Graph", "Baseline"],
        x_labels=HORIZON_LABELS,
        y_label="Selected pipeline",
        x_label="Forecast horizon",
        stem="s4_3d_ignition_survival_feature_ablation_delta",
        annotate=True,
    )

    failure_variants = make_failure_variant_data()
    _draw_variant_horizon_heatmap(
        failure_variants["hierarchy_matrix"],
        row_labels=FAILURE_HIER_STAGE_ORDER,
        x_labels=HORIZON_LABELS,
        stem="s4_3e_failure_hierarchy_variant_hit10",
        colorbar_label="Node Hit@10",
        cmap="YlGn",
        vmin=0.0,
        vmax=0.32,
        row_styles=FAILURE_HIER_STAGE_LABEL_STYLES,
    )
    _draw_variant_horizon_heatmap(
        failure_variants["local_matrix"],
        row_labels=FAILURE_LOCAL_VARIANT_ORDER,
        x_labels=HORIZON_LABELS,
        stem="s4_3f_failure_local_k150_variant_hit5",
        colorbar_label="Local Hit@5",
        cmap="YlGn",
        vmin=0.0,
        vmax=0.95,
        row_styles=FAILURE_LOCAL_LABEL_STYLES,
    )

    ignition_variants = make_ignition_variant_data()
    _draw_variant_grouped_heatmap(
        ignition_variants["regional_matrix"],
        row_labels=IGNITION_REGIONAL_VARIANT_ORDER,
        bottom_labels=["10", "50"] * len(IGNITION_VARIANT_HORIZON_ORDER),
        top_labels=IGNITION_VARIANT_HORIZON_LABELS,
        group_size=2,
        stem="s4_3g_ignition_regional_graph_variant_recall5",
        colorbar_label="Recall@5",
        cmap="YlOrBr",
        vmin=0.0,
        vmax=0.38,
        row_styles=IGNITION_REGIONAL_LABEL_STYLES,
    )
    _draw_variant_horizon_heatmap(
        ignition_variants["local_matrix"],
        row_labels=IGNITION_LOCAL_VARIANT_ORDER,
        x_labels=IGNITION_VARIANT_HORIZON_LABELS,
        stem="s4_3h_ignition_local_k150_variant_hit5",
        colorbar_label="Local Hit@5",
        cmap="YlOrBr",
        vmin=0.0,
        vmax=0.20,
        row_styles=IGNITION_LOCAL_LABEL_STYLES,
    )

    write_manifest()
    print(OUTDIR)


if __name__ == "__main__":
    main()
