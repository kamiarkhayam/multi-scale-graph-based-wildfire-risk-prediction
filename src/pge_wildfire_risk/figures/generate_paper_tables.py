"""Generate the main comparison tables used in the paper."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from repo_paths import analysis_root

ANALYSIS = analysis_root()
BASE = ANALYSIS.parent
OUTDIR = ANALYSIS / "espr_results_tables_v1"
DATA_OUTDIR = OUTDIR / "table_data"

FAILURE_BROAD = ANALYSIS / "failure_temporal_hourly_compare_long.csv"
IGNITION_BROAD = ANALYSIS / "ignition_feature_engineered_compare_long.csv"

HORIZON_ORDER = [1, 3, 7, 14, 30]
HORIZON_LABELS = ["1 d", "3 d", "7 d", "14 d", "30 d"]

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

ROW_GROUPS = [
    ("Graph models", ["mgnn_hier", "mgnn"]),
    ("Neural non-graph baselines", ["cnn", "mlp"]),
    ("Tree ensemble baselines", ["balanced_rf", "catboost", "ngboost", "xgboost"]),
]


def ensure_dirs() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    DATA_OUTDIR.mkdir(parents=True, exist_ok=True)


def _failure_best_table(df: pd.DataFrame, k_value: int, metrics: list[str]) -> pd.DataFrame:
    pieces = []
    for metric in metrics:
        sub = df[(df["k_value"] == k_value) & (df["metric"] == metric)].copy()
        piv = (
            sub.pivot_table(
                index=["model_label", "horizon_days"],
                columns="dataset_variant",
                values="value",
                aggfunc="mean",
            )
            .reset_index()
        )
        piv["best_value"] = piv[["original", "augmented"]].max(axis=1)
        best = piv.pivot_table(
            index="model_label",
            columns="horizon_days",
            values="best_value",
            aggfunc="mean",
        ).reindex(index=MODEL_ORDER, columns=HORIZON_ORDER)
        best.columns = pd.MultiIndex.from_product([[metric], HORIZON_ORDER])
        pieces.append(best)
    return pd.concat(pieces, axis=1)


def _ignition_best_table(df: pd.DataFrame, k_value: int, metrics: list[str]) -> pd.DataFrame:
    pieces = []
    for metric in metrics:
        sub = df[(df["k_value"] == k_value) & (df["metric"] == metric)].copy()
        sub["best_value"] = sub[["original", "augmented"]].max(axis=1)
        best = sub.pivot_table(
            index="model_label",
            columns="horizon_days",
            values="best_value",
            aggfunc="mean",
        ).reindex(index=MODEL_ORDER, columns=HORIZON_ORDER)
        best.columns = pd.MultiIndex.from_product([[metric], HORIZON_ORDER])
        pieces.append(best)
    return pd.concat(pieces, axis=1)


def _latex_model_label(model: str, *, selected: set[str]) -> str:
    mapping = {
        "mgnn_hier": "Hierarchical MGNN",
        "mgnn": "MGNN ensemble",
        "cnn": "CNN",
        "mlp": "MLP",
        "balanced_rf": "Balanced RF",
        "catboost": "CatBoost",
        "ngboost": "NGBoost",
        "xgboost": "XGBoost",
    }
    label = mapping[model]
    if model in selected:
        label += r"$^{*}$"
    return label


def _metric_header(metric: str) -> str:
    mapping = {
        "pr_auc": "PR-AUC",
        "precision@5": "Prec@5",
        "hit@5": "Hit@5",
        "recall@5": "Recall@5",
    }
    return mapping[metric]


def _format_cell(value: float, is_best: bool) -> str:
    text = f"{value * 100:.1f}"
    return rf"\textbf{{{text}}}" if is_best else text


def _build_table_body(df: pd.DataFrame, metrics: list[str], selected_models: set[str]) -> str:
    lines: list[str] = []
    for group_idx, (group_name, models) in enumerate(ROW_GROUPS):
        lines.append(
            rf"\multicolumn{{{1 + len(HORIZON_ORDER) * len(metrics)}}}{{l}}{{\emph{{{group_name}}}}} \\"
        )
        for model in models:
            cells = [_latex_model_label(model, selected=selected_models)]
            for horizon in HORIZON_ORDER:
                for metric in metrics:
                    series = df[(metric, horizon)]
                    value = float(series.loc[model])
                    max_value = float(series.max())
                    is_best = abs(value - max_value) <= 1e-12
                    cells.append(_format_cell(value, is_best))
            lines.append(" & ".join(cells) + r" \\")
        if group_idx < len(ROW_GROUPS) - 1:
            lines.append(r"\addlinespace[2pt]")
    return "\n".join(lines)


def _build_latex_table(
    *,
    label: str,
    caption: str,
    metrics: list[str],
    data: pd.DataFrame,
    selected_models: set[str],
) -> str:
    n_value_cols = len(HORIZON_ORDER) * len(metrics)
    col_spec = "l" + "r" * n_value_cols
    horizon_groups = []
    cmidrules = []
    start = 2
    for horizon_label in HORIZON_LABELS:
        end = start + len(metrics) - 1
        horizon_groups.append(rf"\multicolumn{{{len(metrics)}}}{{c}}{{{horizon_label}}}")
        cmidrules.append(rf"\cmidrule(lr){{{start}-{end}}}")
        start = end + 1
    metric_row = "Model family"
    for _ in HORIZON_ORDER:
        for metric in metrics:
            metric_row += " & " + _metric_header(metric)

    body = _build_table_body(data, metrics, selected_models)
    note = (
        r"\item Values are reported as percentages. Each entry shows the better of the original and "
        r"feature-engineered variants for the displayed model, horizon, and metric."
    )
    note2 = r"\item $^{*}$ Retained Stage A screeners in the final end-to-end pipelines."

    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\renewcommand{\arraystretch}{1.12}",
            r"\begin{threeparttable}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            " & " + " & ".join(horizon_groups) + r" \\",
            "\n".join(cmidrules),
            metric_row + r" \\",
            r"\midrule",
            body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]",
            r"\footnotesize",
            note,
            note2,
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table*}",
        ]
    )


def main() -> None:
    ensure_dirs()
    failure = pd.read_csv(FAILURE_BROAD)
    ignition = pd.read_csv(IGNITION_BROAD)

    failure_metrics = ["pr_auc", "precision@5", "hit@5"]
    ignition_metrics = ["recall@5", "precision@5", "hit@5"]

    failure_k50 = _failure_best_table(failure, k_value=50, metrics=failure_metrics)
    ignition_k50 = _ignition_best_table(ignition, k_value=50, metrics=ignition_metrics)

    failure_k50.to_csv(DATA_OUTDIR / "failure_regional_benchmark_k50_best_variant.csv")
    ignition_k50.to_csv(DATA_OUTDIR / "ignition_regional_benchmark_k50_best_variant.csv")

    failure_tex = _build_latex_table(
        label="tab:failure_regional_benchmark_k50",
        caption=(
            "Failure regional screening benchmark at the retained coarse resolution $K=50$. "
            "Columns report the primary ranking and screening metrics used to compare model families."
        ),
        metrics=failure_metrics,
        data=failure_k50,
        selected_models={"mgnn", "balanced_rf"},
    )
    ignition_tex = _build_latex_table(
        label="tab:ignition_regional_benchmark_k50",
        caption=(
            "Ignition regional screening benchmark at the retained coarse resolution $K=50$. "
            "Columns report the recall-oriented and shortlist-quality metrics used to compare model families."
        ),
        metrics=ignition_metrics,
        data=ignition_k50,
        selected_models={"mgnn_hier", "cnn"},
    )

    (OUTDIR / "s4_2_failure_regional_benchmark_k50.tex").write_text(failure_tex, encoding="utf-8")
    (OUTDIR / "s4_2_ignition_regional_benchmark_k50.tex").write_text(ignition_tex, encoding="utf-8")
    (OUTDIR / "s4_2_regional_benchmark_tables.tex").write_text(
        failure_tex + "\n\n" + ignition_tex + "\n",
        encoding="utf-8",
    )
    print(OUTDIR)


if __name__ == "__main__":
    main()
