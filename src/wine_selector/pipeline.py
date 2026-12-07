"""End-to-end orchestration pipeline for Wine Quality Selector."""

import json
from typing import Any

from wine_selector.analysis import run_dimensionality_reduction, run_kmeans_analysis
from wine_selector.config import PipelineConfig
from wine_selector.data import (
    audit_dataset,
    binarize_quality,
    load_wine_quality_data,
    split_data,
)
from wine_selector.modeling import evaluate_models
from wine_selector.visualization import generate_all_plots


def run_pipeline(
    config: PipelineConfig | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute data loading, audit, DR, clustering, modeling, and artifact export."""
    cfg = config or PipelineConfig()
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    X, y_raw, wine_color = load_wine_quality_data(cfg)
    y_bin = binarize_quality(y_raw, threshold=cfg.quality_threshold)
    audit = audit_dataset(X, y_raw, y_bin)

    split = split_data(X, y_bin, wine_color, cfg)
    dr_results = run_dimensionality_reduction(split.X_train, split.y_train, cfg)
    kmeans_results = run_kmeans_analysis(
        dr_results["X_train_scaled"],
        split.y_train,
        split.color_train,
        cfg,
    )
    eval_results = evaluate_models(split, cfg)

    figure_paths: list[str] = []
    if generate_plots:
        paths = generate_all_plots(
            y_raw=y_raw,
            y_bin=y_bin,
            y_train=split.y_train,
            y_test=split.y_test,
            dr_results=dr_results,
            kmeans_results=kmeans_results,
            eval_results=eval_results,
            config=cfg,
        )
        figure_paths = [str(p) for p in paths]

    metrics_payload: dict[str, Any] = {
        "config": {
            "uci_dataset_id": cfg.uci_dataset_id,
            "quality_threshold": cfg.quality_threshold,
            "test_size": cfg.test_size,
            "random_state": cfg.random_state,
            "pca_variance_threshold": cfg.pca_variance_threshold,
            "cv_folds": cfg.cv_folds,
        },
        "dataset_audit": audit,
        "split": {
            "train_samples": int(len(split.X_train)),
            "test_samples": int(len(split.X_test)),
            "train_good_count": int((split.y_train == 1).sum()),
            "test_good_count": int((split.y_test == 1).sum()),
        },
        "dimensionality_reduction": dr_results["summary"],
        "kmeans_clustering": kmeans_results["summary"],
        "models": eval_results["rows"],
        "feature_importances": eval_results["feature_importances"],
        "figures": figure_paths,
    }

    metrics_path = cfg.reports_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    csv_path = cfg.reports_dir / "model_comparison.csv"
    eval_results["summary_df"].to_csv(csv_path, index=False)

    display_cols = [
        "model",
        "accuracy",
        "precision_good",
        "recall_good",
        "f1_good",
        "f1_macro",
        "roc_auc",
        "pr_auc",
        "cv_roc_auc_mean",
        "train_time_sec",
    ]
    print("\n=== Wine Quality Selector: Model Comparison (Held-Out Test Set) ===")
    print(eval_results["summary_df"][display_cols].to_string(index=False))
    print(f"\nSaved metrics JSON: {metrics_path}")
    print(f"Saved comparison CSV: {csv_path}")
    if figure_paths:
        print(f"Saved {len(figure_paths)} figures in: {cfg.figures_dir}")

    return metrics_payload
