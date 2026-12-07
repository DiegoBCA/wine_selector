"""Publication-quality Matplotlib/Seaborn figure generators for reports."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from wine_selector.config import PipelineConfig

sns.set_theme(style="whitegrid", context="notebook")

QUALITY_PALETTE = {0: "#4c72b0", 1: "#dd8452"}
MODEL_PALETTE = [
    "#7f7f7f",  # Dummy
    "#8c564b",  # Logistic Regression
    "#1f77b4",  # RF Full
    "#17becf",  # RF PCA
    "#d62728",  # SVC Full
    "#ff7f0e",  # SVC PCA
]


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_class_distribution(
    y_raw: pd.Series,
    y_bin: pd.Series,
    figures_dir: Path,
) -> Path:
    """Plot raw 0-10 quality scores alongside the binarized class balance."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    score_counts = y_raw.value_counts().sort_index()
    bar_colors = [QUALITY_PALETTE[1] if s >= 7 else QUALITY_PALETTE[0] for s in score_counts.index]
    bars = axes[0].bar(score_counts.index.astype(str), score_counts.values, color=bar_colors)
    axes[0].axvline(x=3.5, color="#c44e52", linestyle="--", linewidth=1.5, label="Threshold (>= 7)")
    # Position cutoff line precisely between score 6 and 7 regardless of present scores
    scores_list = list(score_counts.index)
    if 6 in scores_list and 7 in scores_list:
        cutoff_x = (scores_list.index(6) + scores_list.index(7)) / 2.0
        axes[0].lines[-1].set_xdata([cutoff_x, cutoff_x])
    for bar in bars:
        height = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 40,
            f"{int(height):,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_title("Raw UCI Wine Quality Score Distribution")
    axes[0].set_xlabel("Quality Score")
    axes[0].set_ylabel("Number of Wines")
    axes[0].set_ylim(0, score_counts.max() * 1.15)
    axes[0].legend(loc="upper right")

    bin_counts = y_bin.value_counts().reindex([0, 1], fill_value=0)
    labels = ["Standard (< 7)", "Good (>= 7)"]
    bin_bars = axes[1].bar(
        labels,
        bin_counts.values,
        color=[QUALITY_PALETTE[0], QUALITY_PALETTE[1]],
        width=0.55,
    )
    total = len(y_bin)
    for bar in bin_bars:
        height = bar.get_height()
        pct = 100.0 * height / total if total else 0.0
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 80,
            f"{int(height):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[1].set_title("Binarized Target Distribution (Class Imbalance)")
    axes[1].set_ylabel("Number of Wines")
    axes[1].set_ylim(0, bin_counts.max() * 1.2)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "class_distribution.png")


def plot_pca_tsne(
    dr_results: dict[str, Any],
    y_train: pd.Series,
    figures_dir: Path,
) -> Path:
    """Plot PCA cumulative variance curve, 2D PCA projection, and 2D t-SNE projection."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    cum_var = dr_results["cumulative_ratios"] * 100.0
    comps = np.arange(1, len(cum_var) + 1)
    n_95 = dr_results["summary"]["pca_95_components"]
    var_95 = dr_results["summary"]["pca_95_cumulative_variance"] * 100.0

    axes[0].plot(comps, cum_var, marker="o", linewidth=2, color="#1f77b4")
    axes[0].axhline(95.0, color="#d62728", linestyle="--", linewidth=1.3, label="95% Variance Threshold")
    axes[0].axvline(n_95, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"{n_95} Components ({var_95:.1f}%)")
    axes[0].scatter([n_95], [var_95], color="#2ca02c", s=70, zorder=5)
    axes[0].set_title("PCA Cumulative Explained Variance")
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Variance (%)")
    axes[0].set_xticks(comps)
    axes[0].set_ylim(20, 103)
    axes[0].legend(loc="lower right", fontsize=9)

    X_pca_2d = dr_results["X_pca_2d"]
    y_arr = y_train.to_numpy()
    for label, name in [(0, "Standard (0)"), (1, "Good (1)")]:
        mask = y_arr == label
        axes[1].scatter(
            X_pca_2d[mask, 0],
            X_pca_2d[mask, 1],
            s=14,
            alpha=0.45,
            color=QUALITY_PALETTE[label],
            label=name,
        )
    pc1_pct = dr_results["summary"]["pca_2d_pc1_variance"] * 100.0
    pc2_pct = dr_results["summary"]["pca_2d_pc2_variance"] * 100.0
    axes[1].set_title(f"2D PCA Projection ({pc1_pct + pc2_pct:.1f}% Variance)")
    axes[1].set_xlabel(f"PC1 ({pc1_pct:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({pc2_pct:.1f}%)")
    axes[1].legend(loc="upper right", markerscale=1.8)

    X_tsne_2d = dr_results["X_tsne_2d"]
    y_tsne = dr_results["y_tsne_sample"]
    for label, name in [(0, "Standard (0)"), (1, "Good (1)")]:
        mask = y_tsne == label
        axes[2].scatter(
            X_tsne_2d[mask, 0],
            X_tsne_2d[mask, 1],
            s=18,
            alpha=0.6,
            color=QUALITY_PALETTE[label],
            label=name,
        )
    n_tsne = dr_results["summary"]["tsne_sample_size"]
    axes[2].set_title(f"2D t-SNE Projection (n = {n_tsne:,} stratified)")
    axes[2].set_xlabel("t-SNE Dimension 1")
    axes[2].set_ylabel("t-SNE Dimension 2")
    axes[2].legend(loc="upper right", markerscale=1.6)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "pca_tsne_projection.png")


def plot_kmeans_analysis(
    kmeans_results: dict[str, Any],
    X_pca_2d: np.ndarray,
    figures_dir: Path,
) -> Path:
    """Plot K-Means silhouette sweep, K=2 clusters in PCA space, and contingency matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    sweep = kmeans_results["summary"]["k_sweep"]
    ks = [rec["k"] for rec in sweep]
    sils = [rec["silhouette_score"] for rec in sweep]

    axes[0].plot(ks, sils, marker="o", linewidth=2, color="#9467bd")
    for k_val, sil_val in zip(ks, sils):
        axes[0].text(k_val, sil_val + 0.008, f"{sil_val:.3f}", ha="center", fontsize=9)
    axes[0].set_title("K-Means Silhouette Score vs. K")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].set_xticks(ks)
    axes[0].set_ylim(min(sils) - 0.04, max(sils) + 0.04)

    clusters = kmeans_results["clusters_k2"]
    cluster_colors = {0: "#2ca02c", 1: "#9467bd"}
    for cl in sorted(np.unique(clusters)):
        mask = clusters == cl
        axes[1].scatter(
            X_pca_2d[mask, 0],
            X_pca_2d[mask, 1],
            s=14,
            alpha=0.5,
            color=cluster_colors.get(int(cl), "#333333"),
            label=f"Cluster {cl}",
        )
    axes[1].set_title("K-Means (K=2) Clusters in 2D PCA Space")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(loc="upper right", markerscale=1.8)

    cont_df = kmeans_results["contingency_df"].copy()
    cont_df.index = ["Standard (0)" if i == 0 else "Good (1)" for i in cont_df.index]
    cont_df.columns = [f"Cluster {c}" for c in cont_df.columns]
    ari = kmeans_results["summary"]["k2_ari_vs_quality"]
    nmi = kmeans_results["summary"]["k2_nmi_vs_quality"]

    sns.heatmap(
        cont_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=axes[2],
        annot_kws={"size": 12, "weight": "bold"},
    )
    axes[2].set_title(f"Contingency vs. Quality\n(ARI={ari:.3f}, NMI={nmi:.3f})")
    axes[2].set_xlabel("K-Means Cluster")
    axes[2].set_ylabel("Actual Quality Label")

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "kmeans_clustering.png")


def plot_model_comparison(summary_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot grouped bar chart comparing Accuracy, F1 (Good), ROC-AUC, and PR-AUC."""
    metrics = ["accuracy", "f1_good", "roc_auc", "pr_auc"]
    metric_labels = ["Accuracy", "F1 (Good)", "ROC-AUC", "PR-AUC"]

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(summary_df))
    width = 0.19
    bar_colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]

    for idx, (col, label, color) in enumerate(zip(metrics, metric_labels, bar_colors)):
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, summary_df[col], width=width, label=label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax.set_title("Held-Out Test Performance Across All Models", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["model"], rotation=15, ha="right")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper left", ncol=4, frameon=True)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "model_comparison.png")


def plot_roc_pr_curves(
    curve_data: dict[str, dict[str, Any]],
    positive_prevalence: float,
    figures_dir: Path,
) -> Path:
    """Plot ROC and Precision-Recall curves across all evaluated models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for (name, data), color in zip(curve_data.items(), MODEL_PALETTE):
        linestyle = "--" if "Dummy" in name or "Logistic" in name else "-"
        axes[0].plot(
            data["fpr"],
            data["tpr"],
            label=f"{name} (AUC = {data['roc_auc']:.3f})",
            color=color,
            linestyle=linestyle,
            linewidth=2,
        )
        axes[1].plot(
            data["recall_curve"],
            data["precision_curve"],
            label=f"{name} (AP = {data['pr_auc']:.3f})",
            color=color,
            linestyle=linestyle,
            linewidth=2,
        )

    axes[0].plot([0, 1], [0, 1], color="#333333", linestyle=":", linewidth=1.2, label="Chance (AUC = 0.500)")
    axes[0].set_title("ROC Curves (Held-Out Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].axhline(
        positive_prevalence,
        color="#333333",
        linestyle=":",
        linewidth=1.2,
        label=f"Baseline Prevalence (AP = {positive_prevalence:.3f})",
    )
    axes[1].set_title("Precision-Recall Curves (Held-Out Test Set)")
    axes[1].set_xlabel("Recall (Good Quality)")
    axes[1].set_ylabel("Precision (Good Quality)")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "roc_pr_curves.png")


def plot_confusion_matrices(
    confusion_matrices: dict[str, np.ndarray],
    figures_dir: Path,
) -> Path:
    """Plot 2x2 grid of confusion matrices for RF and SVC (Full vs. PCA 95%)."""
    target_models = [
        "Random Forest (Full)",
        "Random Forest (PCA 95%)",
        "SVC (Full)",
        "SVC (PCA 95%)",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    class_labels = ["Standard (0)", "Good (1)"]

    for ax, model_name in zip(axes.ravel(), target_models):
        cm = confusion_matrices[model_name]
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0
        annot = np.array(
            [[f"{cm[i, j]:,}\n({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=class_labels,
            yticklabels=class_labels,
            ax=ax,
            annot_kws={"size": 11, "weight": "bold"},
        )
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle("Confusion Matrices: Full Features vs. PCA 95% (Test Set, n=1,300)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, figures_dir / "confusion_matrices.png")


def plot_feature_importance(
    feature_importances: list[dict[str, Any]],
    figures_dir: Path,
) -> Path:
    """Plot horizontal bar chart of Random Forest (Full) feature importances."""
    df_imp = pd.DataFrame(feature_importances).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(df_imp["feature"], df_imp["importance"], color="#1f77b4")
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 0.003,
            bar.get_y() + bar.get_height() / 2.0,
            f"{w:.4f}",
            va="center",
            fontsize=9,
        )

    ax.set_title("Random Forest (Full) Physicochemical Feature Importance", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Decrease in Impurity (Gini Importance)")
    ax.set_xlim(0, df_imp["importance"].max() * 1.18)

    fig.tight_layout()
    return _save_fig(fig, figures_dir / "feature_importance.png")


def generate_all_plots(
    y_raw: pd.Series,
    y_bin: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    dr_results: dict[str, Any],
    kmeans_results: dict[str, Any],
    eval_results: dict[str, Any],
    config: PipelineConfig,
) -> list[Path]:
    """Generate and save all 7 report figures."""
    prevalence = float((y_test == 1).mean())
    return [
        plot_class_distribution(y_raw, y_bin, config.figures_dir),
        plot_pca_tsne(dr_results, y_train, config.figures_dir),
        plot_kmeans_analysis(kmeans_results, dr_results["X_pca_2d"], config.figures_dir),
        plot_model_comparison(eval_results["summary_df"], config.figures_dir),
        plot_roc_pr_curves(eval_results["curve_data"], prevalence, config.figures_dir),
        plot_confusion_matrices(eval_results["confusion_matrices"], config.figures_dir),
        plot_feature_importance(eval_results["feature_importances"], config.figures_dir),
    ]
