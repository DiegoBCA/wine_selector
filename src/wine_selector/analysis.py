"""Dimensionality reduction (PCA, t-SNE) and unsupervised K-Means analysis."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from wine_selector.config import PipelineConfig


def run_dimensionality_reduction(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: PipelineConfig,
) -> dict[str, Any]:
    """Fit StandardScaler, PCA (full, 2D, 95%), and stratified 2D t-SNE on training data."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    pca_full = PCA(random_state=config.random_state)
    X_pca_full = pca_full.fit_transform(X_train_scaled)
    explained_ratios = pca_full.explained_variance_ratio_
    cumulative_ratios = np.cumsum(explained_ratios)

    X_pca_2d = X_pca_full[:, :2]
    pc1_var = float(explained_ratios[0])
    pc2_var = float(explained_ratios[1])
    pca_2d_var = float(cumulative_ratios[1])

    pca_95 = PCA(n_components=config.pca_variance_threshold, random_state=config.random_state)
    X_train_pca_95 = pca_95.fit_transform(X_train_scaled)
    n_components_95 = int(X_train_pca_95.shape[1])
    pca_95_var = float(pca_95.explained_variance_ratio_.sum())

    sample_size = min(config.tsne_sample_size, len(X_train_scaled))
    if sample_size < len(X_train_scaled):
        X_tsne_sample, _, y_tsne_sample, _ = train_test_split(
            X_train_scaled,
            y_train.to_numpy(),
            train_size=sample_size,
            stratify=y_train.to_numpy(),
            random_state=config.random_state,
        )
    else:
        X_tsne_sample = X_train_scaled
        y_tsne_sample = y_train.to_numpy()

    perplexity = min(config.tsne_perplexity, max(5, (sample_size - 1) // 3))
    tsne = TSNE(
        n_components=2,
        random_state=config.random_state,
        perplexity=perplexity,
        max_iter=config.tsne_max_iter,
        init="pca",
        learning_rate="auto",
    )
    X_tsne_2d = tsne.fit_transform(X_tsne_sample)

    summary = {
        "original_features": int(X_train.shape[1]),
        "pca_2d_pc1_variance": round(pc1_var, 4),
        "pca_2d_pc2_variance": round(pc2_var, 4),
        "pca_2d_cumulative_variance": round(pca_2d_var, 4),
        "pca_95_components": n_components_95,
        "pca_95_cumulative_variance": round(pca_95_var, 4),
        "explained_variance_ratio": [round(float(v), 4) for v in explained_ratios],
        "cumulative_variance_ratio": [round(float(v), 4) for v in cumulative_ratios],
        "tsne_sample_size": int(sample_size),
        "tsne_perplexity": int(perplexity),
        "tsne_max_iter": int(config.tsne_max_iter),
    }

    return {
        "X_train_scaled": X_train_scaled,
        "X_pca_2d": X_pca_2d,
        "X_tsne_2d": X_tsne_2d,
        "y_tsne_sample": y_tsne_sample,
        "cumulative_ratios": cumulative_ratios,
        "summary": summary,
    }


def _cluster_purity(contingency: pd.DataFrame) -> float:
    """Compute cluster purity from a contingency table (rows=labels, cols=clusters)."""
    total = int(contingency.to_numpy().sum())
    if total == 0:
        return 0.0
    return float(contingency.max(axis=0).sum() / total)


def run_kmeans_analysis(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    color_train: pd.Series | None,
    config: PipelineConfig,
) -> dict[str, Any]:
    """Sweep K-Means over k_range and evaluate K=2 alignment with quality and wine color."""
    sweep_records: list[dict[str, Any]] = []
    clusters_k2: np.ndarray | None = None

    for k in config.kmeans_k_range:
        if k >= len(X_train_scaled):
            continue
        kmeans = KMeans(n_clusters=k, random_state=config.random_state, n_init=10)
        labels = kmeans.fit_predict(X_train_scaled)
        sil = float(silhouette_score(X_train_scaled, labels))
        sweep_records.append(
            {
                "k": int(k),
                "silhouette_score": round(sil, 4),
                "inertia": round(float(kmeans.inertia_), 2),
            }
        )
        if k == 2:
            clusters_k2 = labels

    if clusters_k2 is None:
        kmeans_2 = KMeans(n_clusters=2, random_state=config.random_state, n_init=10)
        clusters_k2 = kmeans_2.fit_predict(X_train_scaled)

    y_arr = y_train.to_numpy()
    contingency_df = pd.crosstab(
        pd.Series(y_arr, name="Actual Quality"),
        pd.Series(clusters_k2, name="K-Means Cluster"),
    )

    sil_k2 = float(silhouette_score(X_train_scaled, clusters_k2))
    ari_quality = float(adjusted_rand_score(y_arr, clusters_k2))
    nmi_quality = float(normalized_mutual_info_score(y_arr, clusters_k2))
    purity_quality = _cluster_purity(contingency_df)

    summary: dict[str, Any] = {
        "k_sweep": sweep_records,
        "k2_silhouette": round(sil_k2, 4),
        "k2_ari_vs_quality": round(ari_quality, 4),
        "k2_nmi_vs_quality": round(nmi_quality, 4),
        "k2_purity_vs_quality": round(purity_quality, 4),
        "k2_contingency_vs_quality": {
            str(int(row_idx)): {str(int(col)): int(val) for col, val in row.items()}
            for row_idx, row in contingency_df.iterrows()
        },
    }

    color_contingency_df: pd.DataFrame | None = None
    if color_train is not None:
        color_arr = color_train.to_numpy()
        color_contingency_df = pd.crosstab(
            pd.Series(color_arr, name="Wine Color"),
            pd.Series(clusters_k2, name="K-Means Cluster"),
        )
        summary["k2_ari_vs_color"] = round(float(adjusted_rand_score(color_arr, clusters_k2)), 4)
        summary["k2_nmi_vs_color"] = round(
            float(normalized_mutual_info_score(color_arr, clusters_k2)), 4
        )
        summary["k2_purity_vs_color"] = round(_cluster_purity(color_contingency_df), 4)
        summary["k2_contingency_vs_color"] = {
            str(row_idx): {str(int(col)): int(val) for col, val in row.items()}
            for row_idx, row in color_contingency_df.iterrows()
        }

    return {
        "clusters_k2": clusters_k2,
        "contingency_df": contingency_df,
        "color_contingency_df": color_contingency_df,
        "summary": summary,
    }
