"""Unit and artifact verification tests for wine_selector."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from wine_selector.analysis import run_dimensionality_reduction, run_kmeans_analysis  # noqa: E402
from wine_selector.config import PipelineConfig  # noqa: E402
from wine_selector.data import FEATURE_COLUMNS, audit_dataset, binarize_quality, split_data  # noqa: E402
from wine_selector.modeling import evaluate_models  # noqa: E402


def _make_synthetic_wine_data(
    n_samples: int = 200,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    X_arr, y_arr = make_classification(
        n_samples=n_samples,
        n_features=len(FEATURE_COLUMNS),
        n_informative=6,
        n_redundant=2,
        weights=[0.8, 0.2],
        random_state=random_state,
    )
    X = pd.DataFrame(X_arr, columns=list(FEATURE_COLUMNS))
    y_raw = pd.Series(np.where(y_arr == 1, 7, 5), name="quality")
    wine_color = pd.Series(
        np.where(np.arange(n_samples) % 3 == 0, "red", "white"),
        name="color",
    )
    return X, y_raw, wine_color


def test_binarize_quality_threshold():
    y_raw = pd.Series([3, 5, 6, 7, 8, 9], name="quality")
    y_bin = binarize_quality(y_raw, threshold=7)
    assert y_bin.name == "good_quality"
    assert y_bin.tolist() == [0, 0, 0, 1, 1, 1]


def test_split_data_stratified_and_disjoint():
    X, y_raw, wine_color = _make_synthetic_wine_data(n_samples=200)
    y_bin = binarize_quality(y_raw)
    config = PipelineConfig(test_size=0.2, random_state=42)

    split = split_data(X, y_bin, wine_color, config)
    assert len(split.X_train) == 160
    assert len(split.X_test) == 40
    assert set(split.X_train.index).isdisjoint(set(split.X_test.index))
    assert abs(split.y_train.mean() - split.y_test.mean()) < 0.03
    assert split.color_train is not None and len(split.color_train) == 160
    assert split.color_test is not None and len(split.color_test) == 40


def test_dimensionality_reduction_pca_variance():
    X, y_raw, wine_color = _make_synthetic_wine_data(n_samples=200)
    y_bin = binarize_quality(y_raw)
    config = PipelineConfig(tsne_sample_size=80, tsne_max_iter=250, random_state=42)
    split = split_data(X, y_bin, wine_color, config)

    dr = run_dimensionality_reduction(split.X_train, split.y_train, config)
    summary = dr["summary"]

    assert dr["X_pca_2d"].shape == (len(split.X_train), 2)
    assert dr["X_tsne_2d"].shape == (80, 2)
    assert summary["pca_95_cumulative_variance"] >= 0.95
    assert 1 <= summary["pca_95_components"] <= len(FEATURE_COLUMNS)


def test_kmeans_analysis_metrics_and_contingency():
    X, y_raw, wine_color = _make_synthetic_wine_data(n_samples=200)
    y_bin = binarize_quality(y_raw)
    config = PipelineConfig(tsne_sample_size=80, tsne_max_iter=250, random_state=42)
    split = split_data(X, y_bin, wine_color, config)
    dr = run_dimensionality_reduction(split.X_train, split.y_train, config)

    km = run_kmeans_analysis(dr["X_train_scaled"], split.y_train, split.color_train, config)
    summary = km["summary"]

    assert -1.0 <= summary["k2_silhouette"] <= 1.0
    assert -1.0 <= summary["k2_ari_vs_quality"] <= 1.0
    assert 0.0 <= summary["k2_nmi_vs_quality"] <= 1.0
    assert "k2_ari_vs_color" in summary
    assert int(km["contingency_df"].to_numpy().sum()) == len(split.y_train)


def test_evaluate_models_outputs_bounded_metrics():
    X, y_raw, wine_color = _make_synthetic_wine_data(n_samples=250)
    y_bin = binarize_quality(y_raw)
    audit = audit_dataset(X, y_raw, y_bin)
    assert audit["n_samples"] == 250
    assert audit["n_features"] == 11

    config = PipelineConfig(cv_folds=3, random_state=42)
    split = split_data(X, y_bin, wine_color, config)
    results = evaluate_models(split, config)

    summary_df = results["summary_df"]
    assert len(summary_df) == 6
    for _, row in summary_df.iterrows():
        for metric in ("accuracy", "precision_good", "recall_good", "f1_good", "roc_auc", "pr_auc"):
            assert 0.0 <= row[metric] <= 1.0
        assert row["tn"] + row["fp"] + row["fn"] + row["tp"] == len(split.y_test)


def test_reports_artifacts_if_generated():
    metrics_file = _ROOT / "reports" / "metrics.json"
    if not metrics_file.exists():
        return

    with metrics_file.open(encoding="utf-8") as f:
        payload = json.load(f)

    assert len(payload["models"]) == 6
    assert payload["dimensionality_reduction"]["pca_95_components"] == 9
    expected_figs = [
        "class_distribution.png",
        "pca_tsne_projection.png",
        "kmeans_clustering.png",
        "model_comparison.png",
        "roc_pr_curves.png",
        "confusion_matrices.png",
        "feature_importance.png",
    ]
    for fig_name in expected_figs:
        assert (_ROOT / "reports" / "figures" / fig_name).exists()
