"""Central configuration for the Wine Quality Selector pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration settings for data loading, analysis, and modeling."""

    uci_dataset_id: int = 186
    quality_threshold: int = 7
    test_size: float = 0.2
    random_state: int = 42
    pca_variance_threshold: float = 0.95
    tsne_sample_size: int = 1000
    tsne_perplexity: int = 30
    tsne_max_iter: int = 1000
    kmeans_k_range: tuple[int, ...] = (2, 3, 4, 5, 6)
    cv_folds: int = 5
    cache_path: Path = Path("data/raw/wine_quality.csv")
    reports_dir: Path = Path("reports")
    figures_dir: Path = Path("reports/figures")
