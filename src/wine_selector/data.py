"""Data ingestion, auditing, binarization, and stratified splitting."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from wine_selector.config import PipelineConfig

FEATURE_COLUMNS: tuple[str, ...] = (
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
)


@dataclass(frozen=True)
class DatasetSplit:
    """Container holding leak-free stratified train and test splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    color_train: pd.Series | None = None
    color_test: pd.Series | None = None


def load_wine_quality_data(
    config: PipelineConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    """Load UCI Wine Quality (ID 186) from local CSV cache or UCI repository."""
    if config.cache_path.exists():
        cached = pd.read_csv(config.cache_path)
        X = cached[list(FEATURE_COLUMNS)].copy()
        y_raw = cached["quality"].copy()
        wine_color = cached["color"].copy() if "color" in cached.columns else None
        return X, y_raw, wine_color

    from ucimlrepo import fetch_ucirepo

    wine_quality = fetch_ucirepo(id=config.uci_dataset_id)
    X = wine_quality.data.features[list(FEATURE_COLUMNS)].copy()
    y_raw = wine_quality.data.targets["quality"].copy()

    wine_color: pd.Series | None = None
    original = getattr(wine_quality.data, "original", None)
    if original is not None and "color" in original.columns and len(original) == len(X):
        wine_color = original["color"].reset_index(drop=True).copy()

    config.cache_path.parent.mkdir(parents=True, exist_ok=True)
    to_save = X.copy()
    to_save["quality"] = y_raw.values
    if wine_color is not None:
        to_save["color"] = wine_color.values
    to_save.to_csv(config.cache_path, index=False)

    return X, y_raw, wine_color


def binarize_quality(y_raw: pd.Series, threshold: int = 7) -> pd.Series:
    """Convert 0-10 wine quality scores into binary target (1 if >= threshold else 0)."""
    y_bin = (y_raw >= threshold).astype(int)
    y_bin.name = "good_quality"
    return y_bin


def audit_dataset(
    X: pd.DataFrame,
    y_raw: pd.Series,
    y_bin: pd.Series,
) -> dict[str, Any]:
    """Compute schema, missingness, duplicate, and class distribution statistics."""
    combined = pd.concat([X, y_raw.rename("quality")], axis=1)
    missing_by_col = {col: int(cnt) for col, cnt in X.isna().sum().items()}
    missing_target = int(y_raw.isna().sum())

    raw_counts = y_raw.value_counts().sort_index()
    quality_dist = {str(int(score)): int(cnt) for score, cnt in raw_counts.items()}

    bad_count = int((y_bin == 0).sum())
    good_count = int((y_bin == 1).sum())
    total = len(y_bin)

    return {
        "n_samples": int(total),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "missing_values_total": int(sum(missing_by_col.values()) + missing_target),
        "missing_by_column": missing_by_col,
        "duplicate_rows": int(combined.duplicated().sum()),
        "quality_distribution": quality_dist,
        "binary_distribution": {
            "bad_count": bad_count,
            "good_count": good_count,
            "bad_pct": round(100.0 * bad_count / total, 2),
            "good_pct": round(100.0 * good_count / total, 2),
            "imbalance_ratio": round(bad_count / good_count, 2) if good_count else None,
        },
    }


def split_data(
    X: pd.DataFrame,
    y_bin: pd.Series,
    wine_color: pd.Series | None,
    config: PipelineConfig,
) -> DatasetSplit:
    """Perform a stratified train/test split and optionally slice auxiliary color labels."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_bin,
        test_size=config.test_size,
        stratify=y_bin,
        random_state=config.random_state,
    )

    color_train = wine_color.loc[X_train.index] if wine_color is not None else None
    color_test = wine_color.loc[X_test.index] if wine_color is not None else None

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        color_train=color_train,
        color_test=color_test,
    )
