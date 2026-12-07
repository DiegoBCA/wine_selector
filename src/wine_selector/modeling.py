"""Supervised classification pipelines, cross-validation, and test evaluation."""

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from wine_selector.config import PipelineConfig
from wine_selector.data import DatasetSplit


def build_model_pipelines(config: PipelineConfig) -> dict[str, Pipeline]:
    """Construct leak-free scikit-learn pipelines for baselines, RF, and SVC variants."""
    rs = config.random_state
    var = config.pca_variance_threshold

    return {
        "Dummy (Majority Class)": Pipeline(
            [("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "Logistic Regression (Full)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=rs,
                    ),
                ),
            ]
        ),
        "Random Forest (Full)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=rs,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "Random Forest (PCA 95%)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=var, random_state=rs)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=rs,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "SVC (Full)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(random_state=rs, class_weight="balanced")),
            ]
        ),
        "SVC (PCA 95%)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=var, random_state=rs)),
                ("clf", SVC(random_state=rs, class_weight="balanced")),
            ]
        ),
    }


def _get_positive_scores(estimator: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Extract continuous positive-class scores using predict_proba or decision_function."""
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X)
        if probs.shape[1] == 2:
            return probs[:, 1]
        return np.zeros(len(X), dtype=float)
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return estimator.predict(X).astype(float)


def evaluate_models(split: DatasetSplit, config: PipelineConfig) -> dict[str, Any]:
    """Run stratified CV and held-out test evaluation across all model pipelines."""
    pipelines = build_model_pipelines(config)
    cv = StratifiedKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    rows: list[dict[str, Any]] = []
    curve_data: dict[str, dict[str, Any]] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    feature_importances: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, pipe in pipelines.items():
        cv_res = cross_validate(
            pipe,
            split.X_train,
            split.y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=None,
        )

        start = time.perf_counter()
        pipe.fit(split.X_train, split.y_train)
        train_time_sec = time.perf_counter() - start
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(split.X_test)
        y_score = _get_positive_scores(pipe, split.X_test)

        acc = float(accuracy_score(split.y_test, y_pred))
        prec_good = float(precision_score(split.y_test, y_pred, pos_label=1, zero_division=0))
        rec_good = float(recall_score(split.y_test, y_pred, pos_label=1, zero_division=0))
        f1_good = float(f1_score(split.y_test, y_pred, pos_label=1, zero_division=0))
        f1_macro = float(f1_score(split.y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(split.y_test, y_pred, average="weighted", zero_division=0))
        roc_auc = float(roc_auc_score(split.y_test, y_score))
        pr_auc = float(average_precision_score(split.y_test, y_score))

        cm = confusion_matrix(split.y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        confusion_matrices[name] = cm

        fpr, tpr, _ = roc_curve(split.y_test, y_score)
        prec_curve, rec_curve, _ = precision_recall_curve(split.y_test, y_score)
        curve_data[name] = {
            "fpr": fpr,
            "tpr": tpr,
            "roc_auc": roc_auc,
            "precision_curve": prec_curve,
            "recall_curve": rec_curve,
            "pr_auc": pr_auc,
        }

        report_dict = classification_report(
            split.y_test,
            y_pred,
            output_dict=True,
            zero_division=0,
        )

        if name == "Random Forest (Full)":
            importances = pipe.named_steps["clf"].feature_importances_
            ranked = sorted(
                zip(split.X_train.columns, importances),
                key=lambda item: item[1],
                reverse=True,
            )
            feature_importances = [
                {"feature": feat, "importance": round(float(val), 4)}
                for feat, val in ranked
            ]

        rows.append(
            {
                "model": name,
                "accuracy": round(acc, 4),
                "precision_good": round(prec_good, 4),
                "recall_good": round(rec_good, 4),
                "f1_good": round(f1_good, 4),
                "f1_macro": round(f1_macro, 4),
                "f1_weighted": round(f1_weighted, 4),
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
                "cv_accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
                "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
                "cv_f1_std": round(float(np.std(cv_res["test_f1"])), 4),
                "cv_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                "cv_roc_auc_std": round(float(np.std(cv_res["test_roc_auc"])), 4),
                "cv_pr_auc_mean": round(float(np.mean(cv_res["test_pr_auc"])), 4),
                "cv_pr_auc_std": round(float(np.std(cv_res["test_pr_auc"])), 4),
                "train_time_sec": round(train_time_sec, 4),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "classification_report": report_dict,
            }
        )

    summary_df = pd.DataFrame(
        [{k: v for k, v in row.items() if k != "classification_report"} for row in rows]
    )

    return {
        "rows": rows,
        "summary_df": summary_df,
        "curve_data": curve_data,
        "confusion_matrices": confusion_matrices,
        "feature_importances": feature_importances,
        "fitted_pipelines": fitted_pipelines,
    }
