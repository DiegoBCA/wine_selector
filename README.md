# Wine Quality Selector

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset: UCI #186](https://img.shields.io/badge/Dataset-UCI%20Wine%20Quality%20%23186-005A9C)](https://archive.ics.uci.edu/dataset/186/wine+quality)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiegoBCA/wine_selector/blob/main/notebooks/wine_selector_analysis.ipynb)

An end-to-end, reproducible machine learning pipeline for classifying **UCI Wine Quality** samples (`Good Quality >= 7` vs. `Standard Quality < 7`) from 11 physicochemical properties, combining leak-free supervised modeling, PCA ablation analysis, t-SNE manifold visualization, and unsupervised K-Means evaluation.

---

## Key Findings (TL;DR)

- **Best Overall Model — `Random Forest (Full)`:** Achieves **0.8846 Accuracy**, **0.7024 F1 (Good)**, **0.8154 Macro F1**, **0.9104 ROC-AUC**, and **0.7907 PR-AUC** on the held-out test set (`n = 1,300`), validated by **5-fold Stratified CV ROC-AUC of 0.9141 ± 0.0135**.
- **Why Accuracy Alone Misleads:** Because only **19.66%** (`1,277 / 6,497`) of wines are Good Quality, a naive `Dummy (Majority Class)` baseline scores **0.8031 Accuracy** while achieving **0.0000 F1 (Good)** and **0.5000 ROC-AUC**.
- **Precision vs. Recall Trade-Off (`RF` vs. `SVC`):** `SVC (Full)` with `class_weight="balanced"` reaches higher recall on Good wines (**0.8242** vs. **0.6914** for RF), but drops precision to **0.4154** (`297` false positives vs. `71` for RF).
- **PCA Ablation (`11 → 9` components, `97.65%` variance):** Retaining 95%+ variance via PCA slightly reduces test F1 for both **Random Forest** (`0.7024 → 0.6808`, `-0.0216`) and **SVC** (`0.5524 → 0.5398`, `-0.0126`), showing that the discarded `2.35%` variance still carries minor discriminative signal.
- **Unsupervised K-Means (`K = 2`) Discovery:** Although `K = 2` maximizes the Silhouette Score (`0.2771`), its clusters have near-zero alignment with wine quality (**ARI = -0.0399**, **NMI = 0.0101**) because they actually separate **Red vs. White wines** (**ARI = 0.9427**, **NMI = 0.8780**, **Purity = 98.63%**).

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Dataset & Preprocessing](#dataset--preprocessing)
3. [Dimensionality Reduction & Unsupervised Analysis](#dimensionality-reduction--unsupervised-analysis)
4. [Modeling & Quantitative Results](#modeling--quantitative-results)
5. [Results & Conclusions](#results--conclusions)
6. [Getting Started](#getting-started)

---

## Project Structure

```text
wine_selector/
├── README.md
├── pyproject.toml                  # Package & pytest configuration
├── requirements.txt                # Runtime Python dependencies
├── wine_selector.py                # CLI entrypoint for full pipeline & reporting
├── notebooks/
│   └── wine_selector_analysis.ipynb # Executed, self-contained analysis notebook
├── reports/
│   ├── metrics.json                # Complete reproducible metrics & audit JSON
│   ├── model_comparison.csv        # Tabular model comparison metrics
│   └── figures/                    # Publication-ready PNG charts
│       ├── class_distribution.png
│       ├── pca_tsne_projection.png
│       ├── kmeans_clustering.png
│       ├── model_comparison.png
│       ├── roc_pr_curves.png
│       ├── confusion_matrices.png
│       └── feature_importance.png
├── src/
│   └── wine_selector/
│       ├── __init__.py
│       ├── config.py               # Central PipelineConfig dataclass
│       ├── data.py                 # UCI ingestion, caching, audit, stratified split
│       ├── analysis.py             # PCA, stratified t-SNE, K-Means sweep & metrics
│       ├── modeling.py             # Leak-free sklearn Pipelines, CV & test metrics
│       ├── visualization.py        # 7 matplotlib/seaborn figure generators
│       └── pipeline.py             # End-to-end orchestration & JSON/CSV export
└── tests/
    └── test_pipeline.py            # Automated unit & artifact schema tests
```

---

## Dataset & Preprocessing

- **Source:** [UCI Machine Learning Repository — Wine Quality (ID 186)](https://archive.ics.uci.edu/dataset/186/wine+quality) combining red and white Portuguese *Vinho Verde* samples.
- **Dimensions & Integrity:** **6,497 samples**, **11 numerical physicochemical features** (`fixed_acidity`, `volatile_acidity`, `citric_acid`, `residual_sugar`, `chlorides`, `free_sulfur_dioxide`, `total_sulfur_dioxide`, `density`, `pH`, `sulphates`, `alcohol`), and **0 missing values**.
- **Duplicate Audit:** **1,179 exact duplicate rows** (features + quality) are present in the upstream UCI release. They are retained in this benchmark to match standard UCI evaluation splits and documented under limitations.
- **Target Binarization:** Raw scores (`3` to `9`) are converted into a binary classification target:
  - `Good Quality (1)`: `quality >= 7` — **1,277 samples (19.66%)**
  - `Standard Quality (0)`: `quality < 7` — **5,220 samples (80.34%)** (`4.09:1` imbalance ratio)
- **Leak-Free Split & Scaling:** Data is partitioned using an **80/20 stratified split** (`5,197` train / `1,300` test, `random_state=42`). All feature scaling (`StandardScaler`) and PCA projections are encapsulated inside `sklearn.pipeline.Pipeline` objects so fold statistics never leak from validation or held-out test sets.

![Class Distribution](reports/figures/class_distribution.png)

---

## Dimensionality Reduction & Unsupervised Analysis

### PCA & t-SNE Manifold Structure

- **PCA (2D Projection):** The first two principal components retain **50.33%** of total training variance (`PC1 = 27.56%`, `PC2 = 22.77%`).
- **PCA (95% Variance Threshold):** Reduces dimensionality from **11 → 9 components**, capturing **97.65%** of cumulative variance.
- **t-SNE (2D Local Structure):** Applied to a stratified subsample of **1,000 training samples** (`perplexity = 30`, `max_iter = 1000`, `init = "pca"`). Both PCA and t-SNE plots show heavy overlap between Good and Standard wines in 2D, confirming that quality boundaries are non-linear and distributed across multiple physicochemical dimensions.

![PCA and t-SNE Projections](reports/figures/pca_tsne_projection.png)

### Unsupervised K-Means Clustering (`K = 2..6`)

| Clusters (`K`) | Silhouette Score | Inertia |
| :---: | :---: | :---: |
| **2** | **0.2771** | 44,877.45 |
| 3 | 0.2342 | 36,488.92 |
| 4 | 0.2461 | 32,649.27 |
| 5 | 0.1772 | 30,563.66 |
| 6 | 0.1836 | 28,624.31 |

Evaluating `K = 2` on the standardized training set (`n = 5,197`) against both **Quality** and the held-out auxiliary **Wine Color** label reveals why unsupervised clustering fails as a quality classifier:

| Ground-Truth Label | Silhouette (`K=2`) | Adjusted Rand Index (ARI) | Normalized Mutual Info (NMI) | Cluster Purity |
| :--- | :---: | :---: | :---: | :---: |
| **Quality (`Good` vs. `Standard`)** | 0.2771 | **-0.0399** | **0.0101** | 0.8035 |
| **Wine Color (`Red` vs. `White`)** | 0.2771 | **0.9427** | **0.8780** | **0.9863** |

**`K = 2` Contingency vs. Actual Quality (`n = 5,197`):**
- `Standard (0)`: `1,158` in Cluster 0, `3,018` in Cluster 1
- `Good (1)`: `171` in Cluster 0, `850` in Cluster 1

**`K = 2` Contingency vs. Wine Color (`n = 5,197`):**
- `Red`: `1,278` in Cluster 0, `20` in Cluster 1
- `White`: `51` in Cluster 0, `3,848` in Cluster 1

![K-Means Clustering Analysis](reports/figures/kmeans_clustering.png)

---

## Modeling & Quantitative Results

Six leak-free `Pipeline` models (with `class_weight="balanced"` on all learned classifiers) were evaluated using **5-fold Stratified Cross-Validation** on the training set (`n = 5,197`) and tested once on the held-out test set (`n = 1,300`, `256` Good / `1,044` Standard).

### Held-Out Test & 5-Fold Cross-Validation Comparison

| Model | Accuracy | Precision (Good) | Recall (Good) | F1 (Good) | Macro F1 | ROC-AUC | PR-AUC | 5-Fold CV ROC-AUC | 5-Fold CV F1 | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dummy (Majority Class)` | 0.8031 | 0.0000 | 0.0000 | 0.0000 | 0.4454 | 0.5000 | 0.1969 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0002 |
| `Logistic Regression (Full)` | 0.7169 | 0.3876 | 0.7539 | 0.5119 | 0.6563 | 0.8003 | 0.5157 | 0.8102 ± 0.0197 | 0.5272 ± 0.0197 | 0.0032 |
| **`Random Forest (Full)`** | **0.8846** | **0.7137** | 0.6914 | **0.7024** | **0.8154** | **0.9104** | **0.7907** | **0.9141 ± 0.0135** | **0.6799 ± 0.0220** | 0.3397 |
| `Random Forest (PCA 95%)` | 0.8723 | 0.6705 | 0.6914 | 0.6808 | 0.8005 | 0.9089 | 0.7894 | 0.8975 ± 0.0152 | 0.6527 ± 0.0364 | 0.4189 |
| `SVC (Full)` | 0.7369 | 0.4154 | **0.8242** | 0.5524 | 0.6830 | 0.8518 | 0.5465 | 0.8577 ± 0.0142 | 0.5765 ± 0.0215 | 0.1721 |
| `SVC (PCA 95%)` | 0.7246 | 0.4023 | 0.8203 | 0.5398 | 0.6717 | 0.8435 | 0.5324 | 0.8498 ± 0.0142 | 0.5579 ± 0.0187 | 0.1630 |

### Confusion Matrix Breakdown (`n = 1,300` Test Samples)

| Model | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) |
| :--- | :---: | :---: | :---: | :---: |
| `Random Forest (Full)` | **973** | **71** | 79 | 177 |
| `Random Forest (PCA 95%)` | 957 | 87 | 79 | 177 |
| `SVC (Full)` | 747 | 297 | **45** | **211** |
| `SVC (PCA 95%)` | 732 | 312 | 46 | 210 |

![Model Comparison](reports/figures/model_comparison.png)

![ROC and Precision-Recall Curves](reports/figures/roc_pr_curves.png)

![Confusion Matrices](reports/figures/confusion_matrices.png)

### Top Physicochemical Predictors (`Random Forest Full`)

| Rank | Feature | Gini Importance |
| :---: | :--- | :---: |
| 1 | `alcohol` | **0.1984** |
| 2 | `density` | 0.1182 |
| 3 | `volatile_acidity` | 0.0982 |
| 4 | `chlorides` | 0.0836 |
| 5 | `residual_sugar` | 0.0809 |
| 6 | `citric_acid` | 0.0750 |

![Feature Importance](reports/figures/feature_importance.png)

---

## Results & Conclusions

1. **Model Selection & Business Trade-Off:** `Random Forest (Full)` is the clear production winner (**F1 = 0.7024**, **ROC-AUC = 0.9104**, **PR-AUC = 0.7907**), nearly doubling `Logistic Regression` on PR-AUC (`0.7907` vs. `0.5157`) and limiting false positives to **71** (`6.8%` of standard wines). `SVC (Full)` is preferable only in high-recall screening scenarios where missing a good wine (`FN = 45`, **Recall = 0.8242**) is much costlier than flagging standard wines (`FP = 297`).
2. **Isolated PCA (`11 → 9`) Ablation Impact:** Contrary to the hypothesis that dropping 2 low-variance components would denoise the feature space and boost generalization, PCA reduced performance across both model families:
   - **Random Forest:** Accuracy `-0.0123`, F1 (Good) `-0.0216`, ROC-AUC `-0.0015`, PR-AUC `-0.0013` (and increased training time from `0.3397s` to `0.4189s`).
   - **SVC:** Accuracy `-0.0123`, F1 (Good) `-0.0126`, ROC-AUC `-0.0083`, PR-AUC `-0.0141`, with negligible training speedup (`0.1721s → 0.1630s`).
3. **Why Class-Imbalance Metrics Matter:** Standard accuracy hides failure modes under `4.09:1` imbalance (`Dummy` achieves `0.8031` accuracy with `0.0000` recall). Reporting **PR-AUC** (baseline `0.1969`), **F1 (Good)**, and **Macro F1** exposes true minority-class discrimination.
4. **Physicochemical Drivers:** Alcohol content (`0.1984`), density (`0.1182`), and volatile acidity (`0.0982`) account for **41.48%** of total Random Forest split importance.
5. **Limitations & Next Steps:**
   - The UCI dataset contains **1,179 duplicate rows**; deduplicating before splitting (`GroupKFold` / deduplicated stratified split) is recommended before production deployment to prevent optimistic CV estimates.
   - Future work includes **probability calibration + decision-threshold tuning** for business cost curves, **gradient-boosted trees** (LightGBM / XGBoost), and **wine-color-stratified error analysis** (`red` vs. `white`).

---

## Getting Started

### 1. Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Run the Full Pipeline

Downloads & caches the UCI dataset (if not already cached in `data/raw/wine_quality.csv`), runs 5-fold CV and test evaluation, exports `reports/metrics.json` & `reports/model_comparison.csv`, and generates all 7 PNG figures:

```bash
.venv/bin/python wine_selector.py
```

Optional CLI flags:
- `--no-plots`: Skip figure generation.
- `--reports-dir <path>`: Custom output directory (default: `reports`).
- `--random-state <int>`: Override random seed (default: `42`).

### 3. Run Automated Tests

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```
