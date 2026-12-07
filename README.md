readme_content = """# README: Wine Quality Machine Learning Project

## Overview
This project applies machine learning techniques to the **Wine Quality Dataset** from the UCI Machine Learning Repository. The main objective is to classify wines into two categories (Good Quality vs. Bad Quality) using various data preprocessing, visualization, clustering, and classification methods.

## Table of Contents
1. [Dataset](#dataset)
2. [Data Preprocessing](#data-preprocessing)
3. [Dimensionality Reduction & Visualization](#dimensionality-reduction--visualization)
4. [Clustering](#clustering)
5. [Modeling](#modeling)
6. [Results & Conclusions](#results--conclusions)
7. [Libraries Used](#libraries-used)

## Dataset
*   **Source:** UCI Machine Learning Repository (ID: 186)
*   **Features:** 11 physicochemical properties (e.g., fixed acidity, chlorides, pH, alcohol).
*   **Target:** Originally a score from 0 to 10. Converted into a **binary classification** problem:
    *   `Good Quality (1)`: Original quality score >= 7
    *   `Bad Quality (0)`: Original quality score < 7

## Data Preprocessing
*   **Target Transformation:** The target variable was binarized to simplify modeling and address the specific business case of identifying high-quality wines.
*   **Train-Test Split:** The dataset was split into 80% training and 20% testing sets using stratified sampling to maintain the class distribution.
*   **Feature Scaling:** `StandardScaler` was applied to normalize the features, ensuring that distance-based algorithms (like PCA, t-SNE, K-Means, and SVM) perform optimally.

## Dimensionality Reduction & Visualization
*   **PCA (2D):** Principal Component Analysis was used to project the 11-dimensional data into 2D space for visual inspection of class separability.
*   **t-SNE:** t-distributed Stochastic Neighbor Embedding was applied to a sample of the dataset to capture and visualize non-linear local structures.

## Clustering
*   **K-Means:** Unsupervised learning was applied using K=2 (matching the number of binary classes). A contingency matrix was generated to evaluate how well the discovered clusters aligned with the actual quality labels.

## Modeling
To evaluate the impact of dimensionality reduction on predictive modeling, two approaches were compared:
1.  **Model 1: Random Forest (Full Features)**
    *   Trained on the complete, standardized 11-feature dataset.
    *   Used `class_weight='balanced'` to handle the inherent class imbalance.
2.  **Model 2: Support Vector Machine (PCA-Reduced Features)**
    *   PCA was first applied to retain 95% of the total variance (reducing the features from 11 to 9).
    *   An SVM classifier (`SVC`) was trained on this reduced dataset, also utilizing class balancing.

## Results & Conclusions
*   **Dimensionality Reduction:** PCA successfully reduced the feature space while retaining 95% of the information, removing potential noise.
*   **Performance:** 
    *   The **Random Forest** model on full features generally served as a strong baseline.
    *   The **SVM** model demonstrated the effectiveness of training on a PCA-reduced feature set, highlighting the trade-offs between computational efficiency and predictive accuracy.
*   **Class Imbalance:** Accounting for class imbalance was critical for this dataset, ensuring the models did not simply predict the majority class (Bad Quality) by default.

## Libraries Used
*   `pandas`, `numpy` (Data manipulation)
*   `matplotlib`, `seaborn` (Data visualization)
*   `scikit-learn` (Machine learning, preprocessing, metrics)
*   `ucimlrepo` (Dataset fetching)
"""

# Escribir el contenido en un archivo README.md
with open('README.md', 'w', encoding='utf-8') as f:
    f.write(readme_content)

print("¡El archivo 'README.md' se ha creado exitosamente!")
print("Ve al panel de la izquierda (ícono de carpeta) para descargarlo.")
