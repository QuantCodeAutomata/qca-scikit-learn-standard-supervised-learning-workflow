# Experiment Results

## Experiment 1 — Supervised Learning: Classification & Regression

### Classification (KNeighborsClassifier on Iris)
| Metric | Value |
|--------|-------|
| Train samples | 105 |
| Test samples | 45 |
| **Accuracy** | **1.0000 (100.00%)** |

### Regression (LinearRegression on Synthetic Data)
| Metric | Value |
|--------|-------|
| Train samples | 70 |
| Test samples | 30 |
| **MSE** | **103.4730** |
| **R²** | **0.9409** |

---

## Experiment 2 — Preprocessing Pipeline

### StandardScaler Verification (X_train_scaled)
| Feature | Mean | Std |
|---------|------|-----|
| sepal length | 2.57e-15 | 1.000000 |
| sepal width  | -9.89e-16 | 1.000000 |
| petal length | -2.92e-16 | 1.000000 |
| petal width  | 1.21e-16 | 1.000000 |

### Normalizer Verification
| Metric | Value |
|--------|-------|
| Mean row L2 norm | 1.000000 |
| Std row L2 norm  | 0.000000 |

### KNN Accuracy Comparison
| Preprocessing | Accuracy |
|---------------|----------|
| Raw (no scaling) | 1.0000 |
| StandardScaler   | 1.0000 |
| Normalizer       | 1.0000 |
| Pipeline (Scaler+KNN) | 1.0000 |

---

## Experiment 3 — Unsupervised Learning: K-Means + PCA

### K-Means Clustering (n_clusters=3, standardized Iris)
| Metric | Value |
|--------|-------|
| **Inertia** | **139.8205** |
| **Silhouette Score** | **0.4599** |
| **Adjusted Rand Index** | **0.6201** |

### PCA Explained Variance
| Component | Explained Variance Ratio |
|-----------|--------------------------|
| PC1 | 0.7296 (72.96%) |
| PC2 | 0.2285 (22.85%) |
| **Cumulative (PC1+PC2)** | **0.9581 (95.81%)** |

---

## Experiment 4 — Model Evaluation & Hyperparameter Tuning

### 5-Fold Cross-Validation (KNN k=5, full Iris)
| Metric | Value |
|--------|-------|
| CV Scores | [0.96666667 1.         0.93333333 0.96666667 1.        ] |
| **Mean CV Accuracy** | **0.9733** |
| **Std CV Accuracy** | **0.0249** |

### GridSearchCV Best Results
| Metric | Value |
|--------|-------|
| **Best n_neighbors** | **1** |
| **Best metric** | **euclidean** |
| **Best CV Score** | **0.9524** |

### Classification Report (best estimator on test set)
```
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        19
  versicolor       1.00      1.00      1.00        13
   virginica       1.00      1.00      1.00        13

    accuracy                           1.00        45
   macro avg       1.00      1.00      1.00        45
weighted avg       1.00      1.00      1.00        45

```

### Confusion Matrix
```
                  Pred: setosa  Pred: versicolor  Pred: virginica
True: setosa                19                 0                0
True: versicolor             0                13                0
True: virginica              0                 0               13
```

---

## Output Files
- `results/regression_fit.png` — LinearRegression actual vs predicted
- `results/preprocessing_comparison.png` — KNN accuracy under different preprocessing
- `results/pca_kmeans_iris.png` — PCA scatter plot with KMeans cluster labels
- `results/confusion_matrix.png` — Confusion matrix heatmap (best KNN)
- `results/gridsearch_heatmap.png` — GridSearchCV accuracy heatmap
