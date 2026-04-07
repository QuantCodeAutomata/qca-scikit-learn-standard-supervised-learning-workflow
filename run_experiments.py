"""
Main experiment runner.
Executes all four experiments and writes metrics to results/RESULTS.md.
"""

import os
import sys
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent))

from src.exp1_supervised_learning import run_exp1
from src.exp2_preprocessing import run_exp2
from src.exp3_unsupervised import run_exp3
from src.exp4_model_evaluation import run_exp4


RESULTS_DIR = "results"


def ensure_results_dir() -> None:
    """Create results directory if it does not exist."""
    os.makedirs(RESULTS_DIR, exist_ok=True)


def write_results_md(
    exp1: dict,
    exp2: dict,
    exp3: dict,
    exp4: dict,
) -> None:
    """
    Write all experiment metrics to results/RESULTS.md.

    Args:
        exp1: Results from Experiment 1
        exp2: Results from Experiment 2
        exp3: Results from Experiment 3
        exp4: Results from Experiment 4
    """
    clf = exp1["classification"]
    reg = exp1["regression"]
    evr = exp3["explained_variance_ratio"]

    md = f"""# Experiment Results

## Experiment 1 — Supervised Learning: Classification & Regression

### Classification (KNeighborsClassifier on Iris)
| Metric | Value |
|--------|-------|
| Train samples | {len(clf['X_train'])} |
| Test samples | {len(clf['X_test'])} |
| **Accuracy** | **{clf['accuracy']:.4f} ({clf['accuracy']*100:.2f}%)** |

### Regression (LinearRegression on Synthetic Data)
| Metric | Value |
|--------|-------|
| Train samples | {len(reg['X_train'])} |
| Test samples | {len(reg['X_test'])} |
| **MSE** | **{reg['mse']:.4f}** |
| **R²** | **{reg['r2']:.4f}** |

---

## Experiment 2 — Preprocessing Pipeline

### StandardScaler Verification (X_train_scaled)
| Feature | Mean | Std |
|---------|------|-----|
| sepal length | {exp2['train_means'][0]:.2e} | {exp2['train_stds'][0]:.6f} |
| sepal width  | {exp2['train_means'][1]:.2e} | {exp2['train_stds'][1]:.6f} |
| petal length | {exp2['train_means'][2]:.2e} | {exp2['train_stds'][2]:.6f} |
| petal width  | {exp2['train_means'][3]:.2e} | {exp2['train_stds'][3]:.6f} |

### Normalizer Verification
| Metric | Value |
|--------|-------|
| Mean row L2 norm | {exp2['row_norms'].mean():.6f} |
| Std row L2 norm  | {exp2['row_norms'].std():.6f} |

### KNN Accuracy Comparison
| Preprocessing | Accuracy |
|---------------|----------|
| Raw (no scaling) | {exp2['acc_raw']:.4f} |
| StandardScaler   | {exp2['acc_scaled']:.4f} |
| Normalizer       | {exp2['acc_normalized']:.4f} |
| Pipeline (Scaler+KNN) | {exp2['acc_pipeline']:.4f} |

---

## Experiment 3 — Unsupervised Learning: K-Means + PCA

### K-Means Clustering (n_clusters=3, standardized Iris)
| Metric | Value |
|--------|-------|
| **Inertia** | **{exp3['inertia']:.4f}** |
| **Silhouette Score** | **{exp3['silhouette_score']:.4f}** |
| **Adjusted Rand Index** | **{exp3['ari']:.4f}** |

### PCA Explained Variance
| Component | Explained Variance Ratio |
|-----------|--------------------------|
| PC1 | {evr[0]:.4f} ({evr[0]*100:.2f}%) |
| PC2 | {evr[1]:.4f} ({evr[1]*100:.2f}%) |
| **Cumulative (PC1+PC2)** | **{exp3['cumulative_evr']:.4f} ({exp3['cumulative_evr']*100:.2f}%)** |

---

## Experiment 4 — Model Evaluation & Hyperparameter Tuning

### 5-Fold Cross-Validation (KNN k=5, full Iris)
| Metric | Value |
|--------|-------|
| CV Scores | {exp4['cv_scores']} |
| **Mean CV Accuracy** | **{exp4['cv_mean']:.4f}** |
| **Std CV Accuracy** | **{exp4['cv_std']:.4f}** |

### GridSearchCV Best Results
| Metric | Value |
|--------|-------|
| **Best n_neighbors** | **{exp4['best_params']['n_neighbors']}** |
| **Best metric** | **{exp4['best_params']['metric']}** |
| **Best CV Score** | **{exp4['best_cv_score']:.4f}** |

### Classification Report (best estimator on test set)
```
{exp4['classification_report']}
```

### Confusion Matrix
```
{exp4['confusion_matrix_df'].to_string()}
```

---

## Output Files
- `results/regression_fit.png` — LinearRegression actual vs predicted
- `results/preprocessing_comparison.png` — KNN accuracy under different preprocessing
- `results/pca_kmeans_iris.png` — PCA scatter plot with KMeans cluster labels
- `results/confusion_matrix.png` — Confusion matrix heatmap (best KNN)
- `results/gridsearch_heatmap.png` — GridSearchCV accuracy heatmap
"""

    results_path = os.path.join(RESULTS_DIR, "RESULTS.md")
    with open(results_path, "w") as f:
        f.write(md)
    print(f"\nResults written to {results_path}")


def main() -> None:
    """Run all experiments and save results."""
    ensure_results_dir()

    print("\n" + "=" * 60)
    print("Running Experiment 1: Supervised Learning")
    print("=" * 60)
    exp1 = run_exp1(RESULTS_DIR)

    print("\n" + "=" * 60)
    print("Running Experiment 2: Preprocessing Pipeline")
    print("=" * 60)
    exp2 = run_exp2(RESULTS_DIR)

    print("\n" + "=" * 60)
    print("Running Experiment 3: Unsupervised Learning (K-Means + PCA)")
    print("=" * 60)
    exp3 = run_exp3(RESULTS_DIR)

    print("\n" + "=" * 60)
    print("Running Experiment 4: Model Evaluation & Hyperparameter Tuning")
    print("=" * 60)
    exp4 = run_exp4(RESULTS_DIR)

    write_results_md(exp1, exp2, exp3, exp4)

    print("\n" + "=" * 60)
    print("All experiments completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
