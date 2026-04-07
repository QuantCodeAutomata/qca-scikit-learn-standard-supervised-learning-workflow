"""
Experiment 4: Scikit-Learn Model Evaluation and Hyperparameter Tuning
Cross-Validation, GridSearchCV, Classification Report, and Confusion Matrix on Iris.

Using scikit-learn — Context7 confirmed
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix


TARGET_NAMES = ["setosa", "versicolor", "virginica"]


def run_cross_validation(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Perform 5-fold cross-validation with KNeighborsClassifier(n_neighbors=5).

    Args:
        X: Feature matrix (150, 4)
        y: Target labels (150,)

    Returns:
        dict with cv_scores array, mean, and std
    """
    knn = KNeighborsClassifier(n_neighbors=5)
    cv_scores: np.ndarray = cross_val_score(knn, X, y, cv=5, scoring="accuracy")

    print("=" * 55)
    print("EXP 4 — 5-Fold Cross-Validation (KNN k=5, Iris)")
    print("=" * 55)
    print(f"CV scores : {cv_scores}")
    print(f"Mean      : {cv_scores.mean():.4f}")
    print(f"Std       : {cv_scores.std():.4f}")

    return {
        "cv_scores": cv_scores,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
    }


def run_grid_search(
    X_train: np.ndarray, y_train: np.ndarray
) -> GridSearchCV:
    """
    Run GridSearchCV over n_neighbors and metric for KNeighborsClassifier.

    Parameter grid:
        n_neighbors: [1, 3, 5, 7, 9, 11]
        metric: ['euclidean', 'manhattan']

    Args:
        X_train: Training features
        y_train: Training labels

    Returns:
        Fitted GridSearchCV object
    """
    param_grid = {
        "n_neighbors": [1, 3, 5, 7, 9, 11],
        "metric": ["euclidean", "manhattan"],
    }

    grid_search = GridSearchCV(
        KNeighborsClassifier(),
        param_grid,
        cv=5,
        scoring="accuracy",
        return_train_score=True,
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    print("\n" + "=" * 55)
    print("EXP 4 — GridSearchCV Results")
    print("=" * 55)
    print(f"Best params     : {grid_search.best_params_}")
    print(f"Best CV score   : {grid_search.best_score_:.4f}")

    return grid_search


def evaluate_best_model(
    grid_search: GridSearchCV,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Evaluate the best estimator from GridSearchCV on the held-out test set.

    Args:
        grid_search: Fitted GridSearchCV object
        X_test: Test features
        y_test: True test labels

    Returns:
        dict with y_pred, classification report string, and confusion matrix
    """
    y_pred: np.ndarray = grid_search.best_estimator_.predict(X_test)

    report: str = classification_report(
        y_test, y_pred, target_names=TARGET_NAMES
    )
    cm: np.ndarray = confusion_matrix(y_test, y_pred)

    # Pretty-print confusion matrix as labeled DataFrame
    cm_df = pd.DataFrame(
        cm,
        index=[f"True: {n}" for n in TARGET_NAMES],
        columns=[f"Pred: {n}" for n in TARGET_NAMES],
    )

    print("\n" + "=" * 55)
    print("EXP 4 — Classification Report (best estimator on test set)")
    print("=" * 55)
    print(report)
    print("Confusion Matrix:")
    print(cm_df.to_string())

    return {
        "y_pred": y_pred,
        "classification_report": report,
        "confusion_matrix": cm,
        "confusion_matrix_df": cm_df,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: str = "results/confusion_matrix.png",
) -> None:
    """
    Heatmap of the confusion matrix.

    Args:
        cm: Confusion matrix array (3, 3)
        save_path: File path to save the figure
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=TARGET_NAMES,
        yticklabels=TARGET_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix — Best KNN (GridSearchCV)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix plot saved to {save_path}")


def plot_gridsearch_heatmap(
    grid_search: GridSearchCV,
    save_path: str = "results/gridsearch_heatmap.png",
) -> None:
    """
    Heatmap of GridSearchCV mean test scores across hyperparameter combinations.

    Args:
        grid_search: Fitted GridSearchCV object
        save_path: File path to save the figure
    """
    results_df = pd.DataFrame(grid_search.cv_results_)
    pivot = results_df.pivot_table(
        index="param_n_neighbors",
        columns="param_metric",
        values="mean_test_score",
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        ax=ax,
        vmin=0.9,
        vmax=1.0,
    )
    ax.set_title("GridSearchCV: Mean CV Accuracy (KNN on Iris)")
    ax.set_xlabel("Distance Metric")
    ax.set_ylabel("n_neighbors")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"GridSearch heatmap saved to {save_path}")


def run_exp4(results_dir: str = "results") -> dict:
    """
    Run full Experiment 4: cross-validation, grid search, and evaluation.

    Args:
        results_dir: Directory to save output figures

    Returns:
        dict with all evaluation results
    """
    # Load Iris
    iris = load_iris()
    X: np.ndarray = iris.data
    y: np.ndarray = iris.target

    # Cross-validation on full dataset
    cv_results = run_cross_validation(X, y)

    # Train/test split for GridSearch and final evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # GridSearchCV
    grid_search = run_grid_search(X_train, y_train)

    # Evaluate best model
    eval_results = evaluate_best_model(grid_search, X_test, y_test)

    # Plots
    plot_confusion_matrix(
        eval_results["confusion_matrix"],
        save_path=f"{results_dir}/confusion_matrix.png",
    )
    plot_gridsearch_heatmap(
        grid_search,
        save_path=f"{results_dir}/gridsearch_heatmap.png",
    )

    return {
        **cv_results,
        "best_params": grid_search.best_params_,
        "best_cv_score": grid_search.best_score_,
        **eval_results,
    }


if __name__ == "__main__":
    run_exp4()
