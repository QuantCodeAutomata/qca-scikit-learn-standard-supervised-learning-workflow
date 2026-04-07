"""
Experiment 1: Scikit-Learn Standard Supervised Learning Workflow
Classification (KNeighborsClassifier on Iris) and Regression (LinearRegression on synthetic data).

Using scikit-learn — Context7 confirmed
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_regression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score


def run_classification_pipeline() -> dict:
    """
    Run end-to-end KNN classification pipeline on the Iris dataset.

    Steps:
        1. Load Iris dataset
        2. Split 70/30 with random_state=42
        3. Fit KNeighborsClassifier(n_neighbors=5)
        4. Predict and evaluate with accuracy_score

    Returns:
        dict with keys: accuracy, y_test, y_pred, X_train, X_test, y_train
    """
    # Step 1: Load Iris dataset
    iris = load_iris()
    X: np.ndarray = iris.data
    y: np.ndarray = iris.target

    # Step 2: Train/test split 70/30
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Step 3: Instantiate and fit KNN classifier
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    # Step 4: Predict on test set
    y_pred: np.ndarray = knn.predict(X_test)

    # Step 5: Evaluate
    accuracy: float = accuracy_score(y_test, y_pred)

    print("=" * 50)
    print("EXP 1 — Classification (KNN on Iris)")
    print("=" * 50)
    print(f"Training samples : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}")
    print(f"Accuracy         : {accuracy:.4f} ({accuracy * 100:.2f}%)")

    return {
        "accuracy": accuracy,
        "y_test": y_test,
        "y_pred": y_pred,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "model": knn,
    }


def run_regression_pipeline() -> dict:
    """
    Run end-to-end LinearRegression pipeline on synthetic data.

    Steps:
        1. Generate synthetic data: make_regression(n_samples=100, n_features=1, noise=10, random_state=42)
        2. Split 70/30 with random_state=42
        3. Fit LinearRegression()
        4. Predict and evaluate with MSE and R²

    Returns:
        dict with keys: mse, r2, y_test, y_pred, X_train, X_test, y_train
    """
    # Step 7: Generate synthetic regression data
    X, y = make_regression(n_samples=100, n_features=1, noise=10, random_state=42)

    # Step 8: Split 70/30
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Fit LinearRegression
    lr = LinearRegression()
    lr.fit(X_train, y_train)

    # Predict
    y_pred: np.ndarray = lr.predict(X_test)

    # Evaluate
    mse: float = mean_squared_error(y_test, y_pred)
    r2: float = r2_score(y_test, y_pred)

    print("\n" + "=" * 50)
    print("EXP 1 — Regression (LinearRegression on synthetic data)")
    print("=" * 50)
    print(f"Training samples : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}")
    print(f"MSE              : {mse:.4f}")
    print(f"R²               : {r2:.4f}")

    return {
        "mse": mse,
        "r2": r2,
        "y_test": y_test,
        "y_pred": y_pred,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "model": lr,
    }


def plot_regression_results(
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    save_path: str = "results/regression_fit.png",
) -> None:
    """
    Plot actual vs predicted values for the regression experiment.

    Args:
        X_test: Test feature array (n_samples, 1)
        y_test: True target values
        y_pred: Predicted target values
        save_path: File path to save the figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X_test, y_test, color="steelblue", label="Actual", alpha=0.7)
    # Sort for clean line plot
    sort_idx = np.argsort(X_test[:, 0])
    ax.plot(X_test[sort_idx], y_pred[sort_idx], color="tomato", linewidth=2, label="Predicted")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Target")
    ax.set_title("LinearRegression: Actual vs Predicted (Synthetic Data)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Regression plot saved to {save_path}")


def run_exp1(results_dir: str = "results") -> dict:
    """
    Run full Experiment 1: classification + regression pipelines.

    Args:
        results_dir: Directory to save output figures

    Returns:
        dict with classification and regression results
    """
    clf_results = run_classification_pipeline()
    reg_results = run_regression_pipeline()

    plot_regression_results(
        reg_results["X_test"],
        reg_results["y_test"],
        reg_results["y_pred"],
        save_path=f"{results_dir}/regression_fit.png",
    )

    return {"classification": clf_results, "regression": reg_results}


if __name__ == "__main__":
    run_exp1()
