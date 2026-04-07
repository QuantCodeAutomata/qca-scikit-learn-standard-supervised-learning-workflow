"""
Experiment 2: Scikit-Learn Preprocessing Pipeline
StandardScaler, Normalizer, and Pipeline integration on the Iris dataset.

Using scikit-learn — Context7 confirmed
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


def run_preprocessing_pipeline() -> dict:
    """
    Demonstrate StandardScaler and Normalizer preprocessing on Iris,
    compare KNN accuracy on raw vs scaled vs normalized data,
    and verify Pipeline produces equivalent results.

    Steps:
        1. Load Iris; split 70/30 (random_state=42)
        2. Fit StandardScaler on X_train only; transform both sets
        3. Verify mean ≈ 0 and std ≈ 1 per feature on X_train_scaled
        4. Fit Normalizer on X_train only; transform both sets
        5. Verify L2 norm ≈ 1.0 per row on X_train_normalized
        6. Train KNN on raw, standardized, normalized data; compare accuracy
        7. Build Pipeline(StandardScaler + KNN); confirm equivalent accuracy

    Returns:
        dict with accuracy scores and verification statistics
    """
    # Step 1: Load and split
    iris = load_iris()
    X: np.ndarray = iris.data
    y: np.ndarray = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # ------------------------------------------------------------------ #
    # Step 2-3: StandardScaler — fit on train only
    # ------------------------------------------------------------------ #
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_scaled: np.ndarray = scaler.transform(X_train)
    X_test_scaled: np.ndarray = scaler.transform(X_test)

    train_means: np.ndarray = X_train_scaled.mean(axis=0)
    train_stds: np.ndarray = X_train_scaled.std(axis=0)

    print("=" * 55)
    print("EXP 2 — StandardScaler verification (X_train_scaled)")
    print("=" * 55)
    print(f"Feature means (should be ≈ 0): {train_means}")
    print(f"Feature stds  (should be ≈ 1): {train_stds}")

    # ------------------------------------------------------------------ #
    # Step 4-5: Normalizer — fit on train only
    # ------------------------------------------------------------------ #
    normalizer = Normalizer()
    normalizer.fit(X_train)
    X_train_normalized: np.ndarray = normalizer.transform(X_train)
    X_test_normalized: np.ndarray = normalizer.transform(X_test)

    row_norms: np.ndarray = np.linalg.norm(X_train_normalized, axis=1)

    print("\n" + "=" * 55)
    print("EXP 2 — Normalizer verification (X_train_normalized)")
    print("=" * 55)
    print(f"Row L2 norms — mean: {row_norms.mean():.6f}, std: {row_norms.std():.6f}")
    print(f"Min norm: {row_norms.min():.6f}, Max norm: {row_norms.max():.6f}")

    # ------------------------------------------------------------------ #
    # Step 6: KNN accuracy comparison
    # ------------------------------------------------------------------ #
    knn = KNeighborsClassifier(n_neighbors=5)

    # Raw data
    knn.fit(X_train, y_train)
    acc_raw: float = accuracy_score(y_test, knn.predict(X_test))

    # Standardized data
    knn.fit(X_train_scaled, y_train)
    acc_scaled: float = accuracy_score(y_test, knn.predict(X_test_scaled))

    # Normalized data
    knn.fit(X_train_normalized, y_train)
    acc_normalized: float = accuracy_score(y_test, knn.predict(X_test_normalized))

    print("\n" + "=" * 55)
    print("EXP 2 — KNN Accuracy Comparison")
    print("=" * 55)
    print(f"Raw data accuracy        : {acc_raw:.4f}")
    print(f"Standardized accuracy    : {acc_scaled:.4f}")
    print(f"Normalized accuracy      : {acc_normalized:.4f}")

    # ------------------------------------------------------------------ #
    # Step 7: Pipeline — StandardScaler + KNN
    # ------------------------------------------------------------------ #
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ])
    pipeline.fit(X_train, y_train)
    acc_pipeline: float = accuracy_score(y_test, pipeline.predict(X_test))

    print(f"\nPipeline (scaler+knn) accuracy: {acc_pipeline:.4f}")
    print(f"Pipeline == manual scaled: {np.isclose(acc_pipeline, acc_scaled)}")

    return {
        "acc_raw": acc_raw,
        "acc_scaled": acc_scaled,
        "acc_normalized": acc_normalized,
        "acc_pipeline": acc_pipeline,
        "train_means": train_means,
        "train_stds": train_stds,
        "row_norms": row_norms,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train_normalized": X_train_normalized,
        "X_test_normalized": X_test_normalized,
    }


def plot_preprocessing_comparison(
    acc_raw: float,
    acc_scaled: float,
    acc_normalized: float,
    acc_pipeline: float,
    save_path: str = "results/preprocessing_comparison.png",
) -> None:
    """
    Bar chart comparing KNN accuracy under different preprocessing strategies.

    Args:
        acc_raw: Accuracy on raw (unscaled) data
        acc_scaled: Accuracy after StandardScaler
        acc_normalized: Accuracy after Normalizer
        acc_pipeline: Accuracy via sklearn Pipeline
        save_path: File path to save the figure
    """
    labels = ["Raw", "StandardScaler", "Normalizer", "Pipeline\n(Scaler+KNN)"]
    values = [acc_raw, acc_scaled, acc_normalized, acc_pipeline]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black", width=0.5)
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel("Accuracy")
    ax.set_title("KNN Accuracy: Raw vs Preprocessed (Iris Dataset)")
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Preprocessing comparison plot saved to {save_path}")


def run_exp2(results_dir: str = "results") -> dict:
    """
    Run full Experiment 2: preprocessing pipeline.

    Args:
        results_dir: Directory to save output figures

    Returns:
        dict with preprocessing and accuracy results
    """
    results = run_preprocessing_pipeline()
    plot_preprocessing_comparison(
        results["acc_raw"],
        results["acc_scaled"],
        results["acc_normalized"],
        results["acc_pipeline"],
        save_path=f"{results_dir}/preprocessing_comparison.png",
    )
    return results


if __name__ == "__main__":
    run_exp2()
