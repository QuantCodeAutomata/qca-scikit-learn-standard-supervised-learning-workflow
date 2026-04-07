"""
Experiment 3: Scikit-Learn Unsupervised Learning
K-Means Clustering and PCA Dimensionality Reduction on the Iris dataset.

Using scikit-learn — Context7 confirmed
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score


def run_kmeans_pca() -> dict:
    """
    Apply K-Means clustering and PCA to the Iris dataset (unsupervised setting).

    Steps:
        1. Load Iris; use only X (ignore y)
        2. Standardize X with StandardScaler (fit+transform on full dataset)
        3. Fit KMeans(n_clusters=3, random_state=42, n_init=10)
        4. Retrieve labels, inertia, silhouette score
        5. Apply PCA(n_components=2); print explained variance ratios
        6. Compute adjusted Rand index vs true labels

    Returns:
        dict with clustering metrics, PCA results, and labels
    """
    # Step 1: Load Iris (unsupervised — ignore y for clustering)
    iris = load_iris()
    X: np.ndarray = iris.data
    y_true: np.ndarray = iris.target  # kept only for ARI evaluation

    # Step 2: Standardize full dataset (unsupervised — no train/test split)
    scaler = StandardScaler()
    X_scaled: np.ndarray = scaler.fit_transform(X)

    # Step 3: K-Means with 3 clusters
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(X_scaled)

    # Step 4: Retrieve clustering results
    labels: np.ndarray = kmeans.labels_
    inertia: float = kmeans.inertia_
    sil_score: float = silhouette_score(X_scaled, labels)
    ari: float = adjusted_rand_score(y_true, labels)

    print("=" * 55)
    print("EXP 3 — K-Means Clustering (Iris, standardized)")
    print("=" * 55)
    print(f"Inertia          : {inertia:.4f}")
    print(f"Silhouette Score : {sil_score:.4f}")
    print(f"Adjusted Rand Index (vs true labels): {ari:.4f}")

    # Step 5: PCA — reduce to 2 components
    pca = PCA(n_components=2)
    X_pca: np.ndarray = pca.fit_transform(X_scaled)

    evr: np.ndarray = pca.explained_variance_ratio_
    cumulative_evr: float = float(np.cumsum(evr)[-1])

    print("\n" + "=" * 55)
    print("EXP 3 — PCA Explained Variance")
    print("=" * 55)
    print(f"PC1 explained variance ratio : {evr[0]:.4f} ({evr[0]*100:.2f}%)")
    print(f"PC2 explained variance ratio : {evr[1]:.4f} ({evr[1]*100:.2f}%)")
    print(f"Cumulative (PC1+PC2)         : {cumulative_evr:.4f} ({cumulative_evr*100:.2f}%)")

    return {
        "labels": labels,
        "inertia": inertia,
        "silhouette_score": sil_score,
        "ari": ari,
        "X_pca": X_pca,
        "explained_variance_ratio": evr,
        "cumulative_evr": cumulative_evr,
        "X_scaled": X_scaled,
        "y_true": y_true,
    }


def plot_pca_kmeans(
    X_pca: np.ndarray,
    labels: np.ndarray,
    explained_variance_ratio: np.ndarray,
    save_path: str = "results/pca_kmeans_iris.png",
) -> None:
    """
    Scatter plot of PCA-reduced Iris data colored by K-Means cluster labels.

    Args:
        X_pca: PCA-transformed data, shape (150, 2)
        labels: K-Means cluster labels, shape (150,)
        explained_variance_ratio: Explained variance per PC, shape (2,)
        save_path: File path to save the figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels,
        cmap="viridis",
        edgecolors="k",
        linewidths=0.4,
        s=60,
        alpha=0.85,
    )
    ax.set_xlabel(f"PC1 ({explained_variance_ratio[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained_variance_ratio[1]*100:.1f}% variance)")
    ax.set_title("PCA of Iris with KMeans Clusters")

    # Legend for cluster labels
    handles, _ = scatter.legend_elements()
    ax.legend(handles, [f"Cluster {i}" for i in range(len(handles))], title="Cluster")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"PCA/KMeans plot saved to {save_path}")


def run_exp3(results_dir: str = "results") -> dict:
    """
    Run full Experiment 3: K-Means + PCA on Iris.

    Args:
        results_dir: Directory to save output figures

    Returns:
        dict with clustering and PCA results
    """
    results = run_kmeans_pca()
    plot_pca_kmeans(
        results["X_pca"],
        results["labels"],
        results["explained_variance_ratio"],
        save_path=f"{results_dir}/pca_kmeans_iris.png",
    )
    return results


if __name__ == "__main__":
    run_exp3()
