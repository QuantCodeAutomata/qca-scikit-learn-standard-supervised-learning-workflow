"""
Tests for Experiment 3: Unsupervised Learning (K-Means + PCA).
Validates methodology adherence and expected outcomes.
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

from src.exp3_unsupervised import run_kmeans_pca


class TestKMeansPCA:
    """Tests for K-Means clustering and PCA on Iris dataset."""

    def test_returns_expected_keys(self) -> None:
        """Result dict must contain all required keys."""
        result = run_kmeans_pca()
        required_keys = [
            "labels", "inertia", "silhouette_score", "ari",
            "X_pca", "explained_variance_ratio", "cumulative_evr",
            "X_scaled", "y_true",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_kmeans_produces_3_clusters(self) -> None:
        """K-Means with n_clusters=3 must produce exactly 3 unique labels."""
        result = run_kmeans_pca()
        assert len(np.unique(result["labels"])) == 3

    def test_labels_length_equals_dataset_size(self) -> None:
        """Labels array must have 150 entries (full Iris dataset)."""
        result = run_kmeans_pca()
        assert len(result["labels"]) == 150

    def test_silhouette_score_range(self) -> None:
        """Silhouette score must be in [-1, 1] and > 0.4 for well-separated Iris clusters."""
        result = run_kmeans_pca()
        assert -1.0 <= result["silhouette_score"] <= 1.0
        assert result["silhouette_score"] > 0.4, (
            f"Silhouette score {result['silhouette_score']:.4f} below expected 0.4"
        )

    def test_inertia_is_positive(self) -> None:
        """Inertia must be a positive float."""
        result = run_kmeans_pca()
        assert result["inertia"] > 0.0

    def test_adjusted_rand_index_above_threshold(self) -> None:
        """ARI vs true labels must be > 0.55 (meaningful cluster recovery).
        Note: K-Means on Iris typically achieves ARI ~0.62 due to versicolor/virginica overlap.
        """
        result = run_kmeans_pca()
        assert result["ari"] > 0.55, (
            f"ARI {result['ari']:.4f} below expected 0.55"
        )

    def test_pca_output_shape(self) -> None:
        """PCA output must have shape (150, 2)."""
        result = run_kmeans_pca()
        assert result["X_pca"].shape == (150, 2)

    def test_pca_explained_variance_ratio_sums_to_cumulative(self) -> None:
        """Cumulative EVR must equal sum of individual EVRs."""
        result = run_kmeans_pca()
        expected_cumulative = float(np.sum(result["explained_variance_ratio"]))
        assert np.isclose(result["cumulative_evr"], expected_cumulative)

    def test_pca_cumulative_variance_above_95_percent(self) -> None:
        """First 2 PCs of standardized Iris must explain ≥ 95% of variance."""
        result = run_kmeans_pca()
        assert result["cumulative_evr"] >= 0.95, (
            f"Cumulative EVR {result['cumulative_evr']:.4f} below 0.95"
        )

    def test_pca_pc1_explains_most_variance(self) -> None:
        """PC1 must explain more variance than PC2."""
        result = run_kmeans_pca()
        evr = result["explained_variance_ratio"]
        assert evr[0] > evr[1], "PC1 should explain more variance than PC2"

    def test_pca_pc1_variance_above_70_percent(self) -> None:
        """PC1 should explain ≥ 70% of variance for standardized Iris."""
        result = run_kmeans_pca()
        assert result["explained_variance_ratio"][0] >= 0.70, (
            f"PC1 EVR {result['explained_variance_ratio'][0]:.4f} below 0.70"
        )

    def test_explained_variance_ratios_sum_to_at_most_one(self) -> None:
        """Sum of all explained variance ratios must be ≤ 1.0."""
        result = run_kmeans_pca()
        assert np.sum(result["explained_variance_ratio"]) <= 1.0 + 1e-10

    def test_scaled_data_shape(self) -> None:
        """Scaled data must have shape (150, 4)."""
        result = run_kmeans_pca()
        assert result["X_scaled"].shape == (150, 4)

    def test_scaled_data_mean_near_zero(self) -> None:
        """Standardized full dataset must have feature means ≈ 0."""
        result = run_kmeans_pca()
        means = result["X_scaled"].mean(axis=0)
        assert np.allclose(means, 0.0, atol=1e-10)

    def test_kmeans_reproducibility(self) -> None:
        """Two runs with same random_state must produce identical inertia."""
        r1 = run_kmeans_pca()
        r2 = run_kmeans_pca()
        assert np.isclose(r1["inertia"], r2["inertia"])

    def test_silhouette_score_consistency(self) -> None:
        """Manually computed silhouette score must match returned value."""
        result = run_kmeans_pca()
        manual_sil = silhouette_score(result["X_scaled"], result["labels"])
        assert np.isclose(result["silhouette_score"], manual_sil)

    def test_ari_bounded(self) -> None:
        """ARI must be in [-0.5, 1.0]."""
        result = run_kmeans_pca()
        assert -0.5 <= result["ari"] <= 1.0

    def test_kmeans_with_single_cluster_raises_silhouette_error(self) -> None:
        """Silhouette score requires at least 2 clusters; single cluster should raise."""
        iris = load_iris()
        X = StandardScaler().fit_transform(iris.data)
        km = KMeans(n_clusters=1, random_state=42, n_init=10)
        km.fit(X)
        with pytest.raises(ValueError):
            silhouette_score(X, km.labels_)
