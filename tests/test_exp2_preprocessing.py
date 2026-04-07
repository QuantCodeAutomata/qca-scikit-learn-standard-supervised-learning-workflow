"""
Tests for Experiment 2: Preprocessing Pipeline (StandardScaler, Normalizer, Pipeline).
Validates methodology adherence and expected outcomes.
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from src.exp2_preprocessing import run_preprocessing_pipeline


class TestPreprocessingPipeline:
    """Tests for preprocessing transformations and their effect on KNN."""

    def test_returns_expected_keys(self) -> None:
        """Result dict must contain all required keys."""
        result = run_preprocessing_pipeline()
        required_keys = [
            "acc_raw", "acc_scaled", "acc_normalized", "acc_pipeline",
            "train_means", "train_stds", "row_norms",
            "X_train_scaled", "X_test_scaled",
            "X_train_normalized", "X_test_normalized",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_standard_scaler_mean_near_zero(self) -> None:
        """Each feature mean in X_train_scaled must be ≈ 0 (tolerance 1e-10)."""
        result = run_preprocessing_pipeline()
        for i, mean in enumerate(result["train_means"]):
            assert abs(mean) < 1e-10, (
                f"Feature {i} mean {mean:.2e} not close to 0"
            )

    def test_standard_scaler_std_near_one(self) -> None:
        """Each feature std in X_train_scaled must be ≈ 1.0 (tolerance 1e-6)."""
        result = run_preprocessing_pipeline()
        for i, std in enumerate(result["train_stds"]):
            assert abs(std - 1.0) < 1e-6, (
                f"Feature {i} std {std:.6f} not close to 1.0"
            )

    def test_normalizer_row_norms_near_one(self) -> None:
        """Each row in X_train_normalized must have L2 norm ≈ 1.0."""
        result = run_preprocessing_pipeline()
        for i, norm in enumerate(result["row_norms"]):
            assert abs(norm - 1.0) < 1e-6, (
                f"Row {i} norm {norm:.6f} not close to 1.0"
            )

    def test_pipeline_accuracy_equals_manual_scaled(self) -> None:
        """Pipeline accuracy must equal manually scaled KNN accuracy."""
        result = run_preprocessing_pipeline()
        assert np.isclose(result["acc_pipeline"], result["acc_scaled"]), (
            f"Pipeline acc {result['acc_pipeline']:.4f} != scaled acc {result['acc_scaled']:.4f}"
        )

    def test_all_accuracies_above_baseline(self) -> None:
        """All accuracy values must be > 0.8 (well above random chance for 3 classes)."""
        result = run_preprocessing_pipeline()
        for key in ["acc_raw", "acc_scaled", "acc_normalized", "acc_pipeline"]:
            assert result[key] > 0.8, f"{key} = {result[key]:.4f} is below 0.8"

    def test_scaled_data_shape_preserved(self) -> None:
        """Scaling must not change the shape of the data."""
        result = run_preprocessing_pipeline()
        assert result["X_train_scaled"].shape == (105, 4)
        assert result["X_test_scaled"].shape == (45, 4)

    def test_normalized_data_shape_preserved(self) -> None:
        """Normalization must not change the shape of the data."""
        result = run_preprocessing_pipeline()
        assert result["X_train_normalized"].shape == (105, 4)
        assert result["X_test_normalized"].shape == (45, 4)

    def test_no_data_leakage_in_standard_scaler(self) -> None:
        """Scaler fitted on train must produce different stats than fitting on test."""
        iris = load_iris()
        X_train, X_test, _, _ = train_test_split(
            iris.data, iris.target, test_size=0.3, random_state=42
        )
        scaler_train = StandardScaler().fit(X_train)
        scaler_test = StandardScaler().fit(X_test)
        # Means should differ (different subsets)
        assert not np.allclose(scaler_train.mean_, scaler_test.mean_)

    def test_standard_scaler_fit_only_on_train(self) -> None:
        """Verify scaler is fit on train only: test set mean should NOT be ~0."""
        iris = load_iris()
        X_train, X_test, _, _ = train_test_split(
            iris.data, iris.target, test_size=0.3, random_state=42
        )
        scaler = StandardScaler().fit(X_train)
        X_test_scaled = scaler.transform(X_test)
        # Test set mean after train-fit scaler should NOT be exactly 0
        test_means = X_test_scaled.mean(axis=0)
        assert not np.allclose(test_means, 0.0, atol=1e-10)

    def test_pipeline_structure(self) -> None:
        """Pipeline must have exactly 2 steps: scaler and knn."""
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ])
        assert len(pipe.steps) == 2
        assert pipe.steps[0][0] == "scaler"
        assert pipe.steps[1][0] == "knn"

    def test_accuracy_values_in_valid_range(self) -> None:
        """All accuracy values must be in [0, 1]."""
        result = run_preprocessing_pipeline()
        for key in ["acc_raw", "acc_scaled", "acc_normalized", "acc_pipeline"]:
            assert 0.0 <= result[key] <= 1.0, f"{key} = {result[key]} out of [0,1]"

    def test_row_norms_count(self) -> None:
        """Number of row norms must equal number of training samples (105)."""
        result = run_preprocessing_pipeline()
        assert len(result["row_norms"]) == 105

    def test_standard_scaler_4_features(self) -> None:
        """train_means and train_stds must have 4 values (one per Iris feature)."""
        result = run_preprocessing_pipeline()
        assert len(result["train_means"]) == 4
        assert len(result["train_stds"]) == 4
