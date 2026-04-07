"""
Tests for Experiment 1: Supervised Learning (Classification + Regression).
Validates methodology adherence and expected outcomes from the paper.
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_regression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

from src.exp1_supervised_learning import (
    run_classification_pipeline,
    run_regression_pipeline,
)


# ------------------------------------------------------------------ #
# Classification tests
# ------------------------------------------------------------------ #

class TestClassificationPipeline:
    """Tests for KNN classification on Iris dataset."""

    def test_classification_returns_expected_keys(self) -> None:
        """Result dict must contain all required keys."""
        result = run_classification_pipeline()
        for key in ["accuracy", "y_test", "y_pred", "X_train", "X_test", "y_train", "model"]:
            assert key in result, f"Missing key: {key}"

    def test_classification_accuracy_range(self) -> None:
        """KNN accuracy on Iris test set should be between 0.96 and 1.0."""
        result = run_classification_pipeline()
        assert 0.96 <= result["accuracy"] <= 1.0, (
            f"Accuracy {result['accuracy']:.4f} outside expected range [0.96, 1.0]"
        )

    def test_train_test_split_sizes(self) -> None:
        """70/30 split: train=105, test=45 for 150-sample Iris."""
        result = run_classification_pipeline()
        assert len(result["X_train"]) == 105, f"Expected 105 train samples, got {len(result['X_train'])}"
        assert len(result["X_test"]) == 45, f"Expected 45 test samples, got {len(result['X_test'])}"

    def test_prediction_shape_matches_test_labels(self) -> None:
        """y_pred shape must match y_test shape."""
        result = run_classification_pipeline()
        assert result["y_pred"].shape == result["y_test"].shape

    def test_predictions_are_valid_class_labels(self) -> None:
        """All predictions must be in {0, 1, 2} for Iris."""
        result = run_classification_pipeline()
        assert set(result["y_pred"]).issubset({0, 1, 2})

    def test_model_is_knn_with_5_neighbors(self) -> None:
        """Model must be KNeighborsClassifier with n_neighbors=5."""
        result = run_classification_pipeline()
        assert isinstance(result["model"], KNeighborsClassifier)
        assert result["model"].n_neighbors == 5

    def test_reproducibility_with_random_state_42(self) -> None:
        """Two runs must produce identical accuracy (deterministic split)."""
        r1 = run_classification_pipeline()
        r2 = run_classification_pipeline()
        assert r1["accuracy"] == r2["accuracy"]

    def test_accuracy_score_consistency(self) -> None:
        """Manually computed accuracy must match returned value."""
        result = run_classification_pipeline()
        manual_acc = accuracy_score(result["y_test"], result["y_pred"])
        assert np.isclose(result["accuracy"], manual_acc)

    def test_iris_has_4_features(self) -> None:
        """Iris dataset must have 4 features."""
        result = run_classification_pipeline()
        assert result["X_train"].shape[1] == 4

    def test_classification_with_single_sample(self) -> None:
        """KNN should predict a valid class for a single sample."""
        iris = load_iris()
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(iris.data, iris.target)
        pred = knn.predict(iris.data[:1])
        assert pred[0] in {0, 1, 2}


# ------------------------------------------------------------------ #
# Regression tests
# ------------------------------------------------------------------ #

class TestRegressionPipeline:
    """Tests for LinearRegression on synthetic data."""

    def test_regression_returns_expected_keys(self) -> None:
        """Result dict must contain all required keys."""
        result = run_regression_pipeline()
        for key in ["mse", "r2", "y_test", "y_pred", "X_train", "X_test", "y_train", "model"]:
            assert key in result, f"Missing key: {key}"

    def test_r2_is_positive_and_high(self) -> None:
        """R² on synthetic data (noise=10) should be > 0.8."""
        result = run_regression_pipeline()
        assert result["r2"] > 0.8, f"R² {result['r2']:.4f} is too low"

    def test_r2_bounded_above_by_one(self) -> None:
        """R² must be ≤ 1.0."""
        result = run_regression_pipeline()
        assert result["r2"] <= 1.0

    def test_mse_is_positive(self) -> None:
        """MSE must be non-negative."""
        result = run_regression_pipeline()
        assert result["mse"] >= 0.0

    def test_mse_reflects_noise_level(self) -> None:
        """MSE should be in a reasonable range given noise=10 (std≈10, MSE≈100)."""
        result = run_regression_pipeline()
        # With noise=10, MSE on test set should be roughly between 50 and 300
        assert 50 <= result["mse"] <= 300, f"MSE {result['mse']:.2f} outside expected range"

    def test_regression_train_test_split_sizes(self) -> None:
        """70/30 split: train=70, test=30 for 100-sample synthetic data."""
        result = run_regression_pipeline()
        assert len(result["X_train"]) == 70
        assert len(result["X_test"]) == 30

    def test_model_is_linear_regression(self) -> None:
        """Model must be LinearRegression."""
        result = run_regression_pipeline()
        assert isinstance(result["model"], LinearRegression)

    def test_prediction_shape_matches_test_labels(self) -> None:
        """y_pred shape must match y_test shape."""
        result = run_regression_pipeline()
        assert result["y_pred"].shape == result["y_test"].shape

    def test_mse_r2_consistency(self) -> None:
        """Manually computed MSE and R² must match returned values."""
        result = run_regression_pipeline()
        manual_mse = mean_squared_error(result["y_test"], result["y_pred"])
        manual_r2 = r2_score(result["y_test"], result["y_pred"])
        assert np.isclose(result["mse"], manual_mse)
        assert np.isclose(result["r2"], manual_r2)

    def test_synthetic_data_has_1_feature(self) -> None:
        """Synthetic regression data must have 1 feature."""
        result = run_regression_pipeline()
        assert result["X_train"].shape[1] == 1

    def test_regression_with_extreme_noise(self) -> None:
        """With very high noise, R² should still be computable (not NaN)."""
        X, y = make_regression(n_samples=50, n_features=1, noise=1000, random_state=0)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        r2 = r2_score(y_test, lr.predict(X_test))
        assert not np.isnan(r2)
