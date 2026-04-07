"""
Tests for Experiment 4: Model Evaluation and Hyperparameter Tuning.
Validates cross-validation, GridSearchCV, and classification report methodology.
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from src.exp4_model_evaluation import (
    run_cross_validation,
    run_grid_search,
    evaluate_best_model,
    run_exp4,
)


@pytest.fixture
def iris_data():
    """Provide Iris dataset split for tests."""
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.3, random_state=42
    )
    return iris.data, iris.target, X_train, X_test, y_train, y_test


class TestCrossValidation:
    """Tests for 5-fold cross-validation."""

    def test_cv_returns_expected_keys(self, iris_data) -> None:
        """Result dict must contain cv_scores, cv_mean, cv_std."""
        X, y, *_ = iris_data
        result = run_cross_validation(X, y)
        for key in ["cv_scores", "cv_mean", "cv_std"]:
            assert key in result

    def test_cv_scores_length_is_5(self, iris_data) -> None:
        """5-fold CV must return exactly 5 scores."""
        X, y, *_ = iris_data
        result = run_cross_validation(X, y)
        assert len(result["cv_scores"]) == 5

    def test_cv_mean_accuracy_above_0_95(self, iris_data) -> None:
        """Mean CV accuracy for KNN(k=5) on Iris must be ≥ 0.95."""
        X, y, *_ = iris_data
        result = run_cross_validation(X, y)
        assert result["cv_mean"] >= 0.95, (
            f"CV mean {result['cv_mean']:.4f} below expected 0.95"
        )

    def test_cv_scores_all_in_valid_range(self, iris_data) -> None:
        """All CV fold scores must be in [0, 1]."""
        X, y, *_ = iris_data
        result = run_cross_validation(X, y)
        assert all(0.0 <= s <= 1.0 for s in result["cv_scores"])

    def test_cv_std_is_small(self, iris_data) -> None:
        """CV std should be < 0.05 for stable Iris dataset."""
        X, y, *_ = iris_data
        result = run_cross_validation(X, y)
        assert result["cv_std"] < 0.05, (
            f"CV std {result['cv_std']:.4f} is unexpectedly large"
        )

    def test_cv_mean_equals_mean_of_scores(self, iris_data) -> None:
        """cv_mean must equal np.mean(cv_scores)."""
        X, y, *_ = iris_data
        result = run_cross_validation(X, y)
        assert np.isclose(result["cv_mean"], np.mean(result["cv_scores"]))

    def test_cv_std_equals_std_of_scores(self, iris_data) -> None:
        """cv_std must equal np.std(cv_scores)."""
        X, y, *_ = iris_data
        result = run_cross_validation(X, y)
        assert np.isclose(result["cv_std"], np.std(result["cv_scores"]))


class TestGridSearch:
    """Tests for GridSearchCV hyperparameter tuning."""

    def test_grid_search_returns_gridsearchcv(self, iris_data) -> None:
        """run_grid_search must return a fitted GridSearchCV object."""
        _, _, X_train, _, y_train, _ = iris_data
        gs = run_grid_search(X_train, y_train)
        assert isinstance(gs, GridSearchCV)

    def test_best_params_contains_n_neighbors_and_metric(self, iris_data) -> None:
        """best_params_ must contain 'n_neighbors' and 'metric' keys."""
        _, _, X_train, _, y_train, _ = iris_data
        gs = run_grid_search(X_train, y_train)
        assert "n_neighbors" in gs.best_params_
        assert "metric" in gs.best_params_

    def test_best_n_neighbors_in_search_space(self, iris_data) -> None:
        """Best n_neighbors must be one of [1, 3, 5, 7, 9, 11]."""
        _, _, X_train, _, y_train, _ = iris_data
        gs = run_grid_search(X_train, y_train)
        assert gs.best_params_["n_neighbors"] in [1, 3, 5, 7, 9, 11]

    def test_best_metric_in_search_space(self, iris_data) -> None:
        """Best metric must be 'euclidean' or 'manhattan'."""
        _, _, X_train, _, y_train, _ = iris_data
        gs = run_grid_search(X_train, y_train)
        assert gs.best_params_["metric"] in ["euclidean", "manhattan"]

    def test_best_cv_score_above_0_95(self, iris_data) -> None:
        """Best CV score from GridSearch must be ≥ 0.95."""
        _, _, X_train, _, y_train, _ = iris_data
        gs = run_grid_search(X_train, y_train)
        assert gs.best_score_ >= 0.95, (
            f"Best CV score {gs.best_score_:.4f} below expected 0.95"
        )

    def test_grid_search_evaluates_all_combinations(self, iris_data) -> None:
        """GridSearch must evaluate 6 n_neighbors × 2 metrics = 12 combinations."""
        _, _, X_train, _, y_train, _ = iris_data
        gs = run_grid_search(X_train, y_train)
        assert len(gs.cv_results_["params"]) == 12

    def test_cv_results_contains_mean_test_score(self, iris_data) -> None:
        """cv_results_ must contain 'mean_test_score' key."""
        _, _, X_train, _, y_train, _ = iris_data
        gs = run_grid_search(X_train, y_train)
        assert "mean_test_score" in gs.cv_results_

    def test_cv_results_contains_train_score(self, iris_data) -> None:
        """cv_results_ must contain 'mean_train_score' (return_train_score=True)."""
        _, _, X_train, _, y_train, _ = iris_data
        gs = run_grid_search(X_train, y_train)
        assert "mean_train_score" in gs.cv_results_


class TestEvaluateBestModel:
    """Tests for best model evaluation on held-out test set."""

    def test_evaluate_returns_expected_keys(self, iris_data) -> None:
        """Result dict must contain y_pred, classification_report, confusion_matrix."""
        _, _, X_train, X_test, y_train, y_test = iris_data
        gs = run_grid_search(X_train, y_train)
        result = evaluate_best_model(gs, X_test, y_test)
        for key in ["y_pred", "classification_report", "confusion_matrix", "confusion_matrix_df"]:
            assert key in result

    def test_confusion_matrix_shape(self, iris_data) -> None:
        """Confusion matrix must be 3×3 for 3-class Iris."""
        _, _, X_train, X_test, y_train, y_test = iris_data
        gs = run_grid_search(X_train, y_train)
        result = evaluate_best_model(gs, X_test, y_test)
        assert result["confusion_matrix"].shape == (3, 3)

    def test_confusion_matrix_sum_equals_test_size(self, iris_data) -> None:
        """Sum of confusion matrix must equal number of test samples (45)."""
        _, _, X_train, X_test, y_train, y_test = iris_data
        gs = run_grid_search(X_train, y_train)
        result = evaluate_best_model(gs, X_test, y_test)
        assert result["confusion_matrix"].sum() == 45

    def test_y_pred_shape_matches_y_test(self, iris_data) -> None:
        """y_pred shape must match y_test shape."""
        _, _, X_train, X_test, y_train, y_test = iris_data
        gs = run_grid_search(X_train, y_train)
        result = evaluate_best_model(gs, X_test, y_test)
        assert result["y_pred"].shape == y_test.shape

    def test_classification_report_contains_class_names(self, iris_data) -> None:
        """Classification report must mention all three Iris class names."""
        _, _, X_train, X_test, y_train, y_test = iris_data
        gs = run_grid_search(X_train, y_train)
        result = evaluate_best_model(gs, X_test, y_test)
        report = result["classification_report"]
        for name in ["setosa", "versicolor", "virginica"]:
            assert name in report, f"'{name}' not found in classification report"

    def test_test_accuracy_above_0_95(self, iris_data) -> None:
        """Best model test accuracy must be ≥ 0.95."""
        _, _, X_train, X_test, y_train, y_test = iris_data
        gs = run_grid_search(X_train, y_train)
        result = evaluate_best_model(gs, X_test, y_test)
        acc = accuracy_score(y_test, result["y_pred"])
        assert acc >= 0.95, f"Test accuracy {acc:.4f} below expected 0.95"

    def test_misclassifications_at_most_3(self, iris_data) -> None:
        """Best model should have ≤ 3 misclassifications on 45-sample test set."""
        _, _, X_train, X_test, y_train, y_test = iris_data
        gs = run_grid_search(X_train, y_train)
        result = evaluate_best_model(gs, X_test, y_test)
        misclassified = int((result["y_pred"] != y_test).sum())
        assert misclassified <= 3, f"Too many misclassifications: {misclassified}"

    def test_setosa_perfectly_classified(self, iris_data) -> None:
        """Setosa (class 0) should be perfectly classified (no misclassifications)."""
        _, _, X_train, X_test, y_train, y_test = iris_data
        gs = run_grid_search(X_train, y_train)
        result = evaluate_best_model(gs, X_test, y_test)
        cm = result["confusion_matrix"]
        # Setosa is row 0; off-diagonal elements in row 0 should be 0
        setosa_errors = cm[0, 1] + cm[0, 2]
        assert setosa_errors == 0, f"Setosa misclassified {setosa_errors} times"


class TestRunExp4Integration:
    """Integration test for the full Experiment 4 pipeline."""

    def test_run_exp4_returns_all_keys(self, tmp_path) -> None:
        """run_exp4 must return a dict with all expected keys."""
        result = run_exp4(results_dir=str(tmp_path))
        for key in [
            "cv_scores", "cv_mean", "cv_std",
            "best_params", "best_cv_score",
            "y_pred", "classification_report", "confusion_matrix",
        ]:
            assert key in result, f"Missing key: {key}"

    def test_run_exp4_saves_plots(self, tmp_path) -> None:
        """run_exp4 must save confusion_matrix.png and gridsearch_heatmap.png."""
        run_exp4(results_dir=str(tmp_path))
        assert (tmp_path / "confusion_matrix.png").exists()
        assert (tmp_path / "gridsearch_heatmap.png").exists()
