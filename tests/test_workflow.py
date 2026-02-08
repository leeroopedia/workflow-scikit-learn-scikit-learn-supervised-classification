"""Tests for the supervised classification workflow."""

import numpy as np
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_builtin_dataset, generate_synthetic_dataset
from src.data.splitter import split_dataset
from src.models.classifier import create_classifier, AVAILABLE_CLASSIFIERS
from src.training.trainer import train_model
from src.evaluation.metrics import (
    predict_labels,
    compute_accuracy,
    compute_classification_report,
    compute_confusion_matrix,
    evaluate_model,
)


class TestDatasetLoading:
    def test_load_iris(self):
        X, y, feature_names, target_names = load_builtin_dataset("iris")
        assert X.shape == (150, 4)
        assert y.shape == (150,)
        assert len(feature_names) == 4
        assert len(target_names) == 3

    def test_load_wine(self):
        X, y, feature_names, target_names = load_builtin_dataset("wine")
        assert X.shape[0] == 178
        assert len(target_names) == 3

    def test_load_unknown_dataset(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_builtin_dataset("nonexistent")

    def test_generate_synthetic(self):
        X, y = generate_synthetic_dataset(n_samples=200, n_features=10, n_informative=5, n_classes=3)
        assert X.shape == (200, 10)
        assert y.shape == (200,)
        assert len(np.unique(y)) == 3


class TestSplitter:
    def test_split_proportions(self):
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.3, stratify=False)
        assert X_train.shape[0] == 70
        assert X_test.shape[0] == 30

    def test_split_stratified(self):
        X = np.random.randn(100, 5)
        y = np.array([0] * 80 + [1] * 20)
        X_train, X_test, _, y_test = split_dataset(X, y, test_size=0.2, stratify=True)
        # Stratified split should preserve approximate class proportions
        test_ratio = np.mean(y_test == 1)
        assert 0.1 <= test_ratio <= 0.3


class TestClassifier:
    def test_create_all_classifiers(self):
        for name in AVAILABLE_CLASSIFIERS:
            model = create_classifier(name)
            assert hasattr(model, "fit")
            assert hasattr(model, "predict")

    def test_create_with_custom_params(self):
        model = create_classifier("logistic_regression", params={"C": 0.5})
        assert model.C == 0.5

    def test_create_unknown_classifier(self):
        with pytest.raises(ValueError, match="Unknown classifier"):
            create_classifier("nonexistent")


class TestTraining:
    def test_train_model(self):
        X, y = generate_synthetic_dataset(n_samples=100, n_features=5, n_informative=3)
        model = create_classifier("logistic_regression")
        model = train_model(model, X, y)
        assert hasattr(model, "coef_")


class TestEvaluation:
    @pytest.fixture
    def trained_model(self):
        X, y, _, _ = load_builtin_dataset("iris")
        X_train, X_test, y_train, y_test = split_dataset(X, y)
        model = create_classifier("logistic_regression")
        model = train_model(model, X_train, y_train)
        return model, X_test, y_test

    def test_predict_labels(self, trained_model):
        model, X_test, _ = trained_model
        y_pred = predict_labels(model, X_test)
        assert y_pred.shape[0] == X_test.shape[0]

    def test_compute_accuracy(self, trained_model):
        model, X_test, y_test = trained_model
        y_pred = predict_labels(model, X_test)
        acc = compute_accuracy(y_test, y_pred)
        assert 0.0 <= acc <= 1.0

    def test_compute_report(self, trained_model):
        model, X_test, y_test = trained_model
        y_pred = predict_labels(model, X_test)
        report = compute_classification_report(y_test, y_pred)
        assert isinstance(report, str)
        assert "precision" in report

    def test_compute_confusion_matrix(self, trained_model):
        model, X_test, y_test = trained_model
        y_pred = predict_labels(model, X_test)
        cm = compute_confusion_matrix(y_test, y_pred)
        assert cm.shape[0] == cm.shape[1]

    def test_evaluate_model(self, trained_model):
        model, X_test, y_test = trained_model
        results = evaluate_model(model, X_test, y_test)
        assert "accuracy" in results
        assert "report" in results
        assert "confusion_matrix" in results
        assert results["accuracy"] > 0.8  # Iris with logistic regression should exceed 80%
