"""Classification metrics and prediction.

Wraps scikit-learn's prediction and metric functions with logging
and a convenience function that runs the full evaluation pipeline.
"""

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from sklearn.base import ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

logger = logging.getLogger(__name__)


def predict_labels(
    model: ClassifierMixin,
    X: NDArray,
) -> NDArray:
    """Generate class predictions using a fitted model.

    Args:
        model: A fitted scikit-learn classifier.
        X: Feature matrix of shape (n_samples, n_features).

    Returns:
        Predicted labels of shape (n_samples,).
    """
    y_pred = model.predict(X)
    logger.info("Generated predictions for %d samples", X.shape[0])
    return y_pred


def compute_accuracy(
    y_true: NDArray,
    y_pred: NDArray,
) -> float:
    """Compute classification accuracy.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Accuracy as a float between 0 and 1.
    """
    acc = accuracy_score(y_true, y_pred)
    logger.info("Accuracy: %.4f", acc)
    return acc


def compute_classification_report(
    y_true: NDArray,
    y_pred: NDArray,
    target_names: Optional[list[str]] = None,
    output_dict: bool = False,
) -> str | dict:
    """Generate a detailed classification report.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        target_names: Display names for target classes.
        output_dict: If True, return as dict instead of string.

    Returns:
        Classification report as string or dict.
    """
    report = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        output_dict=output_dict,
    )
    if isinstance(report, str):
        logger.info("Classification Report:\n%s", report)
    return report


def compute_confusion_matrix(
    y_true: NDArray,
    y_pred: NDArray,
) -> NDArray:
    """Compute the confusion matrix.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Confusion matrix of shape (n_classes, n_classes).
    """
    cm = confusion_matrix(y_true, y_pred)
    logger.info("Confusion Matrix:\n%s", cm)
    return cm


def evaluate_model(
    model: ClassifierMixin,
    X_test: NDArray,
    y_test: NDArray,
    target_names: Optional[list[str]] = None,
) -> dict:
    """Run the full evaluation pipeline: predict, compute accuracy, report, and confusion matrix.

    Args:
        model: A fitted scikit-learn classifier.
        X_test: Test features of shape (n_samples, n_features).
        y_test: Test labels of shape (n_samples,).
        target_names: Optional display names for target classes.

    Returns:
        Dictionary containing 'y_pred', 'accuracy', 'report', 'report_dict',
        and 'confusion_matrix'.
    """
    y_pred = predict_labels(model, X_test)
    acc = compute_accuracy(y_test, y_pred)
    report_str = compute_classification_report(y_test, y_pred, target_names=target_names)
    report_dict = compute_classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True
    )
    cm = compute_confusion_matrix(y_test, y_pred)

    return {
        "y_pred": y_pred,
        "accuracy": acc,
        "report": report_str,
        "report_dict": report_dict,
        "confusion_matrix": cm,
    }
