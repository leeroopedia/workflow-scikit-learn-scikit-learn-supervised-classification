"""Model training.

Handles fitting a classifier to training data and returning the fitted model.
"""

import logging
import time

import numpy as np
from numpy.typing import NDArray
from sklearn.base import ClassifierMixin

logger = logging.getLogger(__name__)


def train_model(
    model: ClassifierMixin,
    X_train: NDArray,
    y_train: NDArray,
) -> ClassifierMixin:
    """Fit a classifier on the training data.

    Args:
        model: An unfitted scikit-learn classifier.
        X_train: Training features of shape (n_samples, n_features).
        y_train: Training labels of shape (n_samples,).

    Returns:
        The fitted classifier.
    """
    logger.info(
        "Training %s on %d samples with %d features...",
        type(model).__name__,
        X_train.shape[0],
        X_train.shape[1],
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start_time

    logger.info(
        "Training completed in %.3f seconds. Classes learned: %s",
        elapsed,
        model.classes_,
    )

    return model
