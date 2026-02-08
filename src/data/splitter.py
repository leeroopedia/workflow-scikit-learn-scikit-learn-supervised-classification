"""Train/test splitting utilities.

Wraps sklearn.model_selection.train_test_split with logging and validation.
"""

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def split_dataset(
    X: NDArray,
    y: NDArray,
    test_size: float = 0.2,
    stratify: bool = True,
    random_state: Optional[int] = 42,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Split features and labels into training and test sets.

    Args:
        X: Feature matrix of shape (n_samples, n_features).
        y: Target vector of shape (n_samples,).
        test_size: Proportion of the dataset to include in the test split.
        stratify: If True, use stratified splitting to preserve class proportions.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    stratify_labels = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=stratify_labels,
        random_state=random_state,
    )

    logger.info(
        "Split dataset: %d train samples, %d test samples (test_size=%.2f, stratify=%s)",
        X_train.shape[0],
        X_test.shape[0],
        test_size,
        stratify,
    )

    return X_train, X_test, y_train, y_test
