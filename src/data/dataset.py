"""Dataset loading and generation.

Provides functions to load built-in scikit-learn datasets (iris, digits, wine)
or generate synthetic classification datasets via make_classification.
"""

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import (
    load_iris,
    load_digits,
    load_wine,
    make_classification,
)
from sklearn.utils import Bunch

logger = logging.getLogger(__name__)

BUILTIN_DATASETS = {
    "iris": load_iris,
    "digits": load_digits,
    "wine": load_wine,
}


def load_builtin_dataset(
    name: str = "iris",
    as_frame: bool = False,
) -> tuple[NDArray, NDArray, list[str], NDArray]:
    """Load a built-in scikit-learn classification dataset.

    Args:
        name: Dataset name. One of 'iris', 'digits', 'wine'.
        as_frame: If True, return data as pandas DataFrame.

    Returns:
        Tuple of (X, y, feature_names, target_names).

    Raises:
        ValueError: If the dataset name is not recognized.
    """
    if name not in BUILTIN_DATASETS:
        raise ValueError(
            f"Unknown dataset '{name}'. Choose from: {list(BUILTIN_DATASETS.keys())}"
        )

    loader = BUILTIN_DATASETS[name]
    dataset: Bunch = loader(as_frame=as_frame)

    logger.info(
        "Loaded '%s' dataset: %d samples, %d features, %d classes",
        name,
        dataset.data.shape[0],
        dataset.data.shape[1],
        len(dataset.target_names),
    )

    return (
        dataset.data,
        dataset.target,
        dataset.feature_names,
        dataset.target_names,
    )


def generate_synthetic_dataset(
    n_samples: int = 1000,
    n_features: int = 20,
    n_informative: int = 10,
    n_classes: int = 2,
    random_state: Optional[int] = 42,
) -> tuple[NDArray, NDArray]:
    """Generate a synthetic classification dataset.

    Args:
        n_samples: Number of samples to generate.
        n_features: Total number of features.
        n_informative: Number of informative features.
        n_classes: Number of target classes.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X, y).
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_features - n_informative,
        n_classes=n_classes,
        random_state=random_state,
    )

    logger.info(
        "Generated synthetic dataset: %d samples, %d features, %d classes",
        n_samples,
        n_features,
        n_classes,
    )

    return X, y
