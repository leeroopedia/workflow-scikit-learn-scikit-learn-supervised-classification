"""Classifier instantiation.

Provides a factory function to create scikit-learn classifier instances
by name with configurable hyperparameters.
"""

import logging
from typing import Any, Optional

from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)

AVAILABLE_CLASSIFIERS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "svc": SVC,
    "knn": KNeighborsClassifier,
    "decision_tree": DecisionTreeClassifier,
}

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"max_iter": 200, "random_state": 42},
    "random_forest": {"n_estimators": 100, "random_state": 42},
    "gradient_boosting": {"n_estimators": 100, "random_state": 42},
    "svc": {"kernel": "rbf", "random_state": 42},
    "knn": {"n_neighbors": 5},
    "decision_tree": {"random_state": 42},
}


def create_classifier(
    name: str = "logistic_regression",
    params: Optional[dict[str, Any]] = None,
) -> ClassifierMixin:
    """Create a classifier instance by name.

    Args:
        name: Classifier name. One of: logistic_regression, random_forest,
            gradient_boosting, svc, knn, decision_tree.
        params: Optional hyperparameters to override defaults.

    Returns:
        An unfitted scikit-learn classifier instance.

    Raises:
        ValueError: If the classifier name is not recognized.
    """
    if name not in AVAILABLE_CLASSIFIERS:
        raise ValueError(
            f"Unknown classifier '{name}'. Choose from: {list(AVAILABLE_CLASSIFIERS.keys())}"
        )

    cls = AVAILABLE_CLASSIFIERS[name]
    merged_params = {**DEFAULT_PARAMS.get(name, {}), **(params or {})}

    model = cls(**merged_params)

    logger.info("Created classifier: %s with params %s", name, merged_params)

    return model
