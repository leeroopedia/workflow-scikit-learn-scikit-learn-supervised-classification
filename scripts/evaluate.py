#!/usr/bin/env python3
"""
Compare multiple classifiers on a dataset.

Trains and evaluates several classifiers side-by-side to help select
the best model for a given dataset.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --dataset wine
    python scripts/evaluate.py --classifiers logistic_regression random_forest svc
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_builtin_dataset
from src.data.splitter import split_dataset
from src.models.classifier import create_classifier, AVAILABLE_CLASSIFIERS
from src.training.trainer import train_model
from src.evaluation.metrics import evaluate_model
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="iris",
        choices=["iris", "digits", "wine"],
        help="Built-in dataset to use (default: iris)",
    )
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=list(AVAILABLE_CLASSIFIERS.keys()),
        choices=list(AVAILABLE_CLASSIFIERS.keys()),
        help="Classifiers to compare (default: all)",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set proportion (default: 0.2)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)

    logger.info("=" * 60)
    logger.info("Classifier Comparison")
    logger.info("=" * 60)

    # Load data
    X, y, feature_names, target_names = load_builtin_dataset(args.dataset)
    X_train, X_test, y_train, y_test = split_dataset(
        X, y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    # Train and evaluate each classifier
    results_summary = []
    for clf_name in args.classifiers:
        logger.info("-" * 40)
        logger.info("Evaluating: %s", clf_name)
        logger.info("-" * 40)

        model = create_classifier(name=clf_name)
        model = train_model(model, X_train, y_train)
        results = evaluate_model(model, X_test, y_test, target_names=list(target_names))

        results_summary.append({
            "classifier": clf_name,
            "accuracy": results["accuracy"],
        })

    # Print comparison table
    logger.info("=" * 60)
    logger.info("COMPARISON RESULTS")
    logger.info("=" * 60)
    logger.info("%-25s | %s", "Classifier", "Accuracy")
    logger.info("-" * 40)

    results_summary.sort(key=lambda x: x["accuracy"], reverse=True)
    for row in results_summary:
        logger.info("%-25s | %.4f", row["classifier"], row["accuracy"])

    best = results_summary[0]
    logger.info("=" * 60)
    logger.info("Best classifier: %s (accuracy: %.4f)", best["classifier"], best["accuracy"])


if __name__ == "__main__":
    main()
