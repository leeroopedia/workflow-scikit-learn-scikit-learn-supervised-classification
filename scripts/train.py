#!/usr/bin/env python3
"""
Train a supervised classification model.

End-to-end workflow: load dataset, split, train, predict, and evaluate.

Usage:
    python scripts/train.py
    python scripts/train.py --dataset iris --classifier logistic_regression
    python scripts/train.py --dataset wine --classifier random_forest --test-size 0.3
    python scripts/train.py --synthetic --n-samples 2000 --n-features 30 --n-classes 5
    python scripts/train.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_builtin_dataset, generate_synthetic_dataset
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

    # Dataset options
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument(
        "--dataset",
        type=str,
        default="iris",
        choices=["iris", "digits", "wine"],
        help="Built-in dataset to use (default: iris)",
    )
    data_group.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate a synthetic dataset instead of loading a built-in one",
    )

    # Synthetic dataset options
    parser.add_argument("--n-samples", type=int, default=1000, help="Number of synthetic samples (default: 1000)")
    parser.add_argument("--n-features", type=int, default=20, help="Number of synthetic features (default: 20)")
    parser.add_argument("--n-informative", type=int, default=10, help="Number of informative features (default: 10)")
    parser.add_argument("--n-classes", type=int, default=2, help="Number of synthetic classes (default: 2)")

    # Split options
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set proportion (default: 0.2)")
    parser.add_argument("--no-stratify", action="store_true", help="Disable stratified splitting")

    # Model options
    parser.add_argument(
        "--classifier",
        type=str,
        default="logistic_regression",
        choices=list(AVAILABLE_CLASSIFIERS.keys()),
        help="Classifier to train (default: logistic_regression)",
    )
    parser.add_argument(
        "--params",
        type=str,
        default=None,
        help='JSON string of classifier hyperparameters (e.g., \'{"C": 0.5, "max_iter": 500}\')',
    )

    # General options
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)

    logger.info("=" * 60)
    logger.info("Supervised Classification Workflow")
    logger.info("=" * 60)

    # Step 1: Dataset Loading
    logger.info("Step 1/6: Loading dataset...")
    if args.synthetic:
        X, y = generate_synthetic_dataset(
            n_samples=args.n_samples,
            n_features=args.n_features,
            n_informative=args.n_informative,
            n_classes=args.n_classes,
            random_state=args.random_state,
        )
        target_names = None
    else:
        X, y, feature_names, target_names = load_builtin_dataset(args.dataset)
        target_names = list(target_names)

    # Step 2: Train/Test Split
    logger.info("Step 2/6: Splitting dataset...")
    X_train, X_test, y_train, y_test = split_dataset(
        X, y,
        test_size=args.test_size,
        stratify=not args.no_stratify,
        random_state=args.random_state,
    )

    # Step 3: Model Instantiation
    logger.info("Step 3/6: Creating classifier...")
    params = json.loads(args.params) if args.params else None
    model = create_classifier(name=args.classifier, params=params)

    # Step 4: Model Training
    logger.info("Step 4/6: Training model...")
    model = train_model(model, X_train, y_train)

    # Step 5 & 6: Prediction and Metric Evaluation
    logger.info("Step 5/6: Generating predictions...")
    logger.info("Step 6/6: Evaluating model...")
    results = evaluate_model(model, X_test, y_test, target_names=target_names)

    # Summary
    logger.info("=" * 60)
    logger.info("RESULTS SUMMARY")
    logger.info("=" * 60)
    logger.info("Classifier: %s", type(model).__name__)
    logger.info("Accuracy: %.4f", results["accuracy"])
    logger.info("Classification Report:\n%s", results["report"])
    logger.info("Confusion Matrix:\n%s", results["confusion_matrix"])
    logger.info("=" * 60)
    logger.info("Workflow completed successfully.")


if __name__ == "__main__":
    main()
