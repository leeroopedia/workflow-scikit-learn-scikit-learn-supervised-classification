# Scikit-Learn Supervised Classification Workflow

> End-to-end supervised classification pipeline: load data, split, train, predict, and evaluate — all in one command.

## Overview

### What is this?

A structured workflow that walks through every step of building a supervised classification model with scikit-learn. It takes a labeled dataset, splits it into training and test sets, trains a classifier, generates predictions, and produces a full evaluation report with accuracy, precision, recall, F1 scores, and a confusion matrix.

### Why use this?

Setting up a proper ML classification pipeline involves several steps that are easy to get wrong — data leakage from improper splitting, forgetting stratification for imbalanced classes, or skipping key evaluation metrics. This workflow encodes best practices into a repeatable, well-structured codebase so you can focus on the modeling decisions rather than the plumbing.

### When to use this?

Use this workflow when you have a labeled dataset with discrete target classes and want to:

- Train and evaluate a classifier quickly with sensible defaults
- Compare multiple classifiers side-by-side on the same data
- Use it as a starting point for a more complex ML project

**Example use cases:**
- Classifying iris flower species from petal/sepal measurements
- Spam vs. non-spam email classification
- Multi-class document categorization
- Customer churn prediction on tabular features

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-scikit-learn-scikit-learn-supervised-classification.git
cd workflow-scikit-learn-scikit-learn-supervised-classification
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train a logistic regression on the Iris dataset (default)
python scripts/train.py

# Train a random forest on the Wine dataset
python scripts/train.py --dataset wine --classifier random_forest

# Compare all available classifiers on Iris
python scripts/evaluate.py
```

---

## Project Structure

```
workflow-scikit-learn-scikit-learn-supervised-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py          # Dataset loading (built-in and synthetic)
│   │   └── splitter.py         # Train/test splitting
│   ├── models/
│   │   ├── __init__.py
│   │   └── classifier.py       # Classifier factory with defaults
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py          # Model fitting
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py          # Prediction, accuracy, reports, confusion matrix
│   └── utils/
│       ├── __init__.py
│       └── logging.py          # Logging configuration
├── scripts/
│   ├── train.py                # Single-model training entry point
│   └── evaluate.py             # Multi-model comparison entry point
└── tests/
    ├── __init__.py
    └── test_workflow.py         # Unit tests for all components
```

**Why this structure?** This is a standard ML training workflow layout. Code is organized by responsibility — data loading, model creation, training, and evaluation each live in their own module. The `scripts/` directory provides clear entry points, while `config/` holds tunable parameters separately from code.

---

## Configuration

### Key Parameters

The workflow is configured via command-line arguments. See `python scripts/train.py --help` for all options.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--dataset` | Built-in dataset (`iris`, `digits`, `wine`) | `iris` |
| `--synthetic` | Use a synthetic dataset instead | `false` |
| `--classifier` | Classifier algorithm | `logistic_regression` |
| `--test-size` | Proportion of data held out for testing | `0.2` |
| `--no-stratify` | Disable stratified splitting | `false` |
| `--params` | JSON string of classifier hyperparameters | `None` |
| `--random-state` | Random seed for reproducibility | `42` |

### Available Classifiers

| Name | scikit-learn Class |
|------|--------------------|
| `logistic_regression` | `LogisticRegression` |
| `random_forest` | `RandomForestClassifier` |
| `gradient_boosting` | `GradientBoostingClassifier` |
| `svc` | `SVC` |
| `knn` | `KNeighborsClassifier` |
| `decision_tree` | `DecisionTreeClassifier` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps, mirroring the standard scikit-learn classification pipeline:

1. **Dataset Loading** — Load a built-in dataset or generate synthetic data
2. **Train/Test Split** — Partition into training and test sets with optional stratification
3. **Model Instantiation** — Create a classifier with configurable hyperparameters
4. **Model Training** — Fit the classifier on training data
5. **Prediction** — Generate class predictions on the test set
6. **Metric Evaluation** — Compute accuracy, classification report, and confusion matrix

### Advanced Options

**Custom hyperparameters:**
```bash
python scripts/train.py --classifier logistic_regression --params '{"C": 0.5, "max_iter": 500}'
```

**Synthetic data with custom dimensions:**
```bash
python scripts/train.py --synthetic --n-samples 5000 --n-features 50 --n-classes 10
```

**Compare specific classifiers:**
```bash
python scripts/evaluate.py --dataset digits --classifiers logistic_regression random_forest svc
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. All public functions include docstrings with Args, Returns, and Raises sections.

---

## References

- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [scikit-learn Getting Started](https://scikit-learn.org/stable/getting_started.html)
- [scikit-learn GitHub Repository](https://github.com/scikit-learn/scikit-learn)

---

## License

MIT
