"""Data loading and splitting utilities."""

from src.data.dataset import load_builtin_dataset, generate_synthetic_dataset
from src.data.splitter import split_dataset

__all__ = ["load_builtin_dataset", "generate_synthetic_dataset", "split_dataset"]
