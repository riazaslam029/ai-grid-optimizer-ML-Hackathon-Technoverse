"""Data loading & schema validation utilities."""
import src  # noqa: F401
from clean import CleanedDataset, load_and_clean

__all__ = ["CleanedDataset", "load_and_clean"]
