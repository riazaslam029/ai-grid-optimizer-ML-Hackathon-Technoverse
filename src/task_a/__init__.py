"""Task A trip risk classification & calibration."""
import src  # noqa: F401
from train import FOLDS, train_and_evaluate

__all__ = ["FOLDS", "train_and_evaluate"]
