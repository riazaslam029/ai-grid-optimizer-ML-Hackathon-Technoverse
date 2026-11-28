"""End-to-end model loading and inference pipeline."""
import src  # noqa: F401
from run import load_artifacts, predict_all, write_html_report

__all__ = ["load_artifacts", "predict_all", "write_html_report"]
