"""FEEDER-24 modular source package."""
from pathlib import Path
import sys

_FEEDER24_DIR = Path(__file__).resolve().parent.parent / "feeder24"
if str(_FEEDER24_DIR) not in sys.path:
    sys.path.insert(0, str(_FEEDER24_DIR))
