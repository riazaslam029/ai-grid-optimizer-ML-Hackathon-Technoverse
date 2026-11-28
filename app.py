"""Root Streamlit entrypoint forwarding to feeder24/app.py."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "feeder24"))
from app import main

if __name__ == "__main__":
    main()
