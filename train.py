"""Root training entrypoint running CV training, margin tuning, and syncing ./models/."""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "feeder24"))

from train import train_and_evaluate
from tune_margin import tune_task_c_margin


if __name__ == "__main__":
    train_and_evaluate(data_root=ROOT / "data", models_dir=ROOT / "feeder24" / "models")
    tune_task_c_margin(data_root=ROOT / "data", models_dir=ROOT / "feeder24" / "models")
    (ROOT / "models").mkdir(exist_ok=True)
    for p in (ROOT / "feeder24" / "models").glob("*"):
        shutil.copy2(p, ROOT / "models" / p.name)
    shutil.copy2(ROOT / "feeder24" / "models" / "task_a_clf.pkl", ROOT / "models" / "task_a_model.pkl")
    shutil.copy2(ROOT / "feeder24" / "models" / "task_b_point.pkl", ROOT / "models" / "task_b_model.pkl")
