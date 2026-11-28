"""Compatibility entry point for reproduction/reliability/03_train_reliability_model.py."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parents[1] / "reproduction/reliability/03_train_reliability_model.py"), run_name="__main__")
