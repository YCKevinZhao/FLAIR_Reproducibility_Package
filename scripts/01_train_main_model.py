"""Compatibility entry point for reproduction/main_model/01_train_main_model.py."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parents[1] / "reproduction/main_model/01_train_main_model.py"), run_name="__main__")
