from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "reproduction/reliability/reliability_models"
TRAIN_AE_SCRIPT = ARCHIVE / "code/2-Hyperparameter_Search/08_HPO_ET_tableS3.py"
OUTPUT_ROOT = ROOT / "results" / "reliability_et_reproduction"


def main() -> None:
    env = os.environ.copy()
    env["FLAIR_RELIABILITY_INPUT_ROOT"] = str(ARCHIVE / "inputs")
    command = [
        sys.executable, str(TRAIN_AE_SCRIPT),
        "--package-root", str(ROOT),
        "--output-root", str(OUTPUT_ROOT),
        *sys.argv[1:],
    ]
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
