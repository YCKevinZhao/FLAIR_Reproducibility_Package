"""HistGradientBoosting (HistGB) Reliability-model HPO -- FLAIR ESI v9 Table S3.

Recreated 2026-11-09 as the per-family counterpart of
05_HPO_multi_family.py (which runs RF / ET / HistGB / XGB in one process).

Search space: Table S3 "HistGB" rows --
    loss                 {squared_error, absolute_error}
    learning_rate        0.015-0.25, log-uniform
    max_iter              {100,200,300,500}
    max_leaf_nodes        {15,31,63,127}
    max_depth             {None,4,6,8,12}, P(None)=0.25
    min_samples_leaf      {5,10,20,30,50}
    l2_regularization     1e-8-10, log-uniform
    max_bins              {63,127,255}
    early_stopping        False (fixed)
Selection: highest sample-count-weighted pooled 5-fold OOF Spearman on
Calibration85 only; Test15 stays sealed.

Selected-trial parameters are recorded in the corresponding models/<family>/hpo/best_params.json file.

Usage
    python 09_HPO_HistGB_tableS3.py --show-space
    python 09_HPO_HistGB_tableS3.py --check
    python 09_HPO_HistGB_tableS3.py --n-trials 100 --workers 4 --hpo-only
    python 09_HPO_HistGB_tableS3.py --package-root /path/to/FLAIR-reproducibility-package-v3.1
"""

from __future__ import annotations

import sys
from pathlib import Path

FAMILY = "histgb"
SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_PATH = SCRIPT_DIR / "05_HPO_multi_family.py"

sys.path.insert(0, str(SCRIPT_DIR.parent / "5-Shared_Modules"))
from hpo_tableS3_spaces import run_family_entrypoint  # noqa: E402


if __name__ == "__main__":
    run_family_entrypoint(FAMILY, ENGINE_PATH)
