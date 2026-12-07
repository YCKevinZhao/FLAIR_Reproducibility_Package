"""XGBoost (XGB) Reliability-model HPO -- FLAIR ESI v9 Table S3.

Recreated 2026-11-09 as the per-family counterpart of
05_HPO_multi_family.py (which runs RF / ET / HistGB / XGB in one process).

Search space: Table S3 "XGB" rows --
    n_estimators        {100,200,300,500,800}
    learning_rate       0.01-0.20, log-uniform
    max_depth            {2,3,4,5,6,8,10}
    min_child_weight    0.5-20, log-uniform
    subsample           0.55-1.00, uniform
    colsample_bytree    0.45-1.00, uniform
    reg_alpha            1e-8-2, log-uniform
    reg_lambda           1e-3-20, log-uniform
    gamma                0-2, uniform
    objective            reg:squarederror (fixed)
    eval_metric          rmse (fixed); tree_method hist (fixed)
    n_jobs               1 (fixed); verbosity 0 (fixed)
Requires xgboost==2.1.4 (the version used in the manuscript).

Selection: highest sample-count-weighted pooled 5-fold OOF Spearman on
Calibration85 only; Test15 stays sealed. The Table S5 winning XGB config is
n_estimators=100, max_depth=10, learning_rate=0.0934067613,
min_child_weight=1.0485516345, subsample=0.6230769411,
colsample_bytree=0.9648388719, reg_alpha=1.7668906949,
reg_lambda=18.6983740851, gamma=1.9376125222.

Usage
    python 10_HPO_XGB_tableS3.py --show-space
    python 10_HPO_XGB_tableS3.py --check
    python 10_HPO_XGB_tableS3.py --n-trials 100 --workers 4 --hpo-only
    python 10_HPO_XGB_tableS3.py --package-root /path/to/FLAIR-reproducibility-package-v3.1
"""

from __future__ import annotations

import sys
from pathlib import Path

FAMILY = "xgb"
SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_PATH = SCRIPT_DIR / "05_HPO_multi_family.py"

sys.path.insert(0, str(SCRIPT_DIR.parent / "5-Shared_Modules"))
from hpo_tableS3_spaces import run_family_entrypoint  # noqa: E402


if __name__ == "__main__":
    run_family_entrypoint(FAMILY, ENGINE_PATH)
