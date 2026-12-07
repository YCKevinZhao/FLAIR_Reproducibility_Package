"""Extra Trees (ET) Reliability-model HPO -- FLAIR ESI v9 Table S3.

Recreated 2026-11-09 as the per-family counterpart of
05_HPO_multi_family.py (which runs RF / ET / HistGB / XGB in one process).

Search space: Table S3 "RF and ET" rows --
    n_estimators  {80,120,200,300,500}
    max_depth     {None,6,10,14,20,30}, P(None)=0.20
    min_samples_leaf   {1,2,4,6,10,15}
    min_samples_split  {2,4,8,12,20}
    max_features  {sqrt,0.25,0.50,0.75,1.00}
    max_samples   {None,0.60,0.75,0.90,1.00}, P(None)=0.20
    criterion     squared_error (fixed); bootstrap True (fixed); n_jobs 1 (fixed)
Selection: highest sample-count-weighted pooled 5-fold OOF Spearman on
Calibration85 only; Test15 stays sealed.

Selected-trial parameters are recorded in the corresponding models/<family>/hpo/best_params.json file.

Usage
    python 08_HPO_ET_tableS3.py --show-space
    python 08_HPO_ET_tableS3.py --check
    python 08_HPO_ET_tableS3.py --n-trials 100 --workers 4 --hpo-only
    python 08_HPO_ET_tableS3.py --package-root /path/to/FLAIR-reproducibility-package-v3.1
"""

from __future__ import annotations

import sys
from pathlib import Path

FAMILY = "extratrees"
SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_PATH = SCRIPT_DIR / "05_HPO_multi_family.py"

sys.path.insert(0, str(SCRIPT_DIR.parent / "5-Shared_Modules"))
from hpo_tableS3_spaces import run_family_entrypoint  # noqa: E402


if __name__ == "__main__":
    run_family_entrypoint(FAMILY, ENGINE_PATH)
