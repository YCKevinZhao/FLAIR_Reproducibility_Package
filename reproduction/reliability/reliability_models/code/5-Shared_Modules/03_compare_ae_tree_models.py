"""Compare AE tree models + live ECFP feature helpers.

Recreated on 2026-11-09 (original file was not included in the extracted package).

Two roles:
1. Helper functions used by `01_PREDICT_with_ae.py` when rebuilding the kNN
   deployment cache from the offline AE feature CSV:
   - `append_live_solvent_ecfp(df)`  -> adds solvent_ecfp_000..255 columns
   - `append_live_solute_ecfp(df)`   -> adds solute_ecfp_000..511 columns
   - `feature_columns(df)`           -> numeric model-feature columns of the
     augmented offline feature table (metadata/label columns excluded)
2. Optional CLI comparing the tree-based AE model families (RF / ET / HistGB)
   with the selected hyperparameters reported in FLAIR ESI v9 Table S5,
   using per-property grouped 5-fold CV on the offline feature CSV.

The live-query counterpart of these helpers is `solute_feature_row()` in
`01_PREDICT_with_ae.py`, which computes the same ECFP columns for one query.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from data_utils import (
    FEATURE_NAMES_SOLUTE_ECFP,
    FEATURE_NAMES_SOLVENT,
    extract_solute_ecfp_features,
    extract_solvent_ecfp_features,
    mol_from_smiles,
)


# Columns of the offline AE feature CSV that are identifiers, targets or
# provenance -- never model features (see 01_FEAT_offline.py).
METADATA_COLUMNS = {
    "fold",
    "split",
    "source_csv",
    "checkpoint_path",
    "row_index",
    config.SMILES_COLUMN,
    config.SOLVENT_COLUMN,
    "property",
    "y_true",
    "y_pred",
    "ae",
    "true_ae",
    "abs_error",
    "log_abs_error",
    "sample_weight",
    "epsilon",
}


def _append_ecfp_columns(
    df: pd.DataFrame,
    smiles_column: str,
    extract_fn,
    feature_names: list[str],
) -> pd.DataFrame:
    """Append (or overwrite) ECFP bit columns computed live from a SMILES column.

    Fingerprints are cached per unique SMILES so repeated solvents/solutes are
    only computed once. Invalid/missing SMILES yield all-zero rows, matching
    the behaviour of data_utils.extract_*_ecfp_features.
    """
    df = df.copy()
    if smiles_column not in df.columns:
        raise ValueError(f"Missing SMILES column: {smiles_column}")
    # Idempotent: drop pre-existing ECFP columns before re-appending.
    df = df.drop(columns=[c for c in feature_names if c in df.columns])

    cache: dict[str, np.ndarray] = {}
    rows = []
    for value in df[smiles_column].tolist():
        key = "" if pd.isna(value) else str(value).strip()
        if key not in cache:
            values, _ = extract_fn(mol_from_smiles(key) if key else None)
            cache[key] = np.asarray(values, dtype=float)
        rows.append(cache[key])

    matrix = np.vstack(rows) if rows else np.zeros((0, len(feature_names)), dtype=float)
    ecfp_df = pd.DataFrame(matrix, columns=list(feature_names), index=df.index)
    # pd.concat avoids DataFrame fragmentation from hundreds of column inserts.
    return pd.concat([df.reset_index(drop=True), ecfp_df.reset_index(drop=True)], axis=1)


def append_live_solvent_ecfp(df: pd.DataFrame) -> pd.DataFrame:
    """Add solvent_ecfp_* (256 bits, radius 2) columns from the solvent column."""
    return _append_ecfp_columns(df, config.SOLVENT_COLUMN, extract_solvent_ecfp_features, FEATURE_NAMES_SOLVENT)


def append_live_solute_ecfp(df: pd.DataFrame) -> pd.DataFrame:
    """Add solute_ecfp_* (512 bits, radius 2) columns from the solute SMILES column."""
    return _append_ecfp_columns(df, config.SMILES_COLUMN, extract_solute_ecfp_features, FEATURE_NAMES_SOLUTE_ECFP)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the numeric model-feature columns of an augmented offline feature table.

    Keeps every numeric column that is not metadata/labels, preserving the
    original column order. This mirrors the feature row built for live queries
    in `01_PREDICT_with_ae.py` (solute distribution features + fold_variance +
    base_prediction + solvent/solute ECFP bits).
    """
    columns = []
    for col in df.columns:
        if col in METADATA_COLUMNS:
            continue
        if str(col).startswith(("pred_", "true_")):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            columns.append(col)
    return columns


# ---------------------------------------------------------------------------
# Optional CLI: compare tree AE model families with ESI v9 Table S5 settings
# ---------------------------------------------------------------------------

# FLAIR ESI v9 Table S5 -- selected hyperparameters (family-level, all properties).
TABLE_S5_RF_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "min_samples_leaf": 4,
    "min_samples_split": 20,
    "max_features": "sqrt",
    "max_samples": 0.75,
    "criterion": "squared_error",
    "bootstrap": True,
}
TABLE_S5_ET_PARAMS = {
    "n_estimators": 300,
    "max_depth": 10,
    "min_samples_leaf": 1,
    "min_samples_split": 4,
    "max_features": 0.75,
    "max_samples": 1.0,
    "criterion": "squared_error",
    "bootstrap": True,
}
TABLE_S5_HISTGB_PARAMS = {
    "loss": "squared_error",
    "learning_rate": 0.0258471897,
    "max_iter": 300,
    "max_depth": 4,
    "min_samples_leaf": 50,
    "max_leaf_nodes": 15,
    "l2_regularization": 3.9561576123,
    "max_bins": 127,
    "early_stopping": False,
}


def make_tree_model(family: str, seed: int = 42):
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )

    if family == "rf":
        return RandomForestRegressor(**TABLE_S5_RF_PARAMS, random_state=seed, n_jobs=1)
    if family == "extratrees":
        return ExtraTreesRegressor(**TABLE_S5_ET_PARAMS, random_state=seed, n_jobs=1)
    if family == "histgb":
        return HistGradientBoostingRegressor(**TABLE_S5_HISTGB_PARAMS, random_state=seed)
    raise ValueError(f"Unknown tree family: {family}")


def spearman(a, b) -> float:
    from scipy.stats import rankdata

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 2:
        return float("nan")
    ra = rankdata(a[valid])
    rb = rankdata(b[valid])
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom else float("nan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare RF/ET/HistGB AE models (ESI v9 Table S5 hyperparameters) "
        "with per-property grouped 5-fold CV on the offline AE feature CSV."
    )
    parser.add_argument("--offline_csv", default="../../results/intermediate/offline_ae_features_ae.csv")
    parser.add_argument("--families", nargs="+", default=["rf", "extratrees", "histgb"])
    parser.add_argument("--include_solute_ecfp", action="store_true")
    parser.add_argument("--split", default="calibration", help="Which split of the offline CSV to evaluate on.")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--out_csv", default=None)
    parser.add_argument("--out_json", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.offline_csv)
    df = append_live_solvent_ecfp(df)
    if args.include_solute_ecfp:
        df = append_live_solute_ecfp(df)
    columns = feature_columns(df)
    if not columns:
        raise ValueError("No feature columns found in the offline feature CSV.")

    from sklearn.model_selection import GroupKFold

    results = []
    for family in args.families:
        for prop in config.PROPERTIES:
            sub = df[(df["split"] == args.split) & (df["property"] == prop)].copy()
            if len(sub) < args.n_splits * 2:
                print(f"[Compare] {family}/{prop}: too few rows ({len(sub)}), skipped")
                continue
            X = sub[columns].to_numpy(dtype=float)
            y_log = sub["log_abs_error"].to_numpy(dtype=float)
            y_ae = sub["abs_error"].to_numpy(dtype=float)
            weights = sub["sample_weight"].to_numpy(dtype=float)
            groups = sub[config.SMILES_COLUMN].astype(str).to_numpy()
            epsilon = float(config.ERROR_EPSILON_BY_PROPERTY[prop])

            fold_spearman = []
            fold_r2_log = []
            for fold_idx, (train_idx, valid_idx) in enumerate(
                GroupKFold(n_splits=args.n_splits).split(X, y_log, groups), start=1
            ):
                model = make_tree_model(family)
                model.fit(X[train_idx], y_log[train_idx], sample_weight=weights[train_idx])
                pred_log = model.predict(X[valid_idx])
                pred_ae = np.maximum(np.exp(pred_log) - epsilon, 0.0)
                sp = spearman(pred_ae, y_ae[valid_idx])
                ss_res = float(np.sum((y_log[valid_idx] - pred_log) ** 2))
                ss_tot = float(np.sum((y_log[valid_idx] - y_log[valid_idx].mean()) ** 2))
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
                fold_spearman.append(sp)
                fold_r2_log.append(r2)
                print(
                    f"[Compare] {family}/{prop} fold{fold_idx}: spearman={sp:.4f} r2_log={r2:.4f}",
                    flush=True,
                )
            results.append(
                {
                    "family": family,
                    "property": prop,
                    "n": int(len(sub)),
                    "cv_spearman_mean": float(np.nanmean(fold_spearman)),
                    "cv_r2_log_mean": float(np.nanmean(fold_r2_log)),
                }
            )

    result_df = pd.DataFrame(results)
    print(result_df.to_string(index=False))
    if args.out_csv:
        result_df.to_csv(args.out_csv, index=False)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
