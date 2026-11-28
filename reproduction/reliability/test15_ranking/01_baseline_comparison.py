#!/usr/bin/env python3
"""Compare deployed ET with supplemental simple risk indicators on frozen Test15."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ET_TEST15 = (
    Path(__file__).resolve().parents[1]
    / "reliability_models/models/ET/test15/test15_evaluated_rows.csv"
)
PROPERTIES = ("abs", "emi", "plqy", "em")
KEYS = ["property", "row_index"]
ET = "learned_ET"
BASELINE_COLUMNS = {
    "ensemble_std": "base_prediction_fold_std",
    "solute_similarity": "solute_max_tanimoto",
    "solvent_similarity": "solvent_max_tanimoto",
    "scaffold_hist_error": "calibration_same_scaffold_mean_abs_error",
}
RANK_AVG_MEMBERS = ("ensemble_std", "solute_similarity", "scaffold_hist_error")
LABELS = {
    ET: "ET Reliability Module (predicted_ae)",
    "ensemble_std": "Ensemble prediction std",
    "solute_similarity": "Negative maximum solute Tanimoto similarity",
    "solvent_similarity": "Negative maximum solvent Tanimoto similarity",
    "scaffold_hist_error": "Mean same-scaffold historical absolute error",
    "rank_avg_3": "Mean within-property rank of ensemble std, solute risk, and scaffold error",
}


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "input_csv", type=Path, nargs="?", default=ET_TEST15,
        help="Frozen ET evaluation CSV with its validation.json in the same directory.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for generated results.")
    return parser.parse_args()


def spearman(scores: np.ndarray, observed: np.ndarray) -> float:
    ranked_scores = rankdata(scores)
    ranked_observed = rankdata(observed)
    ranked_scores -= ranked_scores.mean()
    ranked_observed -= ranked_observed.mean()
    denominator = np.linalg.norm(ranked_scores) * np.linalg.norm(ranked_observed)
    return float(ranked_scores @ ranked_observed / denominator) if denominator else float("nan")


def property_correlations(scores: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        prop: {
            method: spearman(group[method].to_numpy(), group.true_ae.to_numpy())
            for method in LABELS
        }
        for prop, group in scores.groupby("property")
    }).T.reindex(PROPERTIES)


def load_evaluation(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    records = pd.read_csv(path, float_precision="round_trip")
    validation = json.loads(path.with_name("validation.json").read_text(encoding="utf-8"))
    numeric_columns = ["predicted_ae", "y_true", "base_prediction", *BASELINE_COLUMNS.values()]
    missing = sorted(set(KEYS + numeric_columns) - set(records.columns))
    if missing:
        raise ValueError(f"Missing Test15 columns: {', '.join(missing)}.")
    if records[KEYS].isna().any().any() or records.duplicated(KEYS).any():
        raise ValueError("Test15 requires one row per (property, row_index).")
    if set(records.property) != set(PROPERTIES):
        raise ValueError(f"Test15 requires all four properties: {', '.join(PROPERTIES)}.")
    if not np.isfinite(records[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Test15 measurements and risk score inputs must be finite.")
    if (len(records) != validation.get("test15_property_records", len(records))
            or records.row_index.nunique() != validation.get("test15_pairs", records.row_index.nunique())):
        raise ValueError("Test15 record and pair counts do not match validation.json.")

    scores = records[KEYS].copy()
    scores["true_ae"] = (records.y_true - records.base_prediction).abs()
    scores[ET] = records.predicted_ae
    for method, column in BASELINE_COLUMNS.items():
        scores[method] = -records[column] if method.endswith("_similarity") else records[column]
    within_property_ranks = scores.groupby("property")[list(RANK_AVG_MEMBERS)].rank(method="average")
    scores["rank_avg_3"] = within_property_ranks.mean(axis=1)
    return records, scores, validation


def check_et_metrics(scores: pd.DataFrame, per_property: pd.DataFrame, validation: dict) -> pd.Series:
    counts = scores.property.value_counts().reindex(PROPERTIES)
    rho = np.average(per_property[ET], weights=counts)
    mae = (scores[ET] - scores.true_ae).abs().mean()
    expected = [validation["weighted_test15_spearman"], validation["weighted_test15_mae"]]
    if not np.allclose([rho, mae], expected, rtol=0, atol=1e-6):
        raise ValueError(f"ET metrics do not match validation.json. Computed Spearman {rho:.10f}, MAE {mae:.10f}.")
    return counts


def main() -> None:
    args = parse_args(__doc__)
    records, scores, validation = load_evaluation(args.input_csv)
    per_property = property_correlations(scores)
    counts = check_et_metrics(scores, per_property, validation)

    rows = []
    for method, label in LABELS.items():
        valid = per_property.index[per_property[method].notna()]
        if valid.empty:
            raise ValueError(f"{method} has no property with a defined Spearman correlation.")
        weighted = np.average(per_property.loc[valid, method], weights=counts.loc[valid])
        matched_et = np.average(per_property.loc[valid, ET], weights=counts.loc[valid])
        rows.append({
            "method": method,
            "label": label,
            "weighted_spearman": weighted,
            "pooled_spearman": spearman(scores[method].to_numpy(), scores.true_ae.to_numpy()),
            **{f"spearman_{prop}": per_property.loc[prop, method] for prop in PROPERTIES},
            "n_finite": len(scores),
            "delta_vs_ET": weighted - matched_et,
            "valid_properties": ",".join(valid),
        })
    summary = pd.DataFrame(rows)
    per_property = per_property.add_prefix("spearman__")
    per_property.insert(0, "n", counts)
    per_property["mae__learned_ET"] = (scores[ET] - scores.true_ae).abs().groupby(scores.property).mean()
    per_property.index.name = "property"

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    eval_frame = pd.concat([records, scores[["true_ae"]], scores[list(LABELS)].add_prefix("score__")], axis=1)
    eval_frame.to_csv(output / "test15_eval_frame.csv", index=False)
    per_property.to_csv(output / "baseline_comparison_test15.csv")
    summary.to_csv(output / "baseline_summary_table.csv", index=False)
    table = ["| Method | Weighted Spearman | Difference vs ET | Properties |", "|---|---:|---:|---|"]
    for row in summary.itertuples(index=False):
        table.append(
            f"| {row.label} | {row.weighted_spearman:.4f} | {row.delta_vs_ET:+.4f} | {row.valid_properties} |"
        )
    report = [
        "# Supplementary Test15 risk indicators", "",
        f"Input: `{args.input_csv.name}` with {len(scores):,} property records. ET metrics match the frozen validation record.",
        "", *table, "",
        "Differences use the same properties and sample counts for each baseline and ET. "
        "A constant score has undefined Spearman correlation and contributes no weight.",
        "", "The three-feature mean rank uses ranks within Test15. ESI Table S32 instead uses "
        "the four-feature score calibrated on Calibration85.", "",
    ]
    (output / "baseline_summary.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Compared {len(LABELS)} methods on {len(scores):,} Test15 property records. Results: {output}")


if __name__ == "__main__":
    main()
