#!/usr/bin/env python3
"""Estimate paired bootstrap intervals for supplemental Test15 risk comparisons."""

from __future__ import annotations

import json
from importlib import import_module

import numpy as np
import pandas as pd


baseline = import_module("01_baseline_comparison")
REPLICATES = 1000
SEED = 202608252


def bootstrap_correlations(scores: pd.DataFrame) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    # Draw the same rows for every method within each property.
    methods = list(baseline.LABELS)
    groups = {
        prop: (group.true_ae.to_numpy(), group[methods].to_numpy().T)
        for prop, group in scores.groupby("property")
    }
    draws = {prop: np.empty((REPLICATES, len(methods))) for prop in baseline.PROPERTIES}
    for replicate in range(REPLICATES):
        for prop in baseline.PROPERTIES:
            observed, scores_by_method = groups[prop]
            rows = rng.integers(len(observed), size=len(observed))
            for col, method_scores in enumerate(scores_by_method):
                draws[prop][replicate, col] = baseline.spearman(method_scores[rows], observed[rows])
    return draws


def main() -> None:
    args = baseline.parse_args(__doc__)
    _, scores, validation = baseline.load_evaluation(args.input_csv)
    point = baseline.property_correlations(scores)
    counts = baseline.check_et_metrics(scores, point, validation)
    methods = list(baseline.LABELS)
    et_col = methods.index(baseline.ET)
    draws = bootstrap_correlations(scores)

    rows = []
    for col, method in enumerate(methods):
        if method == baseline.ET:
            continue
        valid_props = point.index[point[method].notna() & point[baseline.ET].notna()]
        if valid_props.empty:
            raise ValueError(f"{method} has no property with a defined Spearman correlation for both methods.")
        weights = counts.loc[valid_props]
        et_point = np.average(point.loc[valid_props, baseline.ET], weights=weights)
        baseline_point = np.average(point.loc[valid_props, method], weights=weights)
        per_prop_deltas = np.stack([draws[prop][:, et_col] - draws[prop][:, col] for prop in valid_props], axis=1)
        deltas = np.average(per_prop_deltas, axis=1, weights=weights)
        defined = deltas[np.isfinite(deltas)]
        if not len(defined):
            raise ValueError(f"{method} has no defined bootstrap replicates.")
        lower, upper = np.quantile(defined, [0.025, 0.975])
        sign_tail = min(1.0, 2.0 * min(np.mean(defined <= 0), np.mean(defined >= 0)))
        rows.append({
            "method": method,
            "label": baseline.LABELS[method],
            "et_weighted_spearman_point": et_point,
            "baseline_weighted_spearman_point": baseline_point,
            "delta_point": et_point - baseline_point,
            "delta_mean": defined.mean(),
            "delta_ci95_low": lower,
            "delta_ci95_high": upper,
            "p_two_sided": sign_tail,
            "valid_properties": ",".join(valid_props),
            "n_defined_reps": len(defined),
            "n_degenerate_reps": REPLICATES - len(defined),
            "n_reps": REPLICATES,
            "seed": SEED,
        })

    result = pd.DataFrame(rows)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "bootstrap_ci_test15.csv", index=False)
    meta = {
        "data_csv": args.input_csv.name,
        "n_rows": len(scores),
        "n_pairs": scores.row_index.nunique(),
        "replicates": REPLICATES,
        "seed": SEED,
        "stratified_by": "property",
        "sampling_unit": "property record, resampled with replacement and paired across methods",
        "statistic": "sample-count-weighted Spearman difference (ET minus baseline) on matched properties",
        "interval": "2.5th and 97.5th percentiles of defined paired bootstrap differences",
        "p_two_sided": "Twice the smaller empirical sign-tail fraction, capped at 1. "
                       "A zero indicates no observed replicate in the smaller tail.",
        "valid_properties_by_method": dict(zip(result.method, result.valid_properties.str.split(","))),
    }
    (output / "bootstrap_ci_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Ran {REPLICATES:,} paired bootstrap replicates for {len(result)} comparisons. Results: {output}")


if __name__ == "__main__":
    main()
