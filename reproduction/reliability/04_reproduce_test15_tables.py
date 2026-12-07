"""Reproduce the Reliability ranking, quartile, and screening tables."""
from __future__ import annotations

import argparse
import pickle
from itertools import pairwise, product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "reproduction/reliability/reliability_models"
WEIGHTS = ROOT / "models/reliability_model/ET_trial52.pkl"
ASSETS = Path(__file__).resolve().with_name("test15_ranking")
RESULTS = ROOT / "results/reliability"
ET_ROWS = ARCHIVE / "models/ET/test15/test15_evaluated_rows.csv"
KEYS = ["property", "row_index"]
COUNTS = {"abs": 1411, "emi": 1273, "plqy": 930, "em": 821}
BASELINE_COMPONENTS = {
    "solute_max_tanimoto": -1,
    "solute_scaffold_train_and_val_count": -1,
    "base_prediction_fold_std": 1,
    "calibration_same_scaffold_median_abs_error": 1,
}
FULL_ET = "Baseline_0_Full_ET"
ABLATIONS = {
    "Ablation_5_No_Similarity": "similarity",
    "Ablation_6_No_Scaffold": "scaffold",
    "Ablation_7_No_Dispersion": "dispersion",
    "Ablation_8_No_History": "history",
}
METHOD_NAMES = {
    'Baseline_0_Full_ET': '0. Full Extra Trees (ET)',
    'Baseline_1_Ensemble_SD': '1. Ensemble standard deviation',
    'Baseline_2_Chemical_Distance': '2. Chemical distance',
    'Baseline_3_Equal_Weight': '3. Equal-weight score',
    'Ablation_5_No_Similarity': '5. ET without chemical similarity',
    'Ablation_6_No_Scaffold': '6. ET without scaffold coverage',
    'Ablation_7_No_Dispersion': '7. ET without ensemble dispersion',
    'Ablation_8_No_History': '8. ET without historical errors',
}
SCREENING_METRICS = (
    "Large-error rate before screening",
    "Detection rate",
    "False-positive rate",
    "False alerts among alerts",
    "Retained fraction",
    "Large-error rate among retained",
)


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def equal_weight(reference, query):
    ranks = []
    for column, direction in BASELINE_COMPONENTS.items():
        distribution = np.sort(direction * reference[column].to_numpy())
        values = direction * query[column].to_numpy()
        left = np.searchsorted(distribution, values, side="left")
        right = np.searchsorted(distribution, values, side="right")
        ranks.append((left + right) / (2 * len(distribution)))
    return np.mean(ranks, axis=0)


def predict_error(estimator, features, epsilon):
    values = estimator.predict(features.to_numpy(dtype=float))
    return np.maximum(np.exp(values) - epsilon, 0)


def predict_risk():
    with WEIGHTS.open("rb") as handle:
        full = pickle.load(handle)
    full_models = full["models"][full["members"][0]]["models"]
    all_features = list(full["feature_columns"])
    group_sheet = read_csv(ASSETS / "feature_groups.csv")
    if group_sheet.feature.tolist() != all_features:
        raise ValueError("The feature-group table does not match the deployed ET checkpoint.")

    # Read saved evaluation features without reading the measurement or prediction columns.
    test = read_csv(ET_ROWS, usecols=[*KEYS, *all_features])
    pair_ids = read_csv(RESULTS / "reliability_test15_pairs.csv").row_index
    if (len(pair_ids) != 1420 or pair_ids.duplicated().any()
            or set(pair_ids) != set(test.row_index)
            or test.duplicated(KEYS).any()
            or test.groupby("property").size().to_dict() != COUNTS):
        raise ValueError("Test15 must contain the published 1,420 pairs and 4,435 property records.")

    reference = read_csv(ASSETS / "calibration85_equal_weight_reference.csv")
    if len(reference) != 20103 or reference.duplicated(KEYS).any():
        raise ValueError("The equal-weight reference must contain 20,103 Calibration85 property records.")

    parts = []
    for prop, query in test.groupby("property", sort=False):
        scores = query[KEYS].copy()
        scores[FULL_ET] = predict_error(full_models[prop], query[all_features], full["epsilon_by_property"][prop])
        scores["Baseline_1_Ensemble_SD"] = query["base_prediction_fold_std"]
        scores["Baseline_2_Chemical_Distance"] = 1 - query["solute_max_tanimoto"]
        scores["Baseline_3_Equal_Weight"] = equal_weight(reference[reference.property.eq(prop)], query)
        for name, omitted_group in ABLATIONS.items():
            expected = group_sheet.loc[group_sheet.group.ne(omitted_group), "feature"].tolist()
            bundle = joblib.load(ASSETS / "models" / name / f"{prop}.joblib")
            if list(bundle["features"]) != expected or bundle["epsilon"] != full["epsilon_by_property"][prop]:
                raise ValueError(f"{name}/{prop} does not match the declared feature group or target offset.")
            scores[name] = predict_error(bundle["model"], query[expected], bundle["epsilon"])
        parts.append(scores)
    wide = pd.concat(parts).sort_index()
    risks = wide.melt(id_vars=KEYS, var_name="method", value_name="risk_score")
    if not np.isfinite(risks.risk_score).all():
        raise ValueError("The Test15 replay produced non-finite risk scores.")
    return risks.assign(method_name=risks.method.map(METHOD_NAMES))


def ranking_table(predictions, observed):
    scored = predictions.merge(observed[KEYS + ["observed_ae"]], on=KEYS, validate="many_to_one")
    if len(scored) != len(predictions):
        raise ValueError("Some Test15 predictions have no corresponding measurement.")
    rows = []
    for (method, prop), group in scored.groupby(["method", "property"], sort=False):
        rho = spearmanr(group.observed_ae, group.risk_score).statistic
        rows.append(dict(method=method, property=prop, n=len(group), spearman=rho))
    return pd.DataFrame(rows).assign(method_name=lambda table: table.method.map(METHOD_NAMES))


def quartile_table(full):
    rows = []
    for prop in COUNTS:
        group = full[full.property.eq(prop)].copy()
        group["quartile"] = pd.qcut(group.predicted_ae.rank(method="first"), 4, labels=False) + 1
        for quartile, subset in group.groupby("quartile"):
            rows.append(dict(property=prop, quartile=quartile, n=len(subset),
                             mean_predicted_ae=subset.predicted_ae.mean(),
                             mean_observed_ae=subset.observed_ae.mean(),
                             median_observed_ae=subset.observed_ae.median()))
    return pd.DataFrame(rows)


def screening_bins(group, prop):
    if prop == "plqy":
        for lower, upper in pairwise(np.arange(11) / 10):
            upper_mask = group.y_true.le(upper) if upper == 1 else group.y_true.lt(upper)
            yield f"{lower:.1f}–{upper:.1f}", group[group.y_true.ge(lower) & upper_mask]
        yield "≥0.8 (pooled)", group[group.y_true.ge(0.8)]
    else:
        for lower, upper in pairwise(range(250, 1201, 50)):
            yield f"{lower}–{upper}", group[group.y_true.ge(lower) & group.y_true.lt(upper)]
        yield "≥800 (pooled)", group[group.y_true.ge(800)]
    yield "Overall", group


def screening_counts(group, actual_cutoff, warning_cutoff):
    large = group.observed_ae > actual_cutoff
    warning = group.predicted_ae > warning_cutoff
    n, n_large, n_warning = len(group), int(large.sum()), int(warning.sum())
    hits = int((large & warning).sum())
    false_alerts = n_warning - hits
    retained = n - n_warning
    return ((n_large, n), (hits, n_large), (false_alerts, n - n_large),
            (false_alerts, n_warning), (retained, n), (n_large - hits, retained))


def screening_table(full):
    rows = []
    for prop in ("abs", "emi", "plqy"):
        group = full[full.property.eq(prop)]
        bins = list(screening_bins(group, prop))
        if sum(len(frame) for _, frame in bins[:-2]) != len(group):
            raise ValueError(f"Experimental-value bins do not cover all Test15 {prop} records.")
        cutoffs = (product([0.20], [0.10, 0.15, 0.20, 0.25]) if prop == "plqy"
                   else product([30, 35, 40], [25, 30, 35, 40, 45, 50, 75]))
        for actual, warning in cutoffs:
            for label, subset in bins:
                for metric, (numerator, denominator) in zip(
                        SCREENING_METRICS, screening_counts(subset, actual, warning), strict=True):
                    rows.append(dict(property=prop, actual_ae_cutoff=actual, pre_ae_cutoff=warning,
                                     bin=label, metric=metric, numerator=numerator, denominator=denominator))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the regenerated CSV files.")
    output = parser.parse_args().output_dir.resolve()
    if output == RESULTS.resolve():
        parser.error("Choose an output directory separate from results/reliability.")
    risks = predict_risk()
    output.mkdir(parents=True, exist_ok=True)
    risks.to_csv(output / "reliability_test15_risk_scores.csv", index=False, float_format="%.17g")

    base = read_csv(ET_ROWS, usecols=KEYS + ["base_prediction"])
    labels = read_csv(ARCHIVE / "inputs/intermediate/test_labels_ae_pre.csv")
    observed = base.merge(labels, on=KEYS, validate="one_to_one")
    if len(observed) != len(base) or len(labels) != len(base):
        raise ValueError("The Test15 features and labels must have the same record keys.")
    observed["observed_ae"] = (observed.base_prediction - observed.y_true).abs()
    full = risks[risks.method.eq(FULL_ET)].rename(columns={"risk_score": "predicted_ae"})
    full = observed.merge(full[KEYS + ["predicted_ae"]], on=KEYS, validate="one_to_one")
    for name, table in (
        ("ranking", ranking_table(risks, observed)),
        ("quartiles", quartile_table(full)),
        ("thresholds", screening_table(full)),
    ):
        table.to_csv(output / f"reliability_test15_{name}.csv", index=False, float_format="%.17g")
    print(f"Reproduced eight methods and the ESI S32–S36 tables in {output}")


if __name__ == "__main__":
    main()
