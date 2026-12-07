"""Summarize HPO and Test15 results for the Reliability model families.

Reads saved replay evaluations and writes comparison files under results/final
in the replay directory. Set FLAIR_HPO_OUTPUT_ROOT to summarize a custom run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = CODE_ROOT
if (CODE_ROOT.parent / "inputs").is_dir():
    DEFAULT_ROOT = CODE_ROOT.parents[3] / "results/reliability_reproduction"
ROOT = Path(os.environ.get("FLAIR_HPO_OUTPUT_ROOT", DEFAULT_ROOT)).expanduser().resolve()
TAG = os.environ.get("FLAIR_HPO_TAG", "reliability_evaluation")
TREE_FINAL = ROOT / f"results/final/ml_model_families_hpo100_{TAG}"
MLP_FINAL = ROOT / f"results/final/mlp_log_hpo100_{TAG}"
MLP_HPO = ROOT / f"results/hpo/mlp_log_hpo100_{TAG}"
OUT = ROOT / "results/final"

LABELS = {
    "rf": "Random Forest",
    "extratrees": "Extra Trees",
    "histgb": "HistGradientBoosting",
    "mlp": "Log-MLP",
    "xgb": "XGBoost",
}
ORDER = ["rf", "extratrees", "histgb", "mlp", "xgb"]


def _metrics_from_rows(path: Path) -> tuple[float | None, float | None]:
    """Return the sample-count-weighted Test15 R² and RMSE."""
    if not path.is_file():
        return None, None
    frame = pd.read_csv(path)
    required = {"property", "y_true", "base_prediction", "predicted_ae"}
    if frame.empty or not required.issubset(frame.columns):
        return None, None

    true_ae = (frame["y_true"] - frame["base_prediction"]).abs()
    evaluated = frame.assign(true_ae=true_ae)
    counts = []
    r2_values = []
    rmse_values = []
    for _, group in evaluated.groupby("property"):
        observed = group["true_ae"].to_numpy(float)
        predicted = group["predicted_ae"].to_numpy(float)
        squared_errors = (observed - predicted) ** 2
        total_variation = np.sum((observed - observed.mean()) ** 2)
        counts.append(len(group))
        r2_values.append(1.0 - squared_errors.sum() / total_variation if total_variation > 0 else np.nan)
        rmse_values.append(np.sqrt(squared_errors.mean()))
    return float(np.average(r2_values, weights=counts)), float(np.average(rmse_values, weights=counts))


def _weighted_from_metric_csv(path: Path, column: str) -> float | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    hit = df[df["property"] == "weighted_all"]
    if not hit.empty and column in df.columns:
        return float(hit.iloc[0][column])
    return None


def collect() -> list[dict]:
    rows = []
    for family in ORDER:
        if family == "mlp":
            vpath = MLP_FINAL / "validation.json"
            if not vpath.is_file():
                continue
            v = json.loads(vpath.read_text(encoding="utf-8"))
            trial_id = int(v["best_trial_id"])
            cv_r2 = v.get("best_weighted_cv_r2")
            if cv_r2 is None:
                trials_path = MLP_HPO / "trials.csv"
                if trials_path.is_file():
                    trials = pd.read_csv(trials_path)
                    hit = trials[trials["trial_id"] == trial_id]
                    if not hit.empty and "weighted_val_r2" in trials.columns:
                        value = hit.iloc[0]["weighted_val_r2"]
                        if pd.notna(value):
                            cv_r2 = float(value)
            saved_metrics = MLP_FINAL / "test15_by_property.csv"
            test_r2 = _weighted_from_metric_csv(saved_metrics, "r2")
            test_rmse = _weighted_from_metric_csv(saved_metrics, "rmse")
            if test_r2 is None or test_rmse is None:
                row_r2, row_rmse = _metrics_from_rows(MLP_FINAL / "test15_evaluated_rows.csv")
                test_r2 = row_r2 if test_r2 is None else test_r2
                test_rmse = row_rmse if test_rmse is None else test_rmse
            rows.append(
                {
                    "family": LABELS[family],
                    "key": family,
                    "trial": trial_id,
                    "cv_spearman": float(v["best_weighted_cv_spearman"]),
                    "cv_r2": cv_r2,
                    "test_spearman": float(v["weighted_test15_spearman"]),
                    "test_r2": test_r2,
                    "test_mae": float(v["weighted_test15_ae_mae"]),
                    "test_rmse": test_rmse,
                    "params": v.get("best_params", {}),
                }
            )
            continue

        vpath = TREE_FINAL / family / "validation.json"
        if not vpath.is_file():
            continue
        v = json.loads(vpath.read_text(encoding="utf-8"))
        rows.append(
            {
                "family": LABELS[family],
                "key": family,
                "trial": int(v["selected_trial_id"]),
                "cv_spearman": float(v["weighted_cv_spearman"]),
                "cv_r2": float(v["weighted_cv_r2"]),
                "test_spearman": float(v["weighted_test15_spearman"]),
                "test_r2": float(v["weighted_test15_r2"]),
                "test_mae": float(v["weighted_test15_mae"]),
                "test_rmse": float(v["weighted_test15_rmse"]),
                "params": v.get("selected_params", {}),
            }
        )
    return rows


def main() -> None:
    rows = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("No final evaluations found. Complete HPO and training first.")
        return
    frame = pd.DataFrame(rows).drop(columns=["params"])
    frame = frame.sort_values("test_r2", ascending=False, na_position="last").reset_index(drop=True)
    csv_path = OUT / f"{TAG}_model_comparison.csv"
    frame.to_csv(csv_path, index=False, float_format="%.6f")

    lines = [
        f"# {TAG} Reliability model results",
        "",
        "## Data and model selection",
        "",
        "- The comparison uses the Test15 evaluation records saved by each run.",
        "- Cross-validation uses five-fold `GroupKFold` by canonical solute–solvent pair and calculates historical features and sample weights within each training fold.",
        "- Each family evaluated 100 random configurations from Table S3. Trial selection used sample-count-weighted pooled out-of-fold Spearman on Calibration85. Test15 labels were opened after prediction freeze.",
        "",
        "## Test15 comparison",
        "",
        "| Model | Selected trial | CV Spearman | CV R² | Test15 Spearman | Test15 R² | Test15 MAE | Test15 RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        def fmt(v):
            return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"
        lines.append(
            f"| {r['family']} | {r['trial']} | {fmt(r['cv_spearman'])} | {fmt(r['cv_r2'])} | "
            f"{fmt(r['test_spearman'])} | {fmt(r['test_r2'])} | {fmt(r['test_mae'])} | {fmt(r['test_rmse'])} |"
        )
    lines += ["", "## Selected hyperparameters", ""]
    for r in rows:
        lines.append(f"- **{r['family']}** (trial {r['trial']}): `{json.dumps(r['params'], ensure_ascii=False, sort_keys=True)}`")
    valid_r2 = [r for r in rows if r["test_r2"] is not None]
    valid_sp = [r for r in rows if r["test_spearman"] is not None]
    if valid_r2:
        best_r2 = max(valid_r2, key=lambda r: r["test_r2"])
        best_sp = max(valid_sp, key=lambda r: r["test_spearman"])
        lines += [
            "",
            "## Findings",
            "",
            f"- Highest Test15 R²: {best_r2['family']} ({best_r2['test_r2']:.4f})",
            f"- Highest Test15 Spearman: {best_sp['family']} ({best_sp['test_spearman']:.4f})",
            "",
        ]
    report = OUT / f"{TAG}_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(frame.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nWROTE {csv_path}")
    print(f"WROTE {report}")


if __name__ == "__main__":
    main()
