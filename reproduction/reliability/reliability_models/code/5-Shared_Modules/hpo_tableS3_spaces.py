"""FLAIR ESI v9 Table S3 -- Reliability Module HPO search spaces.

Source: FLAIR_ESI_v9.docx, Table S3 "Hyperparameter search spaces for the
Reliability Module model comparison".  Values below are transcribed verbatim
and act as the single source of truth for the per-family HPO entry points:

    2-Hyperparameter_Search/08_HPO_ET_tableS3.py
    2-Hyperparameter_Search/09_HPO_HistGB_tableS3.py
    2-Hyperparameter_Search/10_HPO_XGB_tableS3.py

Each entry point calls verify_engine_space() before launching a search, so a
drift between the manuscript search space and 05_HPO_multi_family.py's
sample_config() is caught immediately instead of silently producing an
out-of-paper trial.

Spec grammar
    ("choice", [values])          discrete categorical / integer set
    ("loguniform", low, high)     continuous, sampled log-uniform
    ("uniform", low, high)        continuous, sampled uniform
    ("fixed", value)              held constant (Table S3 "fixed" rows)
    ("optional_choice", p_none, [values])   None with probability p_none
"""

from __future__ import annotations

from typing import Any

import numpy as np


# --------------------------------------------------------------------------
# Table S3, transcribed verbatim.
# --------------------------------------------------------------------------

TREE_COMMON = {
    "n_estimators": ("choice", [80, 120, 200, 300, 500]),
    "max_depth": ("optional_choice", 0.20, [6, 10, 14, 20, 30]),
    "min_samples_leaf": ("choice", [1, 2, 4, 6, 10, 15]),
    "min_samples_split": ("choice", [2, 4, 8, 12, 20]),
    "max_features": ("choice", ["sqrt", 0.25, 0.50, 0.75, 1.00]),
    "max_samples": ("optional_choice", 0.20, [0.60, 0.75, 0.90, 1.00]),
    "criterion": ("fixed", "squared_error"),
    "bootstrap": ("fixed", True),
    "n_jobs": ("fixed", 1),
}

TABLE_S3: dict[str, dict[str, Any]] = {
    "mlp": {
        "hidden1": ("choice", [64, 96, 128, 160, 192, 256]),
        # Table S3: hidden2 in {32,48,64,96,128}, constrained to hidden2 <= hidden1
        "hidden2": ("choice", [32, 48, 64, 96, 128]),
        "activation": ("choice", ["relu", "leaky_relu", "silu", "gelu"]),
        "dropout": ("choice", [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]),
        "optimizer": ("choice", ["adam", "adamw"]),
        "learning_rate": ("loguniform", 1e-4, 5e-3),
        "weight_decay": ("loguniform", 1e-7, 2e-3),
        "epochs": ("choice", [150, 250, 350, 500, 650]),
    },
    "rf": dict(TREE_COMMON),
    "extratrees": dict(TREE_COMMON),
    "histgb": {
        "loss": ("choice", ["squared_error", "absolute_error"]),
        "learning_rate": ("loguniform", 0.015, 0.25),
        "max_iter": ("choice", [100, 200, 300, 500]),
        "max_leaf_nodes": ("choice", [15, 31, 63, 127]),
        "max_depth": ("optional_choice", 0.25, [4, 6, 8, 12]),
        "min_samples_leaf": ("choice", [5, 10, 20, 30, 50]),
        "l2_regularization": ("loguniform", 1e-8, 10.0),
        "max_bins": ("choice", [63, 127, 255]),
        "early_stopping": ("fixed", False),
    },
    "xgb": {
        "n_estimators": ("choice", [100, 200, 300, 500, 800]),
        "learning_rate": ("loguniform", 0.01, 0.20),
        "max_depth": ("choice", [2, 3, 4, 5, 6, 8, 10]),
        "min_child_weight": ("loguniform", 0.5, 20.0),
        "subsample": ("uniform", 0.55, 1.00),
        "colsample_bytree": ("uniform", 0.45, 1.00),
        "reg_alpha": ("loguniform", 1e-8, 2.0),
        "reg_lambda": ("loguniform", 1e-3, 20.0),
        "gamma": ("uniform", 0.0, 2.0),
        "objective": ("fixed", "reg:squarederror"),
        "eval_metric": ("fixed", "rmse"),
        "tree_method": ("fixed", "hist"),
        "n_jobs": ("fixed", 1),
        "verbosity": ("fixed", 0),
    },
}

# Hyperparameters deliberately NOT sampled in the engine (applied by
# make_model / the training loop), but recorded in Table S3 as fixed.
NOT_SAMPLED: dict[str, tuple[str, ...]] = {
    "rf": ("bootstrap", "n_jobs"),
    "extratrees": ("bootstrap", "n_jobs"),
    "histgb": ("early_stopping",),
    "xgb": ("objective", "eval_metric", "tree_method", "n_jobs", "verbosity"),
    "mlp": (),
}

# Engine family name -> human readable label used in reports.
FAMILY_LABELS = {
    "mlp": "Multilayer Perceptron",
    "rf": "Random Forest",
    "extratrees": "Extra Trees (ET)",
    "histgb": "Histogram Gradient Boosting (HistGB)",
    "xgb": "XGBoost (XGB)",
}


def _as_number(value: Any) -> float | None:
    """Coerce engine values such as "0.75" / "sqrt" for comparison."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _matches_choice(value: Any, choices: list[Any]) -> bool:
    number = _as_number(value)
    for choice in choices:
        if isinstance(choice, str):
            if str(value) == choice:
                return True
            continue
        if number is not None and abs(number - float(choice)) < 1e-9:
            return True
    return False


def verify_engine_space(
    engine: Any,
    family: str,
    n_samples: int = 500,
    seed: int = 20260825,
) -> dict[str, Any]:
    """Check that engine.sample_config(family, ...) stays inside Table S3.

    Samples n_samples configurations and validates every key/value against the
    declared spec.  Returns a small report; raises ValueError on any drift.
    """
    if family not in TABLE_S3:
        raise KeyError(f"Unknown family {family!r}; expected one of {sorted(TABLE_S3)}")
    spec = TABLE_S3[family]
    expected_keys = {key for key in spec if key not in NOT_SAMPLED.get(family, ())}
    rng = np.random.default_rng(seed)
    problems: list[str] = []

    for _ in range(n_samples):
        config = engine.sample_config(family, rng, smoke=False)
        actual_keys = set(config)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            problems.append(f"key mismatch: missing={missing} extra={extra}")
            break
        for key, rule in spec.items():
            if key in NOT_SAMPLED.get(family, ()):
                continue
            value = config[key]
            kind = rule[0]
            if kind == "fixed":
                if value != rule[1]:
                    problems.append(f"{key}: expected fixed {rule[1]!r}, got {value!r}")
            elif kind == "choice":
                if not _matches_choice(value, rule[1]):
                    problems.append(f"{key}: {value!r} not in {rule[1]}")
            elif kind == "optional_choice":
                if value is not None and not _matches_choice(value, rule[2]):
                    problems.append(f"{key}: {value!r} not in {rule[2]} nor None")
            elif kind in ("loguniform", "uniform"):
                number = _as_number(value)
                if number is None or not (rule[1] - 1e-12 <= number <= rule[2] + 1e-12):
                    problems.append(f"{key}: {value!r} outside [{rule[1]}, {rule[2]}]")
            else:
                problems.append(f"{key}: unknown spec kind {kind!r}")
            if problems:
                break
        # Table S3 MLP constraint: hidden2 <= hidden1
        if family == "mlp" and int(config["hidden2"]) > int(config["hidden1"]):
            problems.append("hidden2 > hidden1 violates Table S3 constraint")
        if problems:
            break

    report = {
        "family": family,
        "label": FAMILY_LABELS[family],
        "source": "FLAIR ESI v9 Table S3",
        "n_sampled_configs_checked": n_samples,
        "n_sampled_hyperparameters": len(expected_keys),
        "status": "passed" if not problems else "failed",
        "problems": problems,
    }
    if problems:
        raise ValueError(
            f"{family} search space no longer matches Table S3: " + "; ".join(problems)
        )
    return report


def space_summary(family: str) -> str:
    """Human-readable rendering of one family's Table S3 space."""
    lines = [f"Table S3 search space for {FAMILY_LABELS[family]} ({family}):"]
    for key, rule in TABLE_S3[family].items():
        kind = rule[0]
        if kind == "choice":
            lines.append(f"  {key:20s} {list(rule[1])}")
        elif kind == "optional_choice":
            lines.append(f"  {key:20s} {list(rule[2])} or None (P={rule[1]})")
        elif kind == "loguniform":
            lines.append(f"  {key:20s} log-uniform [{rule[1]}, {rule[2]}]")
        elif kind == "uniform":
            lines.append(f"  {key:20s} uniform [{rule[1]}, {rule[2]}]")
        else:
            lines.append(f"  {key:20s} fixed = {rule[1]!r}")
    if family == "mlp":
        lines.append("  constraint           hidden2 <= hidden1")
    return "\n".join(lines)


def run_family_entrypoint(family: str, engine_path: Any) -> None:
    """Shared CLI for the per-family HPO entry points.

    Loads 05_HPO_multi_family.py as the evaluation engine, verifies that its
    sampler still matches Table S3, then delegates the actual search to
    engine.main() with --families pinned to this family.
    """
    import argparse
    import importlib.util
    import json
    import os
    import sys
    from pathlib import Path

    engine_path = Path(engine_path).resolve()
    label = FAMILY_LABELS[family]
    parser = argparse.ArgumentParser(
        description=(
            f"Leakage-safe 100-trial random HPO for the {label} Reliability "
            "model, using FLAIR ESI v9 Table S3 search space."
        ),
        epilog=(
            "Use the bundled Calibration85 and Test15 inputs when available. "
            "The enclosing FLAIR package is detected automatically or set with "
            "--package-root / FLAIR_PACKAGE_ROOT."
        ),
    )
    parser.add_argument("--n-trials", type=int, default=100, help="Number of random trials (paper: 100).")
    parser.add_argument("--workers", type=int, default=4, help="Outer parallel workers (Table S3: four, n_jobs=1 inside).")
    parser.add_argument("--package-root", default=None, help="Full FLAIR package holding results/ and data/.")
    parser.add_argument("--output-root", default=None, help="Directory for generated results/ and models/.")
    parser.add_argument("--reset", action="store_true", help="Discard existing CV cache and trials for this family.")
    parser.add_argument("--hpo-only", action="store_true", help="Stop after HPO; skip final fitting and Test15 evaluation.")
    parser.add_argument("--check", action="store_true", help="Validate inputs and dependencies, then exit.")
    parser.add_argument("--smoke-test", action="store_true", help="Two tiny trials for a fast pipeline check.")
    parser.add_argument("--show-space", action="store_true", help="Print this family's Table S3 space and exit.")
    parser.add_argument("--verify-samples", type=int, default=500, help="Configs sampled to verify Table S3 conformance.")
    args = parser.parse_args()

    if args.show_space:
        print(space_summary(family))
        return

    if args.package_root:
        os.environ["FLAIR_PACKAGE_ROOT"] = str(Path(args.package_root).expanduser().resolve())
    if args.output_root:
        os.environ["FLAIR_HPO_OUTPUT_ROOT"] = str(Path(args.output_root).expanduser().resolve())

    spec = importlib.util.spec_from_file_location(f"hpo_engine_for_{family}", engine_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load HPO engine from {engine_path}")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)

    report = verify_engine_space(engine, family, n_samples=args.verify_samples)
    print(f"[{family}] Table S3 conformance: {json.dumps(report, ensure_ascii=False)}", flush=True)
    print(f"[{family}] package root : {engine.PACKAGE_ROOT}", flush=True)
    print(f"[{family}] output root  : {engine.OUTPUT_ROOT}", flush=True)

    if family == "xgb":
        try:
            importlib.import_module("xgboost")
        except ImportError as exc:
            raise SystemExit(
                "[xgb] xgboost is not available in this interpreter. "
                "The manuscript used xgboost==2.1.4; install it with "
                "`pip install xgboost==2.1.4` and retry."
            ) from exc

    engine_argv = [
        str(engine_path),
        "--families", family,
        "--n-trials", str(args.n_trials),
        "--workers", str(args.workers),
    ]
    for flag, enabled in (
        ("--reset", args.reset),
        ("--hpo-only", args.hpo_only),
        ("--check", args.check),
        ("--smoke-test", args.smoke_test),
    ):
        if enabled:
            engine_argv.append(flag)
    # Run the engine as a real __main__ module in a child interpreter.
    # Calling engine.main() in-process would leave ProcessPoolExecutor trying
    # to pickle init_worker from a dynamically named module, which spawn-based
    # workers cannot import ("Can't pickle ... import of module failed").
    import subprocess

    rc = subprocess.call([sys.executable, *engine_argv], cwd=str(engine_path.parent))
    if rc != 0:
        raise SystemExit(rc)

    if not args.check:
        best_params = engine.HPO_ROOT / family / "best_params.json"
        if best_params.is_file():
            print(f"[{family}] selected hyperparameters: {best_params}", flush=True)
        print(f"[{family}] trials: {engine.HPO_ROOT / family / 'trials.csv'}", flush=True)
