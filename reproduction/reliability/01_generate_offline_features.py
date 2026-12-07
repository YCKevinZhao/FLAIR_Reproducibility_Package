from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src/reliability_model"))

from offline_features import (
    discover_checkpoints,
    ensure_random_csvs_available,
    load_or_build_reference_info,
    reference_cache_path,
    resolve_feature_backend,
    resolve_feature_chunk_size,
    resolve_feature_n_jobs,
    rows_for_all_properties,
)

import pandas as pd

from ae_from_pt import MyPredictionModel, auto_dataset_paths, log, predict_csv_with_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate offline AE feature CSV from 5-fold checkpoints."
    )
    parser.add_argument("--split", choices=["scaffold", "random", "ae"], default="ae")
    parser.add_argument("--best_dir", default="Best")
    parser.add_argument("--split_dir", default=str(PACKAGE_ROOT / "data/splits/deployment"))
    parser.add_argument("--output_csv", default=None)
    parser.add_argument("--summary_json", default=None)
    parser.add_argument(
        "--feature_n_jobs",
        type=int,
        default=None,
        help="Parallel workers for RDKit/offline feature extraction. Use -1 for all CPU threads.",
    )
    parser.add_argument(
        "--feature_chunk_size",
        type=int,
        default=None,
        help="Rows per chunk for solute feature extraction.",
    )
    parser.add_argument(
        "--feature_backend",
        choices=["threading", "process"],
        default=None,
        help="Parallel backend for solute feature extraction. process uses more CPU and memory.",
    )
    return parser.parse_args()


def generate_offline_features(
    *,
    split: str = "scaffold",
    best_dir: str = "Best",
    split_dir: str = ".",
    output_csv: str | None = None,
    summary_json: str | None = None,
    feature_n_jobs: int | None = None,
    feature_chunk_size: int | None = None,
    feature_backend: str | None = None,
) -> Dict:
    results_dir = PACKAGE_ROOT / "results/intermediate"
    results_dir.mkdir(parents=True, exist_ok=True)

    if split in {"random", "ae"}:
        ensure_random_csvs_available(split_dir)

    output_feature_csv = Path(output_csv or results_dir / f"offline_ae_features_{split}.csv")
    output_summary_json = Path(
        summary_json or results_dir / f"offline_feature_generation_summary_{split}.json"
    )
    checkpoint_paths = discover_checkpoints(best_dir, split=split, expected=5)
    resolved_feature_n_jobs = resolve_feature_n_jobs(feature_n_jobs)
    resolved_feature_chunk_size = resolve_feature_chunk_size(feature_chunk_size)
    resolved_feature_backend = resolve_feature_backend(feature_backend)
    all_feature_frames: List[pd.DataFrame] = []
    summary = {
        "version": f"offline_ae_features_{split}_v1",
        "split": split,
        "feature_n_jobs": resolved_feature_n_jobs,
        "feature_chunk_size": resolved_feature_chunk_size,
        "feature_backend": resolved_feature_backend,
        "checkpoint_paths": checkpoint_paths,
        "splits": [],
        "output_feature_csv": str(output_feature_csv.resolve()),
    }

    log(f"[Offline Features] start split={split}")
    log(
        "[Offline Features] feature parallelism: "
        f"n_jobs={resolved_feature_n_jobs}, chunk_size={resolved_feature_chunk_size}, "
        f"backend={resolved_feature_backend}"
    )
    for fold_idx, checkpoint_path in enumerate(checkpoint_paths, start=1):
        log(f"[Offline Features] fold {fold_idx}/5")
        paths = auto_dataset_paths(checkpoint_path, extra_roots=[split_dir, "."])
        summary["splits"].append(
            {
                "fold": fold_idx,
                **paths,
                "reference_cache": str(reference_cache_path(split, fold_idx).resolve()),
            }
        )

        split_specs = [
            ("calibration", paths["calibration_csv"]),
            ("test", paths["ae_test_csv"]),
        ]

        fold_feature_paths = [
            results_dir / f"offline_feature_rows_{split}_fold{fold_idx}_{split_name}.csv"
            for split_name, csv_path in split_specs
            if csv_path and Path(csv_path).exists()
        ]
        if fold_feature_paths and all(path.exists() for path in fold_feature_paths):
            for path in fold_feature_paths:
                log(f"[Offline Features] reusing feature rows: {path.name}")
                all_feature_frames.append(pd.read_csv(path))
            continue

        log(f"[Offline Features] loading model fold {fold_idx}")
        model = MyPredictionModel.load(
            checkpoint_path,
            train_csv_override=paths["reference_csv"],
            cv_fold_override=paths["reference_fold"],
        )

        reference_info = load_or_build_reference_info(
            split=split,
            fold_idx=fold_idx,
            checkpoint_path=checkpoint_path,
            reference_csv=paths["reference_csv"],
            cv_fold=paths["reference_fold"],
        )

        for split_name, csv_path in split_specs:
            if not csv_path or not Path(csv_path).exists():
                continue
            feature_rows_csv = (
                results_dir / f"offline_feature_rows_{split}_fold{fold_idx}_{split_name}.csv"
            )
            if feature_rows_csv.exists():
                log(f"[Offline Features] reusing feature rows: {feature_rows_csv.name}")
                all_feature_frames.append(pd.read_csv(feature_rows_csv))
                continue

            log(
                f"[Offline Features] predicting fold {fold_idx} {split_name}: {Path(csv_path).name}"
            )
            prediction_csv = results_dir / f"offline_predictions_fold{fold_idx}_{split_name}.csv"
            if prediction_csv.exists():
                log(f"[Offline Features] reusing predictions: {prediction_csv.name}")
                pred_df = pd.read_csv(prediction_csv)
            else:
                pred_df = predict_csv_with_checkpoint(
                    model,
                    csv_path,
                    output_csv=str(prediction_csv),
                    batch_size=256,
                    cv_fold=paths["calibration_fold"] if split_name == "calibration" else None,
                    fold_role=(
                        "valid"
                        if split_name == "calibration" and paths["calibration_fold"] is not None
                        else None
                    ),
                )

            split_feature_frames = rows_for_all_properties(
                pred_df=pred_df,
                reference_info=reference_info,
                fold_idx=fold_idx,
                split_name=split_name,
                source_csv=csv_path,
                checkpoint_path=checkpoint_path,
                feature_n_jobs=resolved_feature_n_jobs,
                feature_chunk_size=resolved_feature_chunk_size,
                feature_backend=resolved_feature_backend,
            )
            split_feature_df = pd.concat(split_feature_frames, ignore_index=True)
            split_feature_df.to_csv(feature_rows_csv, index=False)
            all_feature_frames.append(split_feature_df)

    if not all_feature_frames:
        raise ValueError("No offline AE feature rows were generated.")

    feature_df = pd.concat(all_feature_frames, ignore_index=True)
    output_feature_csv.parent.mkdir(parents=True, exist_ok=True)
    output_summary_json.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(output_feature_csv, index=False)
    summary["n_rows"] = int(len(feature_df))
    summary["columns"] = list(feature_df.columns)

    with open(output_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log(f"[Offline Features] saved: {output_feature_csv.resolve()}")
    return summary


if __name__ == "__main__":
    args = parse_args()
    result = generate_offline_features(
        split=args.split,
        best_dir=args.best_dir,
        split_dir=args.split_dir,
        output_csv=args.output_csv,
        summary_json=args.summary_json,
        feature_n_jobs=args.feature_n_jobs,
        feature_chunk_size=args.feature_chunk_size,
        feature_backend=args.feature_backend,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
