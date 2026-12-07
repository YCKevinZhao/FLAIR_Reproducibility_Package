from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NAME = "FLAIR-reproducibility-package-v7-et"
RELIABILITY_ARCHIVE = Path("reproduction/reliability/reliability_models")
DEFAULT_ET_CHECKPOINT = Path("models/reliability_model/ET_trial52.pkl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the FLAIR v7 Extra Trees release archive.")
    parser.add_argument("--destination_parent", default=str(ROOT.parent))
    parser.add_argument("--name", default=DEFAULT_NAME)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_ignore(path: str, names: list[str]) -> set[str]:
    directory = Path(path)
    relative = directory.relative_to(ROOT)
    ignored = {
        name
        for name in names
        if name in {".DS_Store", "__pycache__", ".git", "backups", "backups 2"}
        or name.endswith((".pyc", "_smoke"))
        or (directory / name).is_symlink()
    }
    if relative == Path("data"):
        ignored.add("cache")
    if relative == Path("results"):
        ignored.update({"ablation_training", "reliability_et_reproduction", "reliability_reproduction",
                        "reliability_test15_reproduction"})
    if relative == RELIABILITY_ARCHIVE / "code":
        ignored.update({"data", "results", "models"})
    if relative.parts[:2] == ("models", "main_model"):
        ignored.update({"summary.csv", "test_predictions.csv", "training_log.csv", "training_log.npz"})
    if relative == Path("models/reliability_model"):
        ignored.update({
            "prediction_deploy_cache_ae.pkl",
            "prediction_deploy_cache_solvent32.pkl",
            "mlp_expanded_earlystop_hpo100",
            "mlp_fixed_capacity_64x32_vs_256x128",
            "mlp_log_hpo100_cv5_trial65_ensemble",
        })
    if relative == Path("."):
        ignored.update({"MANIFEST.sha256", "batch_predict_bins.py"})
    if relative in {Path("models/reliability_model"), Path("results/final"), Path("results/hpo")}:
        ignored.update(
            name
            for name in names
            if name.startswith(
                (
                    "reliability_rf_",
                    "property_specific_ensemble_",
                    "ml_model_families_",
                    "reliability_model_solvent_features",
                )
            )
        )
    if relative == Path("results/hpo"):
        ignored.add("candidates")
    if relative == Path("src/reliability_model"):
        ignored.update(
            {
                "03_train_rf_leaf1_sqrt_oob.py",
                "04_ablate_redundant_features.py",
                "05_hpo_rf_random_csv.py",
                "05_hpo_rf_staircase.py",
                "07_hpo_ml_model_families.py",
                "solvent_residual_features.py",
            }
        )
    if relative.parts[:2] == ("results", "hpo"):
        ignored.update({"cv_cache", "cv_feature_cache"})
    if relative == Path("results/intermediate"):
        ignored.update(
            name
            for name in names
            if name.startswith(
                ("offline_feature_rows_", "offline_predictions_", "offline_shared_solute_features_")
            )
            or name == "reference_cache_ae_train_and_val.pkl"
        )
    return ignored


def normalize_release_metadata(package_root: Path) -> None:
    """Remove workstation-specific absolute paths from distributed metadata."""
    source_prefix = str(ROOT)
    text_suffixes = {".json", ".csv", ".md", ".txt", ".log", ".cff"}
    for path in package_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8")
        if source_prefix in text:
            path.write_text(text.replace(source_prefix, "."), encoding="utf-8")


def write_manifest(package_root: Path) -> Path:
    manifest = package_root / "MANIFEST.sha256"
    lines = []
    for path in sorted(item for item in package_root.rglob("*") if item.is_file()):
        if path == manifest:
            continue
        relative = path.relative_to(package_root).as_posix()
        lines.append(f"{sha256(path)}  ./{relative}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def verify_required_files(package_root: Path) -> None:
    reproduction = package_root / RELIABILITY_ARCHIVE
    required = [
        package_root / "README.md",
        package_root / "environment/conda_install_dependencies.txt",
        package_root / "data/splits/deployment/deployment.csv",
        package_root / "data/splits/deployment/deployment_test.csv",
        package_root / "MANIFEST.sha256",
        package_root / "scripts/01_train_main_model.py",
        package_root / "scripts/02_extract_reliability_features.py",
        package_root / "scripts/03_train_reliability_model.py",
        package_root / "reproduction/main_model/01_train_main_model.py",
        package_root / "reproduction/main_model/check_generated_splits.py",
        package_root / "reproduction/main_model/run_main_model_ablations.py",
        package_root / "reproduction/reliability/02_extract_reliability_features.py",
        package_root / "reproduction/reliability/03_train_reliability_model.py",
        package_root / DEFAULT_ET_CHECKPOINT,
        package_root / "scripts/04_predict_single.py",
        package_root / "src/reliability_model/predict_single_with_ae.py",
        package_root / "src/reliability_model/reliability_features.py",
        package_root / "src/reliability_model/README.md",
        reproduction / "README.md",
        reproduction / "reports/model_family_comparison.csv",
        reproduction / "inputs/data/splits/deployment/deployment.csv",
    ]
    required.extend(
        reproduction / "code/2-Hyperparameter_Search" / script
        for script in (
            "04_HPO_MLP_random.py",
            "05_HPO_multi_family.py",
            "08_HPO_ET_tableS3.py",
            "09_HPO_HistGB_tableS3.py",
            "10_HPO_XGB_tableS3.py",
        )
    )
    required.extend(
        reproduction / "inputs/intermediate" / filename
        for filename in ("calibration_features_ae_pre.csv", "test_features_ae_pre.csv", "test_labels_ae_pre.csv")
    )
    checkpoints = {
        "ET": DEFAULT_ET_CHECKPOINT.name,
        "RF": "RF_trial40.pkl",
        "MLP": "MLP_seed42_trial34.pt",
        "HistGB": "HistGB_trial97.pkl",
        "XGBoost": "XGBoost_trial68.pkl",
    }
    for family, checkpoint in checkpoints.items():
        model_dir = reproduction / "models" / family
        if family != "ET":
            required.append(model_dir / checkpoint)
        required.extend(model_dir / filename for filename in (
            "hpo/best_params.json",
            "hpo/trials.csv",
            "test15/validation.json",
            "test15/test_predictions_label_free.csv",
            "test15/test15_evaluated_rows.csv",
        ))
    ranking = package_root / "reproduction/reliability/test15_ranking"
    required.extend([
        package_root / "reproduction/reliability/04_reproduce_test15_tables.py",
        ranking / "feature_groups.csv",
        ranking / "calibration85_equal_weight_reference.csv",
    ])
    for ablation in ("Ablation_5_No_Similarity", "Ablation_6_No_Scaffold",
                     "Ablation_7_No_Dispersion", "Ablation_8_No_History"):
        required.extend(ranking / "models" / ablation / f"{prop}.joblib"
                        for prop in ("abs", "emi", "plqy", "em"))
    required.extend(
        package_root / "results/reliability" / f"reliability_test15_{name}.csv"
        for name in ("pairs", "risk_scores", "ranking", "quartiles", "thresholds")
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Release package is missing required files:\n" + "\n".join(missing))


def main() -> None:
    args = parse_args()
    destination_parent = Path(args.destination_parent).expanduser().resolve()
    package_root = destination_parent / args.name
    archive = destination_parent / f"{args.name}.zip"
    checksum = destination_parent / f"{args.name}.zip.sha256"
    existing = [path for path in [package_root, archive, checksum] if path.exists()]
    if existing:
        raise FileExistsError(
            "Release targets already exist:\n" + "\n".join(str(path) for path in existing)
        )

    shutil.copytree(ROOT, package_root, ignore=release_ignore, copy_function=shutil.copy2)
    normalize_release_metadata(package_root)
    write_manifest(package_root)
    verify_required_files(package_root)
    shutil.make_archive(
        str(archive.with_suffix("")), "zip", root_dir=destination_parent, base_dir=args.name
    )
    with zipfile.ZipFile(archive) as handle:
        bad_file = handle.testzip()
        if bad_file is not None:
            raise RuntimeError(f"ZIP CRC verification failed at {bad_file}")
    checksum.write_text(f"{sha256(archive)}  {archive.name}\n", encoding="utf-8")
    file_count = sum(1 for path in package_root.rglob("*") if path.is_file())
    print(f"package_root={package_root}")
    print(f"archive={archive}")
    print(f"archive_sha256={sha256(archive)}")
    print(f"file_count={file_count}")
    print(f"archive_size_bytes={archive.stat().st_size}")


if __name__ == "__main__":
    main()
