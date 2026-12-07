# FLAIR reproducibility package v7

FLAIR predicts absorption wavelength (`abs`), emission wavelength (`emi`), photoluminescence quantum yield (`plqy`), and log10 molar extinction coefficient (`em`). Extra Trees (ET) trial 52 estimates the absolute error of each prediction as `pre_AE`.

## Run a prediction

Run the commands from the package root. Download [MORE.pth](https://github.com/IT-fatica/MORE/raw/refs/heads/main/Finetune/pretrain/MORE.pth) from the upstream MORE repository and place it at `models/pretrained/MORE.pth` before prediction or main-model training. Its SHA-256 should be `108cf36470e00de76649f43d19f6a9350e6c84024f7a11ec8f4beaea2ca428d`. The [Conda setup](environment/conda_install_dependencies.txt) targets CUDA training. The bundled ET trial 52 checkpoint was saved with scikit-learn 1.9.0. Use that version for ET inference and [Test15 replay](reproduction/reliability/reliability_models/README.md#reproduce-esi-tables-s32-to-s36). Single-pair inference also requires the PyTorch main-model stack. Run the [environment check](environment/check_environment.py) to inspect installed packages.

```bash
python scripts/04_predict_single.py --check
python scripts/04_predict_single.py --smiles "CCO" --solvent "O" --json
```

| Weights | Purpose |
|---|---|
| `models/pretrained/MORE.pth` | Upstream pretrained MORE encoder; download separately as described above. |
| [Deployment main-model checkpoints](models/main_model/) | Five checkpoints trained using the fixed deployment partition, one `best_model.pt` per fold ([fold 01](models/main_model/fold_01/best_model.pt) through [fold 05](models/main_model/fold_05/best_model.pt)). The public prediction entry point averages these five models. |
| [Development main-model checkpoints](models/main_model_development/) | Ten `best_by_val_r2.pt` checkpoints from five Random and five Scaffold development partitions. Each checkpoint corresponds to the matching file in `data/splits/development/`. |
| [ET_trial52.pkl](models/reliability_model/ET_trial52.pkl) | Default Reliability bundle. Four property-specific regressors use 32 features and predict `log(AE + epsilon)`. |

See the [model directory guide](models/README.md). The [main-model weight index](models/main_model_weights_index.csv) identifies the dataset role, partition, split file, and SHA-256 checksum for all 15 main-model checkpoints.

On first use, the predictor builds `data/cache/prediction_deploy_cache_et.pkl` from the bundled Calibration85 features and deployment reference. Use `--deploy-cache PATH` to choose a different cache location.

## Find results and data

| Analysis | Files |
|---|---|
| Main model | [25 fold-level runs](results/main_model/flair_5x5_train_validation_test_metrics.csv) |
| Main-model ablations (A0–A4) | [Test summaries](results/ablation/ablation_test_metrics_by_variant.csv), [per-run metrics](results/ablation/ablation_run_metrics.csv), and [epoch logs](results/ablation/ablation_epoch_metrics.csv) |
| Held-out-solvent benchmarks | [Original FluoDB-Lite holdout (144 records)](data/benchmarks/held_out_solvents/FluoDB-Lite_12_Held-Out_Solvents.csv), [supplementary benchmark (42 records)](data/benchmarks/held_out_solvents/held_out_solvent_full_vs_without_interaction.csv), and [combined input (53 records)](data/benchmarks/held_out_solvents/held_out_solvent_combined_53.csv) |
| Held-out-solvent ablation (ESI S19) | [Metrics for the separate and combined cohorts](results/held_out_solvents/held_out_solvent_s19_metrics.csv) and [checkpoint and ensemble predictions](results/held_out_solvents/held_out_solvent_combined_53_predictions.csv) |
| Reliability | [Family comparison](results/reliability/reliability_family_comparison.csv), [Test15 metrics](results/reliability/reliability_test15_metrics.csv), and [Reliability run records](reproduction/reliability/reliability_models/README.md) |
| Reliability baselines and ablations | [Test15 risk scores](results/reliability/reliability_test15_risk_scores.csv), [error ranking](results/reliability/reliability_test15_ranking.csv), and [reproduction command](reproduction/reliability/reliability_models/README.md#reproduce-esi-tables-s32-to-s36) |

Use the [results index](results/results_index.csv) to find summary metrics, individual runs, per-record predictions, and the inputs used for evaluation. Each entry gives the path relative to `results/`, record count, row definition, source, and related ESI tables where applicable. The [data guide](data/README.md) describes the development and deployment partitions, the held-out-solvent cohorts, and the paired negative-solvatochromism benchmark (38 compounds, 76 records). See the [data dictionary](docs/data_dictionary.csv) for column definitions and units.

Test15 contains 1,420 canonical solute–solvent pairs and 4,435 property records (1,411 absorption, 1,273 emission, 930 PLQY, and 821 log₁₀ ε). Its pairs are disjoint from Calibration85 and the FLAIR deployment training and validation data. [ET evaluation record](reproduction/reliability/reliability_models/models/ET/test15/validation.json)

## Reproduce an experiment

Use the [reproduction guide](reproduction/README.md) for main-model training, architecture ablations, feature generation, ET replay, and comparator runs. The `scripts/01`–`03` commands also work as compatibility entry points. See the [model card](docs/MODEL_CARD.md) for the ET selection protocol and limitations.

## Package layout

- `reproduction/` contains experiment entry points and the Reliability code, inputs, and run records.
- `src/` contains model definitions, shared feature code, and single-molecule inference.
- `data/` contains the candidate pool, fixed splits, benchmarks, and a prediction-input template. The original FluoDB-Lite source table is not included; obtain it from [Figshare](https://doi.org/10.6084/m9.figshare.26317933.v1).
- `models/` contains the five deployment checkpoints, the ten development checkpoints, and the default ET checkpoint. The upstream pretrained encoder is downloaded separately.
- `results/` contains indexed result tables and receives experiment outputs.
- `scripts/` contains the inference and release entry points and compatibility launchers.
- `environment/`, `docs/`, and `tests/` contain setup instructions, supporting documentation, and [validation commands](tests/VALIDATION.txt).

## Build a release

```bash
python scripts/05_build_release_package.py --destination_parent PATH --name FLAIR-reproducibility-package-v7
```

The builder excludes generated deployment caches and writes a SHA-256 manifest and ZIP checksum. Checkpoint metadata may retain original training paths. The current workflow resolves package inputs relative to the package root.

## Licensing and citation

FLAIR code, documentation, data, results, and trained model weights are licensed under [CC BY 4.0](LICENSE) to the extent that the FLAIR authors own the rights. [Third-party notices](THIRD_PARTY_NOTICES.txt) identify materials subject to other rights and licences. Cite the FLAIR manuscript and the original sources when using this package:

- Zhao, Y., Zhang, C., He, Y., Ji, J., Zhang, Y., Wu, C., Zhang, Z. & Wu, D. *FLAIR: Photophysical Property Prediction and Error-Risk Assessment under Distribution Shift*. Submitted to Digital Discovery. See [CITATION.cff](CITATION.cff).
- Zhu, Y., Fang, J., Ahmed, S. A. H., et al. A modular artificial intelligence framework to facilitate fluorophore design. *Nature Communications* **16**, 3598 (2025). [https://doi.org/10.1038/s41467-025-58881-5](https://doi.org/10.1038/s41467-025-58881-5). FluoDB-Lite dataset: [https://doi.org/10.6084/m9.figshare.26317933.v1](https://doi.org/10.6084/m9.figshare.26317933.v1).
- Son, Y., Noh, D., Heo, G., Park, G. J. & Kwon, S. MORE: Molecule Pretraining with Multi-Level Pretext Task. *Proceedings of the AAAI Conference on Artificial Intelligence* **39**, 20531–20539 (2025). [https://doi.org/10.1609/aaai.v39i19.34262](https://doi.org/10.1609/aaai.v39i19.34262).
