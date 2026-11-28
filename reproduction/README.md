# Reproduce the FLAIR experiments

Run commands from the package root. Each `--check` command checks its inputs without starting training or feature extraction.

## Main model and ablations

```bash
python reproduction/main_model/check_generated_splits.py
python reproduction/main_model/01_train_main_model.py --check
python reproduction/main_model/run_main_model_ablations.py --check
```

For fold *k*, train on the deployment rows with `cv_fold != k` and validate on those with `cv_fold == k`. Evaluate every fold on the same deployment test table. Remove `--check` from the main-model command to retrain all five folds or pass `--single_run 1` to train fold 1. The main-model training entry point writes to `models/main_model/` and can replace the corresponding bundled checkpoints. Use a working copy for retraining. Full training is computationally intensive and uses the CUDA environment documented in [the setup file](../environment/conda_install_dependencies.txt).

The bundled [deployment checkpoints](../models/main_model/) support the public five-model prediction ensemble. The [development checkpoints](../models/main_model_development/) contain five Random and five Scaffold runs corresponding to `data/splits/development/development_<partition>.csv`. The [weight index](../models/main_model_weights_index.csv) maps each checkpoint to its dataset role and split file.

| Variant | Model configuration |
|---|---|
| A0 | Full model |
| A1 | Without Pretrained Chemical-Prior Representation |
| A2 | Without Solute Graph Transformer. Solute atom tokens are retained for the interaction representation. |
| A3 | Without Solvent Graph Transformer. A solvent Morgan fingerprint and concatenation replace the solvent graph encoder and interaction pathway. |
| A4 | Without Solute–Solvent Interaction Representation. Concatenation replaces self-attention fusion. |

Each variant uses five Random and five Scaffold partitions with fixed Train, Val, and Test labels. The A0 runner uses the solvent encoder dimensions, early-stopping patience, and solute readout recovered from the archived A0 checkpoints. The [test summary](../results/ablation/ablation_test_metrics_by_variant.csv) reports the mean and sample standard deviation across five partitions per split strategy.

```bash
python reproduction/main_model/run_main_model_ablations.py --variant A4 --split random --single_run 1
```

Ablation outputs go to `results/ablation_training/`. Use `--output-root` to set a different path. The [held-out-solvent benchmark inputs](../data/benchmarks/held_out_solvents/) include the original 144 records, the 42-record supplement, and the 53-record input for ESI Table S19. The [recorded predictions](../results/held_out_solvents/held_out_solvent_combined_53_predictions.csv) and [S19 metrics](../results/held_out_solvents/held_out_solvent_s19_metrics.csv) use the development models for A0 and A4 on the Random and Scaffold partitions. The metrics compare the two five-model ensembles on each cohort.

## Reliability features and Extra Trees

```bash
python reproduction/reliability/02_extract_reliability_features.py --check
python reproduction/reliability/03_train_reliability_model.py --check
python reproduction/reliability/03_train_reliability_model.py --n-trials 100 --workers 4
```

Remove `--check` from the feature-extraction command to generate tables for a new experiment under `results/intermediate/`. The ET replay and the prediction entry point read the bundled Reliability inputs, so you can run either using the supplied artifacts.

The ET search evaluated 100 candidates using five-fold GroupKFold grouped by canonical solute–solvent pair within Calibration85. Trial 52 achieved a sample-count-weighted pooled out-of-fold Spearman correlation of 0.653784. The full replay fits the selected configuration on Calibration85, freezes Test15 predictions, then loads the Test15 labels for scoring. Add `--hpo-only` to stop after search. The replay can reuse the archived grouped CV cache when the inputs match.

For the historical ET search and final fit, use Python 3.11.17 and scikit-learn 1.9.0 with the [training dependencies](reliability/reliability_models/README.md#check-and-reproduce). ET writes new artifacts to `results/reliability_et_reproduction/`. Use `--output-root` to change the destination. [ET HPO record](reliability/reliability_models/models/ET/hpo/best_params.json)

The [Reliability guide](reliability/reliability_models/README.md) documents frozen inputs, comparator commands, and results. The [Test15 reproduction command](reliability/reliability_models/README.md#reproduce-esi-tables-s32-to-s36) replays the three simple baselines, four ET ablations, and full ET, then rebuilds ESI Tables S32–S36. The [archive code notes](reliability/reliability_models/code/README.md) describe the earlier Reliability experiments and their additional input requirements.
