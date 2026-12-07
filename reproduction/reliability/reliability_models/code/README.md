# Reliability search and training code

The ESI compares five Reliability model families. The selected trials are Log-MLP 34, RF 40, ET 52, HistGB 97, and XGBoost 68. Extra Trees is the deployed Reliability model.

## Hyperparameter search and final fitting

| Model | Entry point under 2-Hyperparameter_Search | Training implementation |
|---|---|---|
| Log-MLP | `04_HPO_MLP_random.py --seed 42` | `train_final_and_evaluate` fits four endpoint models using the selected parameters. |
| Random Forest | `05_HPO_multi_family.py --families rf` | The shared engine fits and evaluates the selected trial. |
| Extra Trees | `08_HPO_ET_tableS3.py` | Uses the shared engine in `05_HPO_multi_family.py`. |
| HistGradientBoosting | `09_HPO_HistGB_tableS3.py` | Uses the shared engine in `05_HPO_multi_family.py`. |
| XGBoost | `10_HPO_XGB_tableS3.py` | Uses the shared engine in `05_HPO_multi_family.py`. |

Each search evaluates 100 candidate configurations using five-fold canonical-pair GroupKFold on Calibration85. The selection metric is sample-count-weighted pooled out-of-fold Spearman. After selection, the same entry point fits the winning configuration on Calibration85 and evaluates the frozen predictions on Test15. `--hpo-only` stops after hyperparameter search. `--check` checks required inputs.

The archived `tableS3` filenames refer to the earlier ESI numbering. The [reproduction commands](../README.md#check-and-reproduce) specify the supported entry points and output locations.

## Shared training and feature modules

| Directory | Contents |
|---|---|
| `1-Feature_Generation/` | Base-model prediction and Reliability feature extraction. |
| `3-Final_Training/` | Shared error-model fitting routines and the RF feature, aggregation, weighting, and training pipeline used by both HPO engines. |
| `4-Prediction/` | Archived prediction implementation. The public command is `scripts/04_predict_single.py` at the package root. |
| `5-Shared_Modules/` | Feature definitions, model interfaces, Log-MLP implementation, and Reliability search-space definitions (Table S6 in the current ESI). |
| `6-Entry_Points/` | `05_summarize_reliability_results.py` collects the model-family results. |

`01_HPO_ablation.py` runs the earlier Random Forest redundancy study within Calibration85. The Extra Trees feature-group ablations and simple baselines in ESI Table S32 use the [Test15 reproduction command](../README.md#reproduce-esi-tables-s32-to-s36). `prepare_legacy_inputs.sh` stages the archived feature tables for workflows using the local code-tree layout.

## Input datasets

Calibration85 contains 20,103 property records. Test15 contains 1,420 canonical solute–solvent pairs and 4,435 property records (1,411 absorption, 1,273 emission, 930 PLQY, and 821 log₁₀ ε). Its pairs are disjoint from Calibration85 and the FLAIR deployment training and validation data. Test15 features and labels are stored separately in `../inputs/intermediate/`.

The random-search seeds are MLP 42, RF 202608251, ET 202608252, HistGB 202608253, and XGBoost 202608254. Numerical seeds are part of the recorded experiment configuration.
