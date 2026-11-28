# Reliability reproduction

The Reliability experiment records cover five Reliability models. v7 uses [**Extra Trees (ET), trial 52**](../../../models/reliability_model/ET_trial52.pkl) for `pre_AE`. The other four models are comparators. The [model index](../../../src/reliability_model/README.md) links each checkpoint and its archived results.

| Directory | Contents |
|---|---|
| `models/<family>/` | Comparator checkpoints and family-specific run records. The default ET checkpoint lives under `models/reliability_model/` at the package root. |
| `models/<family>/hpo/` | 100 search trials, selected parameters and available fold-level results or CV caches. |
| `models/<family>/test15/` | Frozen label-free predictions, evaluated rows, metrics and a validation record. |
| `inputs/intermediate/` | Calibration85 features, Test15 features and separate Test15 labels. |
| `inputs/cv_cache/` | Five canonical-pair GroupKFold caches and their manifest. |
| `inputs/data/` | Frozen deployment reference, Calibration85 and Test15 pair tables, and the published ET bin and scaffold records. The deployment reference is identical to the root `data/splits/deployment/deployment.csv`. |
| `code/` | Hyperparameter search, fitting, and archived feature-generation and prediction scripts. |
| `reports/` | Family comparison, Test15 bin summaries and checkpoint replay checks. |

## Check and reproduce

Run the following commands from the FLAIR package root. `--check` validates inputs without training. For the HPO commands, replace `--check` with `--n-trials 100 --workers 4` to run search, fitting and Test15 evaluation. Keep `--seed 42` for Log-MLP. Add `--hpo-only` to stop after the search. For `scripts/04_predict_single.py`, replace `--check` with `--smiles "CCO" --solvent "O"` to run inference.

```bash
python reproduction/reliability/03_train_reliability_model.py --check
python scripts/04_predict_single.py --check

hpo=reproduction/reliability/reliability_models/code/2-Hyperparameter_Search
python "$hpo/05_HPO_multi_family.py" --families rf --check
python "$hpo/09_HPO_HistGB_tableS3.py" --check
python "$hpo/10_HPO_XGB_tableS3.py" --check
python "$hpo/04_HPO_MLP_random.py" --seed 42 --check
```

The replay commands read the packaged inputs directly. Step 3 writes to `results/reliability_et_reproduction/`. The direct HPO commands write to `results/reliability_reproduction/`. Set `FLAIR_HPO_OUTPUT_ROOT` for a separate direct run, or use `--output-root` with Step 3. Use a fresh output directory to start from scratch. Existing compatible trial records and CV caches can be reused.

The ET search recorded Python 3.11.17 and scikit-learn 1.9.0. RF, HistGB and XGBoost recorded Python 3.10.15 and scikit-learn 1.7.2. The HPO entry points load the shared PyTorch feature and model code, including when using `--check`. XGBoost requires `xgboost==2.1.4`. The [CUDA setup](../../../environment/conda_install_dependencies.txt) lists the main-model stack. Use the recorded scikit-learn version for the family being replayed. The CPU table replay below reads frozen features directly.

## Reproduce ESI Tables S32 to S36

From the package root in a CPU environment with Python 3.11 and scikit-learn 1.9.0, run:

```bash
python reproduction/reliability/04_reproduce_test15_tables.py --output-dir results/reliability_test15_reproduction
```

The replay was checked with NumPy 2.4.6, pandas 3.0.5, SciPy 1.17.1, and joblib 1.6.0. It uses the same scikit-learn version as the bundled Extra Trees checkpoints.

The script evaluates the deployed Extra Trees model, ensemble standard deviation, chemical distance (one minus maximum solute Tanimoto similarity), and an equally weighted score based on four Calibration85 feature percentiles. It also loads four property-specific Extra Trees checkpoints for each feature-group ablation. The [feature-group map](../test15_ranking/feature_groups.csv), [Calibration85 percentile reference](../test15_ranking/calibration85_equal_weight_reference.csv), and [16 ablation checkpoints](../test15_ranking/models/) are bundled.

The script writes label-free risk scores for the 1,420 Test15 pairs before reading the measurements. It then regenerates the Spearman ranking (Table S32), ET error quartiles (Table S33), and 46 screening panels (Tables S34–S36). The `method_name` column in the ranking and risk-score exports matches the labels in Table S32. Compare the output with the [published Test15 CSV files](../../../results/reliability/).

## Supplemental Test15 risk comparisons

Run from the package root with NumPy, pandas, and SciPy. Both scripts read the frozen ET evaluation for 1,420 Test15 pairs and 4,435 property records.

```bash
python reproduction/reliability/test15_ranking/01_baseline_comparison.py --output-dir results/reliability_reproduction/test15_supplement
python reproduction/reliability/test15_ranking/02_bootstrap_ci.py --output-dir results/reliability_reproduction/test15_supplement
```

- [01_baseline_comparison.py](../test15_ranking/01_baseline_comparison.py) computes Spearman correlations between each risk score and the observed absolute error for each property. It weights the four property correlations by their sample counts where the correlations are defined. See `baseline_comparison_test15.csv` and `baseline_summary_table.csv`.
- [02_bootstrap_ci.py](../test15_ranking/02_bootstrap_ci.py) estimates how much ET improves the weighted Spearman correlation over each baseline. It resamples records with replacement within each property 1,000 times, using the same draws and properties for ET and the baseline. See `bootstrap_ci_test15.csv` for ET-minus-baseline differences, percentile 95% confidence intervals, and replicate counts. The metadata records the seed and sampling procedure.

For example, ET exceeded ensemble prediction standard deviation by 0.300 weighted Spearman units, with a 95% bootstrap interval of 0.274 to 0.322 on Test15. A positive difference favors ET.

The supplementary comparisons include solvent similarity, mean same-scaffold historical error, and a mean rank across three features within Test15. ESI Table S32 uses a four-feature percentile score calibrated on Calibration85.

## Recorded Test15 results

Test15 contains 1,420 canonical solute–solvent pairs and 4,435 property records (1,411 absorption, 1,273 emission, 930 PLQY, and 821 log₁₀ ε). Its pairs are disjoint from Calibration85 and the FLAIR deployment training and validation data.

| Model | Trial | CV Spearman | CV R² | Test15 Spearman | Test15 R² |
|---|---:|---:|---:|---:|---:|
| Extra Trees | 52 | 0.653784 | 0.335689 | 0.724636 | 0.467768 |
| Log-MLP | 34 | 0.650832 | -0.331384 | 0.707343 | 0.468600 |
| HistGradientBoosting | 97 | 0.562081 | 0.300391 | 0.694991 | 0.411899 |
| XGBoost | 68 | 0.561901 | 0.325620 | 0.683315 | 0.410994 |
| Random Forest | 40 | 0.589307 | 0.316792 | 0.682914 | 0.379334 |

Spearman and R² are weighted by property sample count. The package reports MAE and RMSE by property because their units and scales differ.

[Family comparison](reports/model_family_comparison.csv) · [Test15 bins](reports/test15_bin_report.md) · [Checkpoint replay checks](reports/test15_checkpoint_replay.json)
