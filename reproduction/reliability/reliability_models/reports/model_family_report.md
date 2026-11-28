# Reliability model comparison

Test15 contains 1,420 canonical solute–solvent pairs and 4,435 property records (1,411 absorption, 1,273 emission, 930 PLQY, and 821 log₁₀ ε). Its pairs are disjoint from Calibration85 and the FLAIR deployment training and validation data.

| Model | Trial | CV Spearman | CV R² | Test15 Spearman | Test15 R² |
|---|---:|---:|---:|---:|---:|
| Extra Trees | 52 | 0.653784 | 0.335689 | 0.724636 | 0.467768 |
| Log-MLP | 34 | 0.650832 | -0.331384 | 0.707343 | 0.468600 |
| HistGradientBoosting | 97 | 0.562081 | 0.300391 | 0.694991 | 0.411899 |
| XGBoost | 68 | 0.561901 | 0.325620 | 0.683315 | 0.410994 |
| Random Forest | 40 | 0.589307 | 0.316792 | 0.682914 | 0.379334 |

Spearman and R² are weighted by property sample count. The package reports MAE and RMSE by property because their units and scales differ.

Calibration85 cross-validation Spearman selected the deployable Extra Trees trial 52. Log-MLP trial 34 had the highest weighted Test15 R².

[Property metrics](../../../../results/reliability/reliability_test15_metrics.csv)
