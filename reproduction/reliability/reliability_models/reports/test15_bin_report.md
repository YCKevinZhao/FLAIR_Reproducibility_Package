# Reliability Test15 results by bin

Test15 contains 1,420 canonical solute–solvent pairs and 4,435 property records (1,411 absorption, 1,273 emission, 930 PLQY, and 821 log₁₀ ε). Its pairs are disjoint from Calibration85 and the FLAIR deployment training and validation data.

Observed AE is the absolute difference between the FLAIR prediction and the measurement. MAE and RMSE measure the error of the Reliability estimate.

- [Experimental-value bins](test15_ae_by_experimental_bin.csv) report each property separately. Bins include the lower edge. The last PLQY bin includes 1.0.
- [Observed-AE bins](test15_ae_by_observed_ae_bin.csv) pool properties on their native scales.
- [All bin metrics](../../../../results/reliability/reliability_test15_bin_metrics.csv) include scaffold families and additional log₁₀ ε bins.
- [ET screening thresholds](../../../../results/reliability/reliability_test15_thresholds.csv) report per-bin counts and denominators. The [Test15 replay](../README.md#reproduce-esi-tables-s32-to-s36) regenerates these counts and the error ranking and quartile tables.
