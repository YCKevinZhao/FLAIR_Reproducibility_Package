# Data files

The original FluoDB-Lite source dataset is not included in this package; it is available from [Figshare](https://doi.org/10.6084/m9.figshare.26317933.v1). `source/ae_pre_holdout_candidate_pool.csv` is the additional candidate pool used when constructing the reliability calibration/held-out split.

`splits/deployment/deployment.csv` is the deployment dataset and contains the complete fixed five-fold assignment in `cv_fold`. For Fold *k*, rows with `cv_fold != k` are training data and rows with `cv_fold == k` are validation data. `splits/deployment/deployment_test.csv` is its fixed test dataset and is shared across all five folds. Of the 44,718 rows in `deployment.csv`, RDKit excludes one invalid solute SMILES (`_original_row_id = 35631`) during data loading, leaving 44,717 records for training and cross-validation (ESI Sections 1.1–1.2).

The main-model deployment partition uses the two files in `splits/deployment/`. Step 2 also reads the candidate pool in `source/`; the default ET workflow reads the bundled Reliability feature tables. The alternative Random/Scaffold partitions in `splits/development/` support additional analyses. Use the [deployment split checker](../reproduction/main_model/check_generated_splits.py) to verify row-ID disjointness and fold membership.

`deployment_test.csv` is the internal holdout of the deployment partition. The benchmarks below use separate evaluation cohorts. See the [data dictionary](../docs/data_dictionary.csv) for definitions and units.

## Held-out-solvent benchmarks

[FluoDB-Lite_12_Held-Out_Solvents.csv](benchmarks/held_out_solvents/FluoDB-Lite_12_Held-Out_Solvents.csv) is the held-out-solvent benchmark after PBS exclusion: 144 records across 12 solvent identities. The manuscript reports 165 preprocessing exclusions, comprising these 144 reserved records and 21 omitted PBS (phosphate-buffered saline) records. The model requires a single solvent SMILES. Preserve this CSV as a separate evaluation dataset; do not use its inherited `split` labels to add records to main-model training or Reliability Calibration85/Test15.

[Supplementary 42-record benchmark](benchmarks/held_out_solvents/held_out_solvent_full_vs_without_interaction.csv) contains the experimental values and original references, together with archived A0 and A4 predictions and absolute errors.

[Combined 53-record input](benchmarks/held_out_solvents/held_out_solvent_combined_53.csv) contains 11 FluoDB-Lite holdout records whose solutes were absent from deployment training, plus the 42 supplementary records. Join the zero-based `source_row_id` to the [development-model predictions](../results/held_out_solvents/held_out_solvent_combined_53_predictions.csv). The [metrics file](../results/held_out_solvents/held_out_solvent_s19_metrics.csv) gives MAE and RMSE for both constituent cohorts and their combination (ESI Table S19).

## Negative solvatochromism benchmark

[negative_solvatochromism_38_compounds.csv](benchmarks/negative_solvatochromism/negative_solvatochromism_38_compounds.csv) contains 38 compounds and 76 paired DCM/TOL records. Its columns are `Compound_ID`, `SMILES`, `Solvent`, `Solvent_SMILES`, `Exp_Abs`, `Exp_Emi`, and `DOI`. `Compound_ID` follows the supplied compound order from 1 to 38; both solvent records share the same ID. Experimental absorption and emission wavelengths are in nm. `DOI` identifies the source article for each compound. All headers and text entries are in English. Use this cohort for separate evaluation, not for main-model training or Reliability calibration.

The source assignments are listed below. For IDs 1-22, the compound labels are indexed in [Telegin et al. (2023), Table 1 and references](https://doi.org/10.3390/ijms24021217); the CSV cites the corresponding original articles.

| Compound_ID | Source article DOI |
|---|---|
| 1, 2 | [10.1016/j.dyepig.2018.05.009](https://doi.org/10.1016/j.dyepig.2018.05.009) |
| 3, 7 | [10.1039/c5tc02954f](https://doi.org/10.1039/c5tc02954f) |
| 4, 8, 12, 13, 15, 18 | [10.1021/jp305551w](https://doi.org/10.1021/jp305551w) |
| 5 | [10.1039/c0cp01147a](https://doi.org/10.1039/c0cp01147a) |
| 6, 22 | [10.1021/acssensors.0c02275](https://doi.org/10.1021/acssensors.0c02275) |
| 9, 10, 17, 20 | [10.1039/c9dt02309g](https://doi.org/10.1039/c9dt02309g) |
| 11, 14, 16 | [10.1039/c5ra17419h](https://doi.org/10.1039/c5ra17419h) |
| 19 | [10.1016/j.optmat.2018.08.007](https://doi.org/10.1016/j.optmat.2018.08.007) |
| 21 | [10.1002/slct.201701897](https://doi.org/10.1002/slct.201701897) |
| 23 | [10.3762/bjoc.21.37](https://doi.org/10.3762/bjoc.21.37) |
| 24 | [10.1021/acs.jpcc.3c04543](https://doi.org/10.1021/acs.jpcc.3c04543) |
| 25, 26, 27, 28, 29 | [10.1002/chem.202203464](https://doi.org/10.1002/chem.202203464) |
| 30, 31, 32, 33, 34, 35, 36, 37, 38 | [10.1039/d4tc04850d](https://doi.org/10.1039/d4tc04850d) |

Rows include literature provenance fields such as `reference(doi)`. Before public release, the authors should confirm that the applicable licenses and journal policy permit redistribution of each source dataset and derived table.

## Reliability inputs

Steps 3 and 4 use the Calibration85 features in the [Reliability inputs](../reproduction/reliability/reliability_models/inputs/intermediate/). Step 3 uses the Test15 features and separate labels for the 1,420-pair evaluation. The Reliability HPO archive carries a byte-identical snapshot of `splits/deployment/deployment.csv` for its input path. Use the [results index](../results/results_index.csv) to locate Test15 metrics, bin tables, and per-record predictions.

Step 2 writes features for new experiments under `../results/intermediate/`. Step 4 builds its deployment cache in `cache/`.
