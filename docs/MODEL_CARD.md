# Model card

## Main model

The main-model workflow requires the downloaded MORE encoder at `models/pretrained/MORE.pth`. The five checkpoints under `models/main_model/fold_01` through `fold_05` were trained using the fixed deployment partition. The public prediction entry point and Reliability workflow use the mean of their five property predictions. Ten development checkpoints, covering Random_1–Random_5 and Scaffold_1–Scaffold_5, are stored under [models/main_model_development](../models/main_model_development/). Their corresponding development split files and SHA-256 checksums are listed in the [main-model weight index](../models/main_model_weights_index.csv).

## Default reliability model

`scripts/04_predict_single.py` uses the [Extra Trees trial 52 bundle](../models/reliability_model/ET_trial52.pkl). It contains four property-specific regressors trained on `log(AE + epsilon)` with sample weights and 32 structural, neighborhood, historical-error, fold-variation, and solvent features.

ET hyperparameter selection used 100 candidates and five-fold canonical solute–solvent GroupKFold within Calibration85. Trial 52 achieved a sample-count-weighted pooled out-of-fold Spearman of 0.653784. [ET search record](../reproduction/reliability/reliability_models/models/ET/hpo/best_params.json)

Step 3 reproduces the ET search and final fit. It freezes Test15 predictions before loading labels. The [recorded evaluation](../reproduction/reliability/reliability_models/models/ET/test15/validation.json) covers 4,435 property records from 1,420 canonical solute–solvent pairs.

## Intended use

The package supports reproduction of the manuscript analysis and reliability assessment for solute-solvent photophysical-property predictions. Experimental validation is still required.

## Limitations

Test15 comes from the merged evaluation pool, not a completely independent external cohort. Applicability may degrade for novel chemical scaffolds or solvents outside the represented domain. Load pickle and PyTorch checkpoint files only from trusted sources.
