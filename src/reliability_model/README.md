# Reliability runtime

[Single-molecule inference](predict_single_with_ae.py) combines the five main-model predictions and reports `pre_AE`. See the [package quick start](../../README.md#run-a-prediction) for the command and the [reproduction guide](../../reproduction/README.md#reliability-features-and-extra-trees) for feature extraction and ET training.

| Family | Trial | Checkpoint |
|---|---:|---|
| Extra Trees (default) | 52 | [ET_trial52.pkl](../../models/reliability_model/ET_trial52.pkl) |
| Random Forest | 40 | [RF_trial40.pkl](../../reproduction/reliability/reliability_models/models/RF/RF_trial40.pkl) |
| Log-MLP, seed 42 | 34 | [MLP_seed42_trial34.pt](../../reproduction/reliability/reliability_models/models/MLP/MLP_seed42_trial34.pt) |
| Histogram Gradient Boosting | 97 | [HistGB_trial97.pkl](../../reproduction/reliability/reliability_models/models/HistGB/HistGB_trial97.pkl) |
| XGBoost | 68 | [XGBoost_trial68.pkl](../../reproduction/reliability/reliability_models/models/XGBoost/XGBoost_trial68.pkl) |

See the [Reliability results and replay instructions](../../reproduction/reliability/reliability_models/README.md).
