# Model weights

The public prediction entry point uses the five main-model checkpoints trained using the fixed deployment partition and the Extra Trees trial 52 Reliability model.

| Component | Directory | Dataset role and use |
|---|---|---|
| Main deployment ensemble | [main_model](main_model/) | Five fold-specific checkpoints trained using the fixed deployment partition. These supply the public prediction ensemble and base predictions for Reliability. |
| Main development models | [main_model_development](main_model_development/) | Ten checkpoints from five Random and five Scaffold development partitions. |
| Reliability | [reliability_model](reliability_model/) | Extra Trees trial 52 for estimating prediction-specific absolute errors. |
| Pretrained encoder | `pretrained/MORE.pth` | Download the MORE encoder separately as described in the [package README](../README.md#run-a-prediction). |

The [main-model weight index](main_model_weights_index.csv) lists all 15 main-model checkpoints with their dataset roles, partition names, split files, and SHA-256 checksums. The development rows also record the selected epoch and validation R² from the supplied training summaries.

The development checkpoints were supplied in a folder named `Deployment`. Its Random and Scaffold run folders identify the development partitions, as recorded in their training summaries.
