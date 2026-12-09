# NYC Yellow Taxi Trip Duration Prediction

A DS 7200 final project that compares linear regression, random forest, and gradient-boosted trees in PySpark. The pipelines tune candidates with shared three-fold cross-validation, select a model by validation MAE, and score the chosen model on the held-out test set.

## Contents

- [Model training notebook](outputs/01_model_training.ipynb) fits and compares the three pipelines.
- [Results analysis notebook](outputs/02_results_analysis.ipynb) scores the selected pipeline and plots validation MAE, grouped test errors, and hyperparameter sensitivity.
- [Batch scripts](work/) run the same workflow with Slurm.

## Reproduce the experiment

Use a Python notebook kernel with PySpark 4.2.0, Java 21, and Matplotlib. Supply the preprocessed trip data as Parquet in `data/train`, `data/validation`, and `data/test`, or set `TAXI_DATA_DIR` to the parent of these splits. The scripts expect the original project splits, including the pickup-month partitions and original validation and test row counts.

Open the training notebook from the repository root or `outputs/` and set `RUN_TRAINING` to `True`. Once it saves the pipelines and validation results, open the analysis notebook and set `RUN_TEST_EVALUATION` to `True`. Figures generated through the notebook are saved under `work/regenerated_figures/`.

The Slurm launcher uses the cluster's PySpark module. Adjust the module and resource requests for your cluster and supply a project account if your cluster requires one.

```bash
train_job=$(sbatch --parsable --job-name=taxi-train --array=0-2 work/run.sbatch)
sbatch --job-name=taxi-test --dependency="afterok:${train_job%%;*}" --kill-on-invalid-dep=yes work/run.sbatch test
```

The course handoff contains the report, metrics, plots, and fitted models. The GitHub repository contains the source code and these reproduction instructions.
