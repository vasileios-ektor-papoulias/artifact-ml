# Artifact-Torch Demo: Regression with MLP

> An experiment that trains a neural network to predict a number.

<p align="center">
  <img src="../../assets/artifact_ml_logo.svg" width="400" alt="Artifact-ML Logo">
</p>

---

## 📋 Overview

The model of this demo is a multilayer perceptron (MLP): a small neural network of fully connected layers. It predicts the highest heart rate that a patient reaches in an exercise test from six numbers about them.

The demo shows how to:

1. Write a `Regressor`, the interface that [`artifact-torch`](https://github.com/vasileios-ektor-papoulias/artifact-ml/tree/main/artifact-torch) asks of a model that predicts a number.
2. Train it in a `RegressionExperiment` that computes scores and plots on the training and the validation data while the model learns.

## 🚀 Getting Started

### Prerequisites

Set up the workspace:

```bash
git clone https://github.com/vasileios-ektor-papoulias/artifact-ml.git
cd artifact-ml/artifact-torch
uv sync
```

### Execution: Script

Run this code from the `artifact-torch` directory:

```python
import pandas as pd
from artifact_experiment.tracking import DataSplit, FilesystemTrackingClient
from artifact_torch.regression import TargetSpec
from sklearn.model_selection import train_test_split

from demos.regression.config import (
    DATASET_PATH,
    EXPERIMENT_ID,
    LS_FEATURES,
    LS_HIDDEN_SIZES,
    TARGET,
    VALIDATION_SHARE,
)
from demos.regression.data_utils import DemoDataUtils
from demos.regression.experiment import HeartRateExperiment
from demos.regression.model import MLPRegressor

df = pd.read_csv(DATASET_PATH)
target_spec = TargetSpec(target_name=TARGET)

df_train, df_val = train_test_split(df, test_size=VALIDATION_SHARE, random_state=42)
split_to_df = {DataSplit.TRAIN: df_train, DataSplit.VALIDATION: df_val}

tracking_client = FilesystemTrackingClient.build(experiment_id=EXPERIMENT_ID)

experiment = HeartRateExperiment.build(
    model=MLPRegressor.build(
        target_spec=target_spec,
        n_features=len(LS_FEATURES),
        ls_hidden_sizes=LS_HIDDEN_SIZES,
        sr_train_targets=df_train[TARGET],
    ),
    data_loaders={
        split: DemoDataUtils.build_data_loader(df=df_split)
        for split, df_split in split_to_df.items()
    },
    artifact_routine_data={
        split: DemoDataUtils.build_artifact_routine_data(df=df_split, target_spec=target_spec)
        for split, df_split in split_to_df.items()
    },
    artifact_routine_data_spec=target_spec,
    tracking_client=tracking_client,
)
experiment.run()
tracking_client.stop()

print(experiment.epoch_scores.dropna())
```

The tracking client writes the scores and plots in the background. `stop()` waits until all are written.

### Execution: Notebook

`demos/regression/demo.ipynb` runs the same steps one by one.

### Files

| File | What it holds |
| --- | --- |
| `config.py` | The path and columns of the dataset, the sizes of the network and the settings of the training |
| `dataset.py` | The dataset class, which gives the training one patient at a time |
| `data_utils.py` | The data loader, which feeds the dataset to the training in batches, and the data with known heart rates on which the scores and plots are computed |
| `model.py` | The model |
| `artifact_plan.py` | Which scores and plots are computed from the predictions |
| `artifact_routine.py` | On which data, and how often, they are computed |
| `loss_plan.py`, `loss_routine.py` | The same for the loss of the model |
| `trainer.py` | The training loop's optimizer, device and number of epochs |
| `experiment.py` | The experiment, which puts the trainer and the routines together |
| `../shared/` | What this demo has in common with another one: a training without extras, such as a changing learning rate or saved copies of the model |

### Export Directory

`FilesystemTrackingClient` writes the scores and plots to `~/artifact_ml/<experiment_id>/<run_id>/`, and prints the path when the experiment starts.

## 📊 Dataset

The demo uses the heart disease table `artifact-torch/assets/real.csv`.

**Features:** `Age`, `RestingBP` (blood pressure at rest), `Cholesterol`, `FastingBS` (1 if the blood sugar before a meal is high), `Oldpeak` (ST depression: how far exercise lowers one section, the ST segment, of the electrocardiogram) and `HeartDisease` (1 if the patient has a heart disease).

**Target:** `MaxHR`, the highest heart rate in an exercise test, in beats per minute.

## 🎯 Model Architecture

Two hidden layers of 64 and 32 units, each followed by batch normalization and a LeakyReLU activation, and one output. The output says how far the prediction is from the mean heart rate of the training data, measured in standard deviations (one standard deviation is the typical distance of a heart rate from that mean). The model turns it into beats per minute. The loss, the number that the training makes smaller, is the mean squared error: the mean of the squared differences between the predicted and the true heart rates.
