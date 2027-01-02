# User Guide

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

## Usage Sketch

### Validation Plan Configuration

```python
from artifact_experiment.table_comparison import (
    TableComparisonArrayCollections,
    TableComparisonArrayCollectionType,
    TableComparisonArrayType,
    TableComparisonPlan,
    TableComparisonPlotCollections,
    TableComparisonPlotCollectionType,
    TableComparisonPlots,
    TableComparisonPlotType,
    TableComparisonScoreCollections,
    TableComparisonScoreCollectionType,
    TableComparisonScores,
    TableComparisonScoreType,
)

class MyArtifactPlan(TableComparisonPlan):
    @staticmethod
    def _get_score_types() -> list[TableComparisonScoreType]:
        return [
            TableComparisonScores.MEAN_JS_DISTANCE,
            TableComparisonScores.CORRELATION_DISTANCE,
        ]

    @staticmethod
    def _get_array_types() -> list[TableComparisonArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> list[TableComparisonPlotType]:
        return [
            TableComparisonPlots.PDF,
            TableComparisonPlots.CDF,
            TableComparisonPlots.PCA_JUXTAPOSITION,
        ]

    @staticmethod
    def _get_score_collection_types() -> list[TableComparisonScoreCollectionType]:
        return [TableComparisonScoreCollections.JS_DISTANCE]

    @staticmethod
    def _get_array_collection_types() -> list[TableComparisonArrayCollectionType]:
        return [
            TableComparisonArrayCollections.MEAN_JUXTAPOSITION,
            TableComparisonArrayCollections.STD_JUXTAPOSITION,
        ]

    @staticmethod
    def _get_plot_collection_types() -> list[TableComparisonPlotCollectionType]:
        return [TableComparisonPlotCollections.PDF]
```

`TableComparisonScores` is a catalog: a class that lists the scores of the toolkit by name. `TableComparisonScoreType` is the type of its entries. Each kind of artifact has both.

**Note**: all six type getters are required abstract hooks. Returning an empty list (as `_get_array_types` does above) declares that no artifacts of that kind should be computed.

### Custom Artifacts

A plan lists your [custom artifacts](https://artifact-ml.readthedocs.io/en/latest/artifact-core/user_guide/#implementing-custom-artifacts) among the built-in ones. Artifacts are computed in the order of the list:

```python
from my_project.custom_artifacts.custom_score import CustomScores

class MyCustomScorePlan(MyArtifactPlan):
    @staticmethod
    def _get_score_types() -> list[TableComparisonScoreType]:
        return [TableComparisonScores.MEAN_JS_DISTANCE, CustomScores.CUSTOM_SCORE]
```

### Overriding Hyperparameters

Artifacts are computed with the hyperparameters in your [configuration](https://artifact-ml.readthedocs.io/en/latest/artifact-core/user_guide/#configuring-artifact-hyperparameters). To use others in a specific plan, implement the optional hook `_get_hyperparams_overrides`:

```python
from artifact_core.table_comparison.hyperparams import MeanJSDistanceScoreHyperparams
from artifact_experiment.table_comparison import HyperparamsOverride
from my_project.custom_artifacts.custom_score import CustomScoreHyperparams

class MyFineGrainedPlan(MyCustomScorePlan):
    @staticmethod
    def _get_hyperparams_overrides() -> list[HyperparamsOverride]:
        return [
            HyperparamsOverride(
                artifact_type=TableComparisonScores.MEAN_JS_DISTANCE,
                hyperparams=MeanJSDistanceScoreHyperparams(
                    n_bins_cts_histogram=50, categorical_only=False
                ),
            ),
            HyperparamsOverride(
                artifact_type=CustomScores.CUSTOM_SCORE,
                hyperparams=CustomScoreHyperparams(threshold=0.5, use_weights=True),
            ),
        ]
```

The hook returns the overrides of scores, arrays, plots and their collections alike. Artifacts without an override keep their configured hyperparameters.

**Note**: an override provides all hyperparameters of its artifact. Unlike a configuration file, it is not merged with the defaults.

The toolkit pages of `artifact-core` list the hyperparameters of each artifact: [table comparison](https://artifact-ml.readthedocs.io/en/latest/artifact-core/domain_toolkits/table_comparison/#hyperparameters), [binary classification](https://artifact-ml.readthedocs.io/en/latest/artifact-core/domain_toolkits/binary_classification/#hyperparameters), [multiclass classification](https://artifact-ml.readthedocs.io/en/latest/artifact-core/domain_toolkits/multiclass_classification/#hyperparameters), [regression](https://artifact-ml.readthedocs.io/en/latest/artifact-core/domain_toolkits/regression/#hyperparameters).

A type checker in your editor reports an override with the hyperparameters of another artifact. These mistakes raise an error when the plan is created:

| Mistake | Error |
| --- | --- |
| The hyperparameters are `None`. | `TypeError` |
| The artifact is not in the plan. | `ValueError` |
| The artifact has two overrides. | `ValueError` |
| The hyperparameters belong to another artifact. | `TypeError` |

### Validation Plan Execution

```python
import pandas as pd

from artifact_experiment.table_comparison import TabularDataSpec

# Load and prepare data
df_real = pd.read_csv("real_data.csv")
df_synthetic = pd.read_csv("synthetic_data.csv")

continuous_features = ["feature1", "feature2", "feature3"]
resource_spec = TabularDataSpec.from_df(
    df=df_real,
    cts_features=continuous_features,
    cat_features=[col for col in df_real.columns if col not in continuous_features]
)

# Execute validation plan
plan = MyArtifactPlan.create(resource_spec=resource_spec)
plan.execute_table_comparison(dataset_real=df_real, dataset_synthetic=df_synthetic)

# Access computed artifacts
js_distance = plan.scores.get("MEAN_JS_DISTANCE")
pca_plot = plan.plots.get("PCA_JUXTAPOSITION")
feature_means = plan.array_collections.get("MEAN_JUXTAPOSITION")
```

### Experiment Tracking Integration

#### MLflow Integration
```python
from artifact_experiment.tracking import MlflowTrackingClient

# Create tracking client: pass the experiment name as experiment_id;
# the MLflow experiment is created automatically if it doesn't exist
MLFLOW_EXPERIMENT_NAME = "artifact-experiment-demo"
mlflow_client = MlflowTrackingClient.build(experiment_id=MLFLOW_EXPERIMENT_NAME)

# Create validation plan with tracking enabled
plan = MyArtifactPlan.create(resource_spec=resource_spec, tracking_client=mlflow_client)

# Execute validation (results automatically logged to MLflow)
plan.execute_table_comparison(dataset_real=df_real, dataset_synthetic=df_synthetic)

# Stop the client (flushes the background logging worker and terminates the MLflow run)
mlflow_client.stop()
```

`build` reads the tracking server from the `MLFLOW_TRACKING_URI` environment variable and creates (or resumes) the run named `run_id`. To track into a run you have already created—e.g. one you tagged yourself or that another tool owns—hand over your own `MlflowClient` and the run's MLflow id (`run_uuid`, i.e. `run.info.run_id`; artifact-experiment reserves `run_id` for the user-chosen run name) instead:

```python
from mlflow.tracking import MlflowClient

from artifact_experiment.tracking import MlflowTrackingClient

client = MlflowClient(tracking_uri="http://localhost:5000")
experiment = client.get_experiment_by_name("artifact-experiment-demo")
run = client.create_run(experiment_id=experiment.experiment_id, tags={"team": "research"})

# The run must be RUNNING, otherwise InactiveMlflowRunError is raised
mlflow_client = MlflowTrackingClient.from_run_uuid(client=client, run_uuid=run.info.run_id)
```

`artifact_experiment.tracking` loads `ClearMLTrackingClient` on first access, so importing the MLflow, filesystem or in-memory clients (or `DataSplit`, `File` and the abstract `TrackingClient`) doesn't import the ClearML SDK.

#### ClearML Integration
```python
from artifact_experiment.tracking import ClearMLTrackingClient

# Create ClearML tracking client
CLEAR_ML_PROJECT_NAME = "artifact-experiment-demo"
clearml_client = ClearMLTrackingClient.build(experiment_id=CLEAR_ML_PROJECT_NAME)

# Create and execute validation plan
plan = MyArtifactPlan.create(resource_spec=resource_spec, tracking_client=clearml_client)
plan.execute_table_comparison(dataset_real=df_real, dataset_synthetic=df_synthetic)
clearml_client.stop()
```

`build` needs to know your ClearML server and your credentials. Give them in one of these ways:

- Run `clearml-init` in the terminal. It writes the configuration file `clearml.conf` to your home directory.
- Set the environment variable `CLEARML_CONFIG_FILE` to the path of a configuration file. ClearML then reads this file and not the one in your home directory.
- Set the environment variables `CLEARML_API_HOST`, `CLEARML_API_ACCESS_KEY` and `CLEARML_API_SECRET_KEY`. All three are needed, also for a server on your own machine.

To log to a task that you already have, use `ClearMLTrackingClient.from_native_run(native_run=task)`. Scores and plots continue after those that the task holds. Use one such client per task at a time: ClearML takes a few seconds to show what it was sent, so a second client may give its results the iterations of the first and replace them.

#### Local Filesystem Integration
```python
from artifact_experiment.tracking import FilesystemTrackingClient

# Create filesystem tracking client (saves to ~/artifact_ml/)
EXPERIMENT_ID = "artifact-experiment-demo"
filesystem_client = FilesystemTrackingClient.build(experiment_id=EXPERIMENT_ID)

# Create and execute validation plan
plan = MyArtifactPlan.create(resource_spec=resource_spec, tracking_client=filesystem_client)
plan.execute_table_comparison(dataset_real=df_real, dataset_synthetic=df_synthetic)
filesystem_client.stop()

# Results saved to ~/artifact_ml/artifact-experiment-demo/<filesystem_client.run.run_id>
```

### Binary Classification Validation

Alongside table comparison, the package ships a domain plan for classifier evaluation: `BinaryClassificationPlan`. It is used the same way — subclass it, implement the six artifact type getters (with the catalogs `BinaryClassificationScores`, `BinaryClassificationPlots` and so on), and instantiate with `create`:

```python
from artifact_experiment.binary_classification import BinaryClassificationPlan

class MyClassificationPlan(BinaryClassificationPlan):
    # Implement _get_score_types, _get_array_types, _get_plot_types,
    # _get_score_collection_types, _get_array_collection_types,
    # _get_plot_collection_types
    ...

plan = MyClassificationPlan.create(resource_spec=class_spec, tracking_client=mlflow_client)
plan.execute_classifier_evaluation(true=y_true, predicted=y_pred, probs_pos=y_probs)
```

### Multiclass Classification Validation

`MulticlassClassificationPlan` evaluates models that assign one of several classes to each item. Binary classification singles out one class as the positive one, the class to detect. Here all classes are treated alike, so the plan takes the probability of every class. The probabilities are optional.

This example computes the accuracy, and the recall of each class (the share of its items that the model recognises):

```python
from artifact_experiment.multiclass_classification import (
    ClassSpec,
    MulticlassClassificationArrayCollectionType,
    MulticlassClassificationArrayType,
    MulticlassClassificationPlan,
    MulticlassClassificationPlotCollectionType,
    MulticlassClassificationPlotType,
    MulticlassClassificationScoreCollections,
    MulticlassClassificationScoreCollectionType,
    MulticlassClassificationScores,
    MulticlassClassificationScoreType,
)


class AnimalPlan(MulticlassClassificationPlan):
    @staticmethod
    def _get_score_types() -> list[MulticlassClassificationScoreType]:
        return [MulticlassClassificationScores.ACCURACY]

    @staticmethod
    def _get_array_types() -> list[MulticlassClassificationArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> list[MulticlassClassificationPlotType]:
        return []

    @staticmethod
    def _get_score_collection_types() -> list[MulticlassClassificationScoreCollectionType]:
        return [MulticlassClassificationScoreCollections.RECALL_BY_CLASS]

    @staticmethod
    def _get_array_collection_types() -> list[MulticlassClassificationArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[MulticlassClassificationPlotCollectionType]:
        return []


class_spec = ClassSpec(class_names=["bird", "cat", "dog"])
plan = AnimalPlan.create(resource_spec=class_spec)

plan.execute_classifier_evaluation(
    true={0: "bird", 1: "cat", 2: "dog", 3: "dog"},
    predicted={0: "bird", 1: "cat", 2: "cat", 3: "dog"},
    probs={
        0: [0.8, 0.1, 0.1],
        1: [0.2, 0.5, 0.3],
        2: [0.1, 0.6, 0.3],
        3: [0.1, 0.2, 0.7],
    },
)

plan.scores  # {"ACCURACY": 0.75}
plan.score_collections  # {"RECALL_BY_CLASS": {"bird": 1.0, "cat": 1.0, "dog": 0.5}}
```

Each list in `probs` has the probabilities of one item, in the order of `class_names`. To send the results to an experiment tracker, give `create` a `tracking_client` as above.

### Regression Validation

`RegressionPlan` evaluates models that predict a number for each item, such as the price of a house. This example computes the mean absolute error (how far a prediction is from the true value on average), and the error for the cheap and for the expensive half of the houses:

```python
from artifact_core.regression.hyperparams import TrueValueBinsHyperparams
from artifact_experiment.regression import (
    HyperparamsOverride,
    RegressionArrayCollectionType,
    RegressionArrayType,
    RegressionPlan,
    RegressionPlotCollectionType,
    RegressionPlotType,
    RegressionScoreCollections,
    RegressionScoreCollectionType,
    RegressionScores,
    RegressionScoreType,
    TargetSpec,
)


class HousePricePlan(RegressionPlan):
    @staticmethod
    def _get_score_types() -> list[RegressionScoreType]:
        return [RegressionScores.MAE]

    @staticmethod
    def _get_array_types() -> list[RegressionArrayType]:
        return []

    @staticmethod
    def _get_plot_types() -> list[RegressionPlotType]:
        return []

    @staticmethod
    def _get_score_collection_types() -> list[RegressionScoreCollectionType]:
        return [RegressionScoreCollections.MAE_BY_TRUE_VALUE_BIN]

    @staticmethod
    def _get_array_collection_types() -> list[RegressionArrayCollectionType]:
        return []

    @staticmethod
    def _get_plot_collection_types() -> list[RegressionPlotCollectionType]:
        return []

    @staticmethod
    def _get_hyperparams_overrides() -> list[HyperparamsOverride]:
        return [
            HyperparamsOverride(
                artifact_type=RegressionScoreCollections.MAE_BY_TRUE_VALUE_BIN,
                hyperparams=TrueValueBinsHyperparams(n_bins=2),
            )
        ]


target_spec = TargetSpec(target_name="price")
plan = HousePricePlan.create(resource_spec=target_spec)

plan.execute_regression_evaluation(
    true={0: 210.0, 1: 340.0, 2: 275.0, 3: 180.0},
    predicted={0: 200.0, 1: 360.0, 2: 270.0, 3: 185.0},
)

plan.scores  # {"MAE": 10.0}
plan.score_collections  # {"MAE_BY_TRUE_VALUE_BIN": {"BIN_1": 7.5, "BIN_2": 12.5}}
```

The target is the number that the model predicts. A `TargetSpec` holds its name. `MAE_BY_TRUE_VALUE_BIN` sorts the items by their true value and splits them into groups of about the same size, called bins. The override sets the number of bins to 2: `BIN_1` holds the lower true values, `BIN_2` the higher ones. To send the results to an experiment tracker, give `create` a `tracking_client` as above.
