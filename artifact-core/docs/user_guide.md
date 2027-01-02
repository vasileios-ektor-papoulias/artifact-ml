# User Guide

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

## Computing Validation Artifacts

Artifact engines provide a unified interface for computing validation artifacts in a given application domain.

Create an engine instance with your resource specification, then use the engine's methods to compute individual artifacts by specifying the artifact type and input data.

```python
import pandas as pd

from artifact_core.table_comparison import (
    TableComparisonEngine,
    TableComparisonPlots,
    TabularDataSpec
)

df_real = pd.read_csv("real_data.csv")

df_synthetic = pd.read_csv("synthetic_data.csv")

data_spec = TabularDataSpec.from_df(
    df=df_real, 
    cts_features=continuous_features, 
    cat_features=categorical_features
)

engine = TableComparisonEngine.build(resource_spec=data_spec)

pca_plot = engine.produce_dataset_comparison_plot(
    plot_type=TableComparisonPlots.PCA_JUXTAPOSITION,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
)

pca_plot
```

<p align="center">
  <img src="../assets/pca_comparison.png" width="1000" alt="PCA Projection Artifact">
</p>

## Configuring Artifact Hyperparameters

When using `artifact-core` as a package in your own project, you can override the default configuration of existing artifacts.

### Steps

1. Create a `.artifact-ml` directory in your project root.
2. Create a configuration file named after the domain toolkit of interest (e.g., `table_comparison.json`).
3. Specify your custom configuration in JSON format.
4. Your configuration override will be automatically detected and merged with the default one---with your settings taking precedence.

### Config File Structure

The configuration file follows the same structure as the default configuration:

```json
{
  "scores": {
    "ARTIFACT_NAME": {
      "param1": value1,
      "param2": value2
    }
  },
  "arrays": { ... },
  "plots": { ... },
  "score_collections": { ... },
  "array_collections": { ... },
  "plot_collections": { ... }
}
```

Only include the sections and parameters you want to override.

Your configuration will be merged with the default one automatically, with your settings taking precedence.

Names are checked. A section that does not exist raises an error when the toolkit is imported. An artifact that does not exist in its section raises an error when the first artifact of that section reads its hyperparameters from the configuration. So does a hyperparameter value that is not among the allowed ones. Each message lists the known names.

### Example
The following example illustrates how to override table comparison artifact configurations.

Create a file at `.artifact-ml/table_comparison.json` in your project root:

```json
{
  "scores": {
    "MEAN_JS_DISTANCE": {
      "n_bins_cts_histogram": 200,
      "categorical_only": true
    }
  },
  "plots": {
    "TSNE_JUXTAPOSITION": {
      "perplexity": 50,
      "learning_rate": 200,
      "max_iter": 2000
    }
  }
}
```

This will override the default settings for the `MEAN_JS_DISTANCE` score and the `TSNE_JUXTAPOSITION` plot, while keeping the default settings for all other artifacts.

### For a Single Call

Hyperparameters can also be passed with a call. Import the hyperparameters class of the artifact from the toolkit's `hyperparams` module:

```python
from artifact_core.table_comparison import TableComparisonScores
from artifact_core.table_comparison.hyperparams import MeanJSDistanceScoreHyperparams

js_distance = engine.produce_dataset_comparison_score(
    score_type=TableComparisonScores.MEAN_JS_DISTANCE,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
    hyperparams=MeanJSDistanceScoreHyperparams(
        n_bins_cts_histogram=50,
        categorical_only=False,
    ),
)
```

They apply to this call only. The configuration is not read for it, so provide all hyperparameters of the artifact.

Hyperparameters of another artifact raise a `TypeError`. Type checkers report the mismatch in your editor.

The toolkit pages list the hyperparameters of each artifact: [table comparison](domain_toolkits/table_comparison.md#hyperparameters), [binary classification](domain_toolkits/binary_classification.md#hyperparameters), [multiclass classification](domain_toolkits/multiclass_classification.md#hyperparameters), [regression](domain_toolkits/regression.md#hyperparameters).

## Implementing Custom Artifacts

`artifact-core` supports project-specific custom artifacts, enabling users to extend domain toolkits with specialized validation logic tailored to their unique requirements.

Custom artifacts integrate seamlessly with the existing framework infrastructure while providing complete flexibility.

### Creation

**1. Configure Custom Artifacts Directory**

Update the relevant domain toolkit configuration file (see the relevant section above) setting the `custom_artifacts_dir` key to point to your custom artifacts directory. Note that the required path is to be specified relative to the parent of the .artifact-ml folder hosting the relevant config file---typically your project root. The setup is clarified in the artifact-core demo.

```json
{
  "custom_artifacts_dir": "path/to/your/custom_artifacts",
  "scores": {
    "CUSTOM_SCORE": {
      "param1": value1,
      "param2": value2
    }
  }
}
```

**2. Implement Custom Artifact**

In a module of that directory, write a catalog that names your artifact, and the artifact itself:

- The catalog extends `ArtifactCatalog`. Each of its attributes is an artifact type of the toolkit, e.g. `TableComparisonScoreType`, and holds the hyperparameters class of the artifact.
- The artifact extends the base class of its modality (e.g. score, array, plot etc.) and is registered with the registry of that modality.

```python
import pandas as pd
from artifact_core.spi.artifact import NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog
from artifact_core.table_comparison import TableComparisonScoreType
from artifact_core.table_comparison.spi import TableComparisonScore, TableComparisonScoreRegistry

class CustomScores(ArtifactCatalog):
    CUSTOM_SCORE = TableComparisonScoreType(hyperparams_class=NoArtifactHyperparams)

@TableComparisonScoreRegistry.register_artifact(artifact_type=CustomScores.CUSTOM_SCORE)
class CustomScore(TableComparisonScore[NoArtifactHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> float:
        # Implement your custom validation logic
        custom_metric = compute_your_metric(dataset_real, dataset_synthetic)
        return custom_metric
```

If your custom artifact requires configuration parameters, create a corresponding hyperparameters class, name it in the artifact type, and write the desired values in the toolkit config file under the name of the artifact type:

```python
from dataclasses import dataclass

import pandas as pd
from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog
from artifact_core.table_comparison import TableComparisonScoreType
from artifact_core.table_comparison.spi import TableComparisonScore, TableComparisonScoreRegistry

@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    threshold: float
    use_weights: bool

class CustomScores(ArtifactCatalog):
    CUSTOM_SCORE = TableComparisonScoreType(hyperparams_class=CustomScoreHyperparams)

@TableComparisonScoreRegistry.register_artifact(artifact_type=CustomScores.CUSTOM_SCORE)
class CustomScore(TableComparisonScore[CustomScoreHyperparams]):
    def _compare_datasets(
        self, dataset_real: pd.DataFrame, dataset_synthetic: pd.DataFrame
    ) -> float:
        # Access hyperparameters via self._hyperparams.threshold, self._hyperparams.use_weights
        return computed_score
```

```json
{
  "scores": {
    "CUSTOM_SCORE": {
      "threshold": 0.5,
      "use_weights": true
    }
  }
}
```

### Usage

Import your catalog, and use your artifact exactly like a built-in one:

```python
from my_project.custom_artifacts.custom_score import CustomScoreHyperparams, CustomScores

custom_score = engine.produce_dataset_comparison_score(
    score_type=CustomScores.CUSTOM_SCORE,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
)
```

Start the import path with the folder that holds `.artifact-ml` (`my_project` above). `artifact-core` imports your custom artifacts by that path. Under another path Python loads the module a second time, and `artifact-core` warns that two artifact types share a name.

Hyperparameters for a single call are passed in the same way:

```python
custom_score = engine.produce_dataset_comparison_score(
    score_type=CustomScores.CUSTOM_SCORE,
    dataset_real=df_real,
    dataset_synthetic=df_synthetic,
    hyperparams=CustomScoreHyperparams(threshold=0.5, use_weights=True),
)
```

### Contribution

If you develop a custom artifact that could benefit the broader community, consider contributing it.

Custom artifacts that demonstrate broad applicability, statistical rigor, and clean implementation are excellent candidates for inclusion in the core framework.

For general contribution guidelines, please consult the following [page](https://artifact-ml.readthedocs.io/en/latest/Development/contributing).