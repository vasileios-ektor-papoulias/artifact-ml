# Contributing Artifacts

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

The success of this project hinges on the availability of a rich corpus of validation artifacts.

Contributions are strongly encouraged and highly appreciated.

To contribute new artifacts to the `artifact-core` project:

1. Create your hyperparameters class (inheriting from `ArtifactHyperparams`) in `_hyperparams`, in the module that mirrors the module of your artifact (e.g. `artifact_core/table_comparison/_hyperparams/scores/my_custom_score.py` for `artifact_core/table_comparison/_artifacts/scores/my_custom_score.py`)
2. Add an artifact type that names your hyperparameters class to the appropriate catalog (e.g. to `TableComparisonScores` in `artifact_core/table_comparison/_types/scores.py`)
3. Add the default configuration values in the appropriate config file (e.g. in `artifact_core/table_comparison/_config/raw.json`)
4. Create and register your artifact class (inheriting from `Artifact` with the appropriate generics matching the engine of interest)
5. Export your hyperparameters class (e.g. in `artifact_core/table_comparison/hyperparams/__init__.py`)

A plot comes with an array of the same name and hyperparameters class, and a collection of plots with a collection of arrays. Users can then work with the numbers of a plot without working them out again:

- A calculator in `artifact_core/_libs` computes the array.
- The array artifact returns it.
- The plotter draws it and computes nothing of its own.

State the rows and columns in the docstring below the array type, e.g. in `artifact_core/table_comparison/_types/arrays.py`:

```python
class TableComparisonArrays(ArtifactCatalog):
    MEAN_ALIGNMENT = TableComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
    """One row for each continuous feature, in the order of the resource specification.

    Columns: mean in the real data, mean in the synthetic data.
    """
```

## Example: Contributing a New Score Artifact to the TableComparisonEngine

First, implement your artifact's hyperparameters in `artifact_core/table_comparison/_hyperparams/scores/my_custom_score.py`:

```python
from dataclasses import dataclass

from artifact_core._base.core.hyperparams import ArtifactHyperparams


@dataclass(frozen=True)
class MyCustomScoreHyperparams(ArtifactHyperparams):
    threshold: float
    use_weights: bool
```

Then add your score to the catalog in `artifact_core/table_comparison/_types/scores.py`, with an artifact type that holds your hyperparameters class:

```python
class TableComparisonScores(ArtifactCatalog):
    MEAN_JS_DISTANCE = TableComparisonScoreType(hyperparams_class=MeanJSDistanceScoreHyperparams)
    CORRELATION_DISTANCE = TableComparisonScoreType(
        hyperparams_class=CorrelationDistanceScoreHyperparams
    )
    # Add your score
    MY_CUSTOM_SCORE = TableComparisonScoreType(hyperparams_class=MyCustomScoreHyperparams)
```

The artifact type takes its name from the attribute, here `MY_CUSTOM_SCORE`.

The corresponding contribution to the configuration file (`artifact_core/table_comparison/_config/raw.json`) should then look like the following---note that configuration keys are the *names* of the artifact types:

```json
{
  "scores": {
    "MY_CUSTOM_SCORE": {
      "threshold": 0.5,
      "use_weights": true
    }
  }
}
```

Should your contribution not require any hyperparameters, simply use the following in the artifact type and as the generic parameter:

```python
from artifact_core.spi.artifact import NoArtifactHyperparams
```

In this case no hyperparams class needs to be created or exported and no configuration params need to be added to the config file.

The appropriate generics for table comparison scores are as follows:

```python
import pandas as pd

from artifact_core.spi.artifact import Artifact
from artifact_core.spi.resources import DatasetComparisonArtifactResources
from artifact_core.table_comparison.spi import TabularDataSpecProtocol

Artifact[
        DatasetComparisonArtifactResources[pd.DataFrame],
        TabularDataSpecProtocol,
        <HyperparamsT>,
        float
        ]
```
However, note that we've provided more refined abstractions than the general artifact base class.

You should work with these instead: they implement core logic tailored to the specific artifact group in question.

To illustrate: all table comparison scores should inherit the following base:

```python
from artifact_core.table_comparison.spi import TableComparisonScore

TableComparisonScore[<HyperparamsT>]
```

Next, implement and register your artifact (accessing the relevant hyperparameters and resource spec).

Note that the table comparison base classes already implement resource validation (`_validate`): you only need to implement `_compare_datasets`:

```python
import pandas as pd

from artifact_core.table_comparison.spi import (
    TableComparisonScore,
    TableComparisonScoreRegistry,
)
from artifact_core.table_comparison._hyperparams.scores.my_custom_score import MyCustomScoreHyperparams
from artifact_core.table_comparison._types.scores import TableComparisonScores


@TableComparisonScoreRegistry.register_artifact(
    artifact_type=TableComparisonScores.MY_CUSTOM_SCORE
    )
class MyCustomScore(
    TableComparisonScore[
        MyCustomScoreHyperparams
        ]
    ):
    def _compare_datasets(
        self,
        dataset_real: pd.DataFrame,
        dataset_synthetic: pd.DataFrame
        ) -> float:
        dataset_real = dataset_real[self._resource_spec.cts_features]
        dataset_synthetic = dataset_synthetic[self._resource_spec.cts_features]
        score = 1.0
        if score > self._hyperparams.threshold and self._hyperparams.use_weights:
            score = 2*score
        return score
```

Finally, export your hyperparameters class in `artifact_core/table_comparison/hyperparams/__init__.py`, so that users can pass your artifact's hyperparameters with a call:

```python
from artifact_core.table_comparison._hyperparams.scores.my_custom_score import MyCustomScoreHyperparams

__all__ = [
    # Add your hyperparameters class to the exported names
    "MyCustomScoreHyperparams",
]
```
