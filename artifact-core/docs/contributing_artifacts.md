# Contributing Artifacts

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

The success of this project hinges on the availability of a rich corpus of validation artifacts.

Contributions are strongly encouraged and highly appreciated.

To contribute new artifacts to the `artifact-core` project:

1. Create your hyperparameters class (inheriting from `ArtifactHyperparams`) in the module of its modality (e.g. `artifact_core/table_comparison/_hyperparams/scores.py`)
2. Add a member to the appropriate existing Enum, with a key that names your hyperparameters class (e.g. in `artifact_core/table_comparison/_types/scores.py`)
3. Add the default configuration values in the appropriate config file (e.g. in `artifact_core/table_comparison/_config/raw.json`)
4. Create and register your artifact class (inheriting from `Artifact` with the appropriate generics matching the engine of interest)
5. Export your hyperparameters class (e.g. in `artifact_core/table_comparison/hyperparams/__init__.py`)

## Example: Contributing a New Score Artifact to the TableComparisonEngine

First, implement your artifact's hyperparameters in `artifact_core/table_comparison/_hyperparams/scores.py`:

```python
from dataclasses import dataclass

from artifact_core._base.core.hyperparams import ArtifactHyperparams


@dataclass(frozen=True)
class MyCustomScoreHyperparams(ArtifactHyperparams):
    threshold: float
    use_weights: bool
```

Then add your score type to the existing enum in `artifact_core/table_comparison/_types/scores.py`. Its value is an `ArtifactKey` that names your hyperparameters class:

```python
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.table_comparison._hyperparams.scores import (
    CorrelationDistanceScoreHyperparams,
    MeanJSDistanceScoreHyperparams,
    MyCustomScoreHyperparams,
)


class TableComparisonScoreType(ArtifactType):
    MEAN_JS_DISTANCE = ArtifactKey(hyperparams_class=MeanJSDistanceScoreHyperparams)
    CORRELATION_DISTANCE = ArtifactKey(hyperparams_class=CorrelationDistanceScoreHyperparams)
    # Add your score type
    MY_CUSTOM_SCORE = ArtifactKey(hyperparams_class=MyCustomScoreHyperparams)
```

The corresponding contribution to the configuration file (`artifact_core/table_comparison/_config/raw.json`) should then look like the following---note that configuration keys are the enum member *names*:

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

Should your contribution not require any hyperparameters, simply use the following in the key and as the generic parameter:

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
from artifact_core.table_comparison._hyperparams.scores import MyCustomScoreHyperparams
from artifact_core.table_comparison._types.scores import TableComparisonScoreType


@TableComparisonScoreRegistry.register_artifact(
    artifact_type=TableComparisonScoreType.MY_CUSTOM_SCORE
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
from artifact_core.table_comparison._hyperparams.scores import MyCustomScoreHyperparams

__all__ = [
    # Add your hyperparameters class to the exported names
    "MyCustomScoreHyperparams",
]
```
