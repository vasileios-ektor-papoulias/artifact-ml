# Development Guide

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

We demonstrate the steps required to create a complete validation toolkit from scratch:

## 1. Create a Resource Specification

The resource specification defines the structural properties of your validation resources:

```python
from dataclasses import dataclass

from artifact_core.spi.resources import ResourceSpecProtocol

@dataclass
class CustomResourceSpec(ResourceSpecProtocol):
    validation_resource_structural_property: float
```

## 2. Define Resources

Resources are the data objects that artifacts will operate on:

```python
from dataclasses import dataclass

import numpy as np

from artifact_core.spi.resources import ArtifactResources

@dataclass(frozen=True)
class CustomResources(ArtifactResources):
    resource_attribute: np.ndarray
```

## 3. Define Artifact Types

Next, define the hyperparameters of your artifacts, and name the artifacts that your engine will support:

```python
from dataclasses import dataclass
from typing import TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog, ArtifactType

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)

@dataclass(frozen=True)
class ScaledMeanHyperparams(ArtifactHyperparams):
    scale: float

class CustomScoreType(ArtifactType[CustomResources, float, ArtifactHyperparamsT]): ...

class CustomScores(ArtifactCatalog):
    SCALED_MEAN = CustomScoreType(hyperparams_class=ScaledMeanHyperparams)
    MAXIMUM = CustomScoreType(hyperparams_class=NoArtifactHyperparams)

# Similar types and catalogs for other kinds of artifacts...
```

- `CustomScoreType` ties the scores of your toolkit to their resources and to their result type. Type checkers then refuse a plot, or an artifact of another toolkit, where a score is expected.
- `CustomScores` is the catalog of these scores. Each artifact type holds the hyperparameters class of its artifact, and takes its name from the attribute, e.g. `SCALED_MEAN`.
- For an artifact without hyperparameters, use `NoArtifactHyperparams`.

An artifact type belongs to one catalog, and a name is used once in a catalog and the catalogs that it inherits from. Anything else raises a `ValueError` when the class is defined.

## 4. Create Registries

Registries manage the organization and retrieval of artifacts.

Each registry is generic over the resources, the resource specification, and the result type---i.e. `ArtifactRegistry[ArtifactResources, ResourceSpecProtocol, Result]`.

Registries read artifact configurations (keyed by the *name* of the artifact type) from configuration files:

```python
import json
import os
from collections.abc import Mapping
from typing import Any

from artifact_core.spi.orchestration import ArtifactRegistry

# Helper function to load configurations
def load_config_section(config_path: str, section: str) -> dict[str, dict[str, Any]]:
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
            return config.get(section, {})
    return {}

# Path to configuration file
CONFIG_PATH = 'path/to/custom_engine/config/raw.json'

# Create artifact registries
class CustomScoreRegistry(ArtifactRegistry[CustomResources, CustomResourceSpec, float]):
    @classmethod
    def _get_artifact_configurations(cls) -> Mapping[str, Mapping[str, Any]]:
        return load_config_section(
            config_path=CONFIG_PATH,
            section='scores'
            )

# Similar registries for other artifact types...
```

The configuration file provides the hyperparameters of each artifact:

```json
{
  "scores": {
    "SCALED_MEAN": {
      "scale": 1.0
    }
  }
}
```

## 5. Implement Artifacts

Create concrete artifact implementations.

Artifacts are generic over the resources, the resource specification, the hyperparameters, and the result type---i.e. `Artifact[ArtifactResources, ResourceSpecProtocol, ArtifactHyperparams, Result]`:

```python
from artifact_core.spi.artifact import Artifact

@CustomScoreRegistry.register_artifact(artifact_type=CustomScores.SCALED_MEAN)
class ScaledMean(Artifact[CustomResources, CustomResourceSpec, ScaledMeanHyperparams, float]):
    def _validate(self, resources: CustomResources) -> CustomResources:
        if not hasattr(resources, "resource_attribute"):
            raise ValueError("Resources must contain resource_attribute")
        return resources
        
    def _compute(self, resources: CustomResources) -> float:
        return self._hyperparams.scale * resources.resource_attribute.mean()
```

## 6. Deploy Artifacts through an Artifact Engine

Finally, create the engine that orchestrates the computation of artifacts:

```python
import numpy as np

from artifact_core.spi.orchestration import ArtifactEngine

class CustomArtifactEngine(ArtifactEngine[CustomResources, CustomResourceSpec]):
    @classmethod
    def _get_score_registry(cls) -> type[CustomScoreRegistry]:
        return CustomScoreRegistry

    # Similar methods for other registries...

    # Custom methods for your specific use case
    def produce_custom_score(
        self,
        score_type: ArtifactType[CustomResources, float, ArtifactHyperparamsT],
        resource_attribute: np.ndarray,
        *,
        hyperparams: ArtifactHyperparamsT | None = None,
    ) -> float:
        resources = CustomResources(resource_attribute=resource_attribute)
        return self.produce_score(
            score_type=score_type, resources=resources, hyperparams=hyperparams
        )
```

Engines are instantiated via the `build()` classmethod, which wires in the appropriate registries automatically:

```python
spec = CustomResourceSpec(validation_resource_structural_property=1.0)

engine = CustomArtifactEngine.build(resource_spec=spec)
```

### Hyperparameters for a Single Call

The engine's `produce_*` methods accept an optional `hyperparams` argument:

```python
resources = CustomResources(resource_attribute=np.array([1.0, 2.0, 3.0]))

score = engine.produce_score(
    score_type=CustomScores.SCALED_MEAN,
    resources=resources,
    hyperparams=ScaledMeanHyperparams(scale=2.0),
)
```

- If provided, the hyperparameters are used for this call, and the configuration is not read.
- If left out, they are read from the configuration of the registry.

Hyperparameters of another artifact raise a `TypeError`. Type checkers, Pylance among them, report the mismatch in your editor.
