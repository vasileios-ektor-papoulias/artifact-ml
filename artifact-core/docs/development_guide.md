# Development Guide

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

We demonstrate the steps required to create a complete validation toolkit from scratch:

## 1. Define Artifact Types

First, you define the hyperparameters of your artifacts, and an enumeration for each type of artifact your engine will support:

```python
from dataclasses import dataclass

from artifact_core.spi.artifact import ArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactKey, ArtifactType

@dataclass(frozen=True)
class CustomScoreHyperparams(ArtifactHyperparams):
    scale: float

class CustomScoreType(ArtifactType):
    CUSTOM_SCORE = ArtifactKey(hyperparams_class=CustomScoreHyperparams)
    
class CustomArrayType(ArtifactType):
    pass
    
class CustomPlotType(ArtifactType):
    pass
    
class CustomScoreCollectionType(ArtifactType):
    pass
    
class CustomArrayCollectionType(ArtifactType):
    pass
    
class CustomPlotCollectionType(ArtifactType):
    pass
```

These enumerations serve as identifiers for the different artifacts that can be computed by your engine.

Each member holds an `ArtifactKey`, which names the hyperparameters class of the artifact. For an artifact without hyperparameters, use `NoArtifactHyperparams`:

```python
from artifact_core.spi.artifact import NoArtifactHyperparams

ArtifactKey(hyperparams_class=NoArtifactHyperparams)
```

A member may hold a plain string instead. The hyperparameters class of its artifact is then registered separately, with the `register_artifact_hyperparams` decorator of the registry.

## 2. Create a Resource Specification

The resource specification defines the structural properties of your validation resources:

```python
from dataclasses import dataclass

from artifact_core.spi.resources import ResourceSpecProtocol

@dataclass
class CustomResourceSpec(ResourceSpecProtocol):
    validation_resource_structural_property: float
```

## 3. Define Resources

Resources are the data objects that artifacts will operate on:

```python
from dataclasses import dataclass

import numpy as np

from artifact_core.spi.resources import ArtifactResources

@dataclass(frozen=True)
class CustomResources(ArtifactResources):
    resource_attribute: np.ndarray
```

## 4. Create Registries

Registries manage the organization and retrieval of artifacts.

Each registry is generic over the resources, the resource specification, the artifact type enum, and the result type---i.e. `ArtifactRegistry[ArtifactResources, ResourceSpecProtocol, ArtifactType, Result]`.

Registries read artifact configurations (keyed by enum member *name*) from configuration files:

```python
import json
import os
from typing import Any, Dict, Mapping

from artifact_core.spi.orchestration import ArtifactRegistry

# Helper function to load configurations
def load_config_section(config_path: str, section: str) -> Dict[str, Dict[str, Any]]:
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
            return config.get(section, {})
    return {}

# Path to configuration file
CONFIG_PATH = 'path/to/custom_engine/config/raw.json'

# Create artifact registries
class CustomScoreRegistry(ArtifactRegistry[CustomResources, CustomResourceSpec, CustomScoreType, float]):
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
    "CUSTOM_SCORE": {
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

@CustomScoreRegistry.register_artifact(artifact_type=CustomScoreType.CUSTOM_SCORE)
class CustomScore(Artifact[CustomResources, CustomResourceSpec, CustomScoreHyperparams, float]):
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
from typing import Type

import numpy as np

from artifact_core.spi.orchestration import ArtifactEngine

class CustomArtifactEngine(ArtifactEngine[
    CustomResources,
    CustomResourceSpec,
    CustomScoreType,
    CustomArrayType,
    CustomPlotType,
    CustomScoreCollectionType,
    CustomArrayCollectionType,
    CustomPlotCollectionType
]):
    @classmethod
    def _get_score_registry(cls) -> Type[CustomScoreRegistry]:
        return CustomScoreRegistry
        
    # Similar methods for other registries...
        
    # Custom methods for your specific use case
    def produce_custom_score(
        self, 
        score_type: CustomScoreType, 
        resource_attribute: np.ndarray
    ) -> float:
        resources = CustomResources(resource_attribute=resource_attribute)
        return self.produce_score(score_type=score_type, resources=resources)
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
    score_type=CustomScoreType.CUSTOM_SCORE,
    resources=resources,
    hyperparams=CustomScoreHyperparams(scale=2.0),
)
```

- If provided, the hyperparameters are used for this call, and the configuration is not read.
- If left out, they are read from the configuration of the registry.

Hyperparameters of another artifact raise a `TypeError`. For members that hold an `ArtifactKey`, mypy reports the mismatch as well.
