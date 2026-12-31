from dataclasses import dataclass

from artifact_core._domains.classification.engine import ClassificationEngine
from artifact_core._domains.dataset_comparison.engine import DatasetComparisonEngine
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._engine.base import BinaryClassificationEngineBase
from artifact_core.spi.artifact import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core.spi.orchestration import (
    ArtifactEngine,
    ArtifactKey,
    ArtifactRegistry,
    ArtifactType,
)
from artifact_core.spi.resources import ArtifactResources
from artifact_core.typing import Score


@dataclass(frozen=True)
class MeanHyperparams(ArtifactHyperparams):
    trim: float


@dataclass(frozen=True)
class ExtendedMeanHyperparams(MeanHyperparams):
    comment: str


@dataclass(frozen=True)
class SpreadHyperparams(ArtifactHyperparams):
    block: int


class ToolkitScoreType(ArtifactType):
    MEAN = ArtifactKey(hyperparams_class=MeanHyperparams)
    SPREAD = ArtifactKey(hyperparams_class=SpreadHyperparams)
    COUNT = ArtifactKey(hyperparams_class=NoArtifactHyperparams)


class StringValuedToolkitScoreType(ArtifactType):
    MEAN = "mean"


class ToolkitArrayType(ArtifactType):
    MEAN = ArtifactKey(hyperparams_class=MeanHyperparams)


class ToolkitPlotType(ArtifactType):
    MEAN = ArtifactKey(hyperparams_class=MeanHyperparams)


class ToolkitScoreCollectionType(ArtifactType):
    MEAN = ArtifactKey(hyperparams_class=MeanHyperparams)


class ToolkitArrayCollectionType(ArtifactType):
    MEAN = ArtifactKey(hyperparams_class=MeanHyperparams)


class ToolkitPlotCollectionType(ArtifactType):
    MEAN = ArtifactKey(hyperparams_class=MeanHyperparams)


@dataclass(frozen=True)
class ToolkitResources(ArtifactResources):
    values: tuple[float, ...]


@dataclass(frozen=True)
class ToolkitSpec:
    unit: str


ToolkitEngine = ArtifactEngine[
    ToolkitResources,
    ToolkitSpec,
    ToolkitScoreType,
    ToolkitArrayType,
    ToolkitPlotType,
    ToolkitScoreCollectionType,
    ToolkitArrayCollectionType,
    ToolkitPlotCollectionType,
]

StringValuedToolkitEngine = ArtifactEngine[
    ToolkitResources,
    ToolkitSpec,
    StringValuedToolkitScoreType,
    ToolkitArrayType,
    ToolkitPlotType,
    ToolkitScoreCollectionType,
    ToolkitArrayCollectionType,
    ToolkitPlotCollectionType,
]

ToolkitDatasetComparisonEngine = DatasetComparisonEngine[
    ToolkitResources,
    ToolkitSpec,
    ToolkitScoreType,
    ToolkitArrayType,
    ToolkitPlotType,
    ToolkitScoreCollectionType,
    ToolkitArrayCollectionType,
    ToolkitPlotCollectionType,
]

ToolkitClassificationEngine = ClassificationEngine[
    BinaryClassStore,
    BinaryClassificationResults,
    BinaryClassSpecProtocol,
    ToolkitScoreType,
    ToolkitArrayType,
    ToolkitPlotType,
    ToolkitScoreCollectionType,
    ToolkitArrayCollectionType,
    ToolkitPlotCollectionType,
]

ToolkitBinaryClassificationEngine = BinaryClassificationEngineBase[
    ToolkitScoreType,
    ToolkitArrayType,
    ToolkitPlotType,
    ToolkitScoreCollectionType,
    ToolkitArrayCollectionType,
    ToolkitPlotCollectionType,
]


class ToolkitScoreRegistry(
    ArtifactRegistry[ToolkitResources, ToolkitSpec, ToolkitScoreType, Score]
): ...
