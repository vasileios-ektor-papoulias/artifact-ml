from dataclasses import dataclass
from typing import TypeVar

from artifact_core._domains.classification.engine import ClassificationEngine
from artifact_core._domains.classification.resources import ClassificationArtifactResources
from artifact_core._domains.dataset_comparison.artifact import DatasetComparisonArtifactResources
from artifact_core._domains.dataset_comparison.engine import DatasetComparisonEngine
from artifact_core._domains.regression.engine import GenericRegressionEngine
from artifact_core._domains.regression.resources import GenericRegressionArtifactResources
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore
from artifact_core._libs.resources.multiclass_classification.classification_results import (
    MulticlassClassificationResults,
)
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core.spi.artifact import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core.spi.orchestration import (
    ArtifactCatalog,
    ArtifactEngine,
    ArtifactRegistry,
    ArtifactType,
)
from artifact_core.spi.resources import ArtifactResources
from artifact_core.typing import Plot, Score

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


@dataclass(frozen=True)
class MeanHyperparams(ArtifactHyperparams):
    trim: float


@dataclass(frozen=True)
class ExtendedMeanHyperparams(MeanHyperparams):
    comment: str


@dataclass(frozen=True)
class SpreadHyperparams(ArtifactHyperparams):
    block: int


@dataclass(frozen=True)
class ToolkitResources(ArtifactResources):
    values: tuple[float, ...]


@dataclass(frozen=True)
class OtherToolkitResources(ArtifactResources):
    name: str


@dataclass(frozen=True)
class ToolkitSpec:
    unit: str


class ToolkitScoreType(ArtifactType[ToolkitResources, Score, ArtifactHyperparamsT]): ...


class ToolkitPlotType(ArtifactType[ToolkitResources, Plot, ArtifactHyperparamsT]): ...


class OtherToolkitScoreType(ArtifactType[OtherToolkitResources, Score, ArtifactHyperparamsT]): ...


class ToolkitScores(ArtifactCatalog):
    MEAN = ToolkitScoreType(hyperparams_class=MeanHyperparams)
    SPREAD = ToolkitScoreType(hyperparams_class=SpreadHyperparams)
    COUNT = ToolkitScoreType(hyperparams_class=NoArtifactHyperparams)


class ToolkitPlots(ArtifactCatalog):
    MEAN = ToolkitPlotType(hyperparams_class=MeanHyperparams)


class OtherToolkitScores(ArtifactCatalog):
    MEAN = OtherToolkitScoreType(hyperparams_class=MeanHyperparams)


ToolkitEngine = ArtifactEngine[ToolkitResources, ToolkitSpec]

ToolkitDatasetComparisonEngine = DatasetComparisonEngine[ToolkitResources, ToolkitSpec]
ToolkitDatasetComparisonResources = DatasetComparisonArtifactResources[ToolkitResources]

ToolkitClassificationEngine = ClassificationEngine[
    BinaryClassStore, BinaryClassificationResults, BinaryClassSpecProtocol
]
ToolkitClassificationResources = ClassificationArtifactResources[
    BinaryClassStore, BinaryClassificationResults
]
ToolkitMulticlassClassificationResources = ClassificationArtifactResources[
    MulticlassClassStore, MulticlassClassificationResults
]

ToolkitRegressionEngine = GenericRegressionEngine[TargetStore, TargetSpecProtocol]
ToolkitRegressionResources = GenericRegressionArtifactResources[TargetStore]


class ToolkitScoreRegistry(ArtifactRegistry[ToolkitResources, ToolkitSpec, Score]): ...
