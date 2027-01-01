from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import PlotCollection
from artifact_core.regression._resources import RegressionArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class RegressionPlotCollectionType(
    ArtifactType[RegressionArtifactResources, PlotCollection, ArtifactHyperparamsT]
): ...


class RegressionPlotCollections(ArtifactCatalog): ...
