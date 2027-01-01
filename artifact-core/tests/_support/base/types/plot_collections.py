from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import PlotCollection

from tests._support.base.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyPlotCollectionType(
    ArtifactType[DummyArtifactResources, PlotCollection, ArtifactHyperparamsT]
): ...


class DummyPlotCollections(ArtifactCatalog):
    DUMMY_PLOT_COLLECTION = DummyPlotCollectionType(hyperparams_class=NoArtifactHyperparams)
