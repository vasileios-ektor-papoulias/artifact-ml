from typing import TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog, ArtifactType
from artifact_core.typing import PlotCollection

from tests._support.dummy.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyPlotCollectionType(
    ArtifactType[DummyArtifactResources, PlotCollection, ArtifactHyperparamsT]
): ...


class DummyPlotCollections(ArtifactCatalog):
    FIRST_PLOT_COLLECTION = DummyPlotCollectionType(hyperparams_class=NoArtifactHyperparams)
    SECOND_PLOT_COLLECTION = DummyPlotCollectionType(hyperparams_class=NoArtifactHyperparams)
