from typing import TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog, ArtifactType
from artifact_core.typing import Plot

from tests._support.dummy.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyPlotType(ArtifactType[DummyArtifactResources, Plot, ArtifactHyperparamsT]): ...


class DummyPlots(ArtifactCatalog):
    FIRST_PLOT = DummyPlotType(hyperparams_class=NoArtifactHyperparams)
    SECOND_PLOT = DummyPlotType(hyperparams_class=NoArtifactHyperparams)
