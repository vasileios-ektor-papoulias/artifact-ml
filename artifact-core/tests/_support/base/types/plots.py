from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Plot

from tests._support.base.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyPlotType(ArtifactType[DummyArtifactResources, Plot, ArtifactHyperparamsT]): ...


class DummyPlots(ArtifactCatalog):
    DUMMY_PLOT = DummyPlotType(hyperparams_class=NoArtifactHyperparams)
