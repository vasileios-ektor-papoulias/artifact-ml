from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Plot

from tests._support.classification.resources import DummyClassificationArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyClassificationPlotType(
    ArtifactType[DummyClassificationArtifactResources, Plot, ArtifactHyperparamsT]
): ...


class DummyClassificationPlots(ArtifactCatalog):
    DUMMY_PLOT = DummyClassificationPlotType(hyperparams_class=NoArtifactHyperparams)
