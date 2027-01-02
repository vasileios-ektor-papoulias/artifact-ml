from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Plot

from tests._support.regression.resources import DummyRegressionArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyRegressionPlotType(
    ArtifactType[DummyRegressionArtifactResources, Plot, ArtifactHyperparamsT]
): ...


class DummyRegressionPlots(ArtifactCatalog):
    DUMMY_PLOT = DummyRegressionPlotType(hyperparams_class=NoArtifactHyperparams)
