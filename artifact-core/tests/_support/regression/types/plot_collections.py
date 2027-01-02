from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import PlotCollection

from tests._support.regression.resources import DummyRegressionArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyRegressionPlotCollectionType(
    ArtifactType[DummyRegressionArtifactResources, PlotCollection, ArtifactHyperparamsT]
): ...


class DummyRegressionPlotCollections(ArtifactCatalog):
    DUMMY_PLOT_COLLECTION = DummyRegressionPlotCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
