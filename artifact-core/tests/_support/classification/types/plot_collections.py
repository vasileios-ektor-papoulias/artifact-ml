from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import PlotCollection

from tests._support.classification.resources import DummyClassificationArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyClassificationPlotCollectionType(
    ArtifactType[DummyClassificationArtifactResources, PlotCollection, ArtifactHyperparamsT]
): ...


class DummyClassificationPlotCollections(ArtifactCatalog):
    DUMMY_PLOT_COLLECTION = DummyClassificationPlotCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
