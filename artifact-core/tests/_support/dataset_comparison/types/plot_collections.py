from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import PlotCollection

from tests._support.dataset_comparison.resources import DummyDatasetComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyDatasetComparisonPlotCollectionType(
    ArtifactType[DummyDatasetComparisonArtifactResources, PlotCollection, ArtifactHyperparamsT]
): ...


class DummyDatasetComparisonPlotCollections(ArtifactCatalog):
    DUMMY_PLOT_COLLECTION = DummyDatasetComparisonPlotCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
