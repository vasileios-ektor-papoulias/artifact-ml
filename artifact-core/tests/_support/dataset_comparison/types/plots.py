from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Plot

from tests._support.dataset_comparison.resources import DummyDatasetComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyDatasetComparisonPlotType(
    ArtifactType[DummyDatasetComparisonArtifactResources, Plot, ArtifactHyperparamsT]
): ...


class DummyDatasetComparisonPlots(ArtifactCatalog):
    DUMMY_PLOT = DummyDatasetComparisonPlotType(hyperparams_class=NoArtifactHyperparams)
