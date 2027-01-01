from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Array

from tests._support.dataset_comparison.resources import DummyDatasetComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyDatasetComparisonArrayType(
    ArtifactType[DummyDatasetComparisonArtifactResources, Array, ArtifactHyperparamsT]
): ...


class DummyDatasetComparisonArrays(ArtifactCatalog):
    DUMMY_ARRAY = DummyDatasetComparisonArrayType(hyperparams_class=NoArtifactHyperparams)
