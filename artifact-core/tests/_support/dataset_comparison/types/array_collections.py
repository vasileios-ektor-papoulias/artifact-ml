from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection

from tests._support.dataset_comparison.resources import DummyDatasetComparisonArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyDatasetComparisonArrayCollectionType(
    ArtifactType[DummyDatasetComparisonArtifactResources, ArrayCollection, ArtifactHyperparamsT]
): ...


class DummyDatasetComparisonArrayCollections(ArtifactCatalog):
    DUMMY_ARRAY_COLLECTION = DummyDatasetComparisonArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
