from typing import TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog, ArtifactType
from artifact_core.typing import ArrayCollection

from tests._support.dummy.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyArrayCollectionType(
    ArtifactType[DummyArtifactResources, ArrayCollection, ArtifactHyperparamsT]
): ...


class DummyArrayCollections(ArtifactCatalog):
    FIRST_ARRAY_COLLECTION = DummyArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
    SECOND_ARRAY_COLLECTION = DummyArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
