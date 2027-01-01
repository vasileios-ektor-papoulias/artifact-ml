from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection

from tests._support.base.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyArrayCollectionType(
    ArtifactType[DummyArtifactResources, ArrayCollection, ArtifactHyperparamsT]
): ...


class DummyArrayCollections(ArtifactCatalog):
    DUMMY_ARRAY_COLLECTION = DummyArrayCollectionType(hyperparams_class=NoArtifactHyperparams)
