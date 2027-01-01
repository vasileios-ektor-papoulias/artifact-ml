from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection

from tests._support.classification.resources import DummyClassificationArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyClassificationArrayCollectionType(
    ArtifactType[DummyClassificationArtifactResources, ArrayCollection, ArtifactHyperparamsT]
): ...


class DummyClassificationArrayCollections(ArtifactCatalog):
    DUMMY_ARRAY_COLLECTION = DummyClassificationArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
