from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection

from tests._support.regression.resources import DummyRegressionArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyRegressionArrayCollectionType(
    ArtifactType[DummyRegressionArtifactResources, ArrayCollection, ArtifactHyperparamsT]
): ...


class DummyRegressionArrayCollections(ArtifactCatalog):
    DUMMY_ARRAY_COLLECTION = DummyRegressionArrayCollectionType(
        hyperparams_class=NoArtifactHyperparams
    )
