from typing import TypeVar

from artifact_core.spi.artifact import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core.spi.orchestration import ArtifactCatalog, ArtifactType
from artifact_core.typing import Array

from tests._support.dummy.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyArrayType(ArtifactType[DummyArtifactResources, Array, ArtifactHyperparamsT]): ...


class DummyArrays(ArtifactCatalog):
    FIRST_ARRAY = DummyArrayType(hyperparams_class=NoArtifactHyperparams)
    SECOND_ARRAY = DummyArrayType(hyperparams_class=NoArtifactHyperparams)
