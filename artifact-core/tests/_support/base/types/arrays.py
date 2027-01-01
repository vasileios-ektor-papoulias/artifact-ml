from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Array

from tests._support.base.resources import DummyArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyArrayType(ArtifactType[DummyArtifactResources, Array, ArtifactHyperparamsT]): ...


class DummyArrays(ArtifactCatalog):
    DUMMY_ARRAY = DummyArrayType(hyperparams_class=NoArtifactHyperparams)
