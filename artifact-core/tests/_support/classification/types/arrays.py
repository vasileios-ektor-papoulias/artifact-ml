from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Array

from tests._support.classification.resources import DummyClassificationArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyClassificationArrayType(
    ArtifactType[DummyClassificationArtifactResources, Array, ArtifactHyperparamsT]
): ...


class DummyClassificationArrays(ArtifactCatalog):
    DUMMY_ARRAY = DummyClassificationArrayType(hyperparams_class=NoArtifactHyperparams)
