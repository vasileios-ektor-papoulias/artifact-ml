from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Array

from tests._support.regression.resources import DummyRegressionArtifactResources

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class DummyRegressionArrayType(
    ArtifactType[DummyRegressionArtifactResources, Array, ArtifactHyperparamsT]
): ...


class DummyRegressionArrays(ArtifactCatalog):
    DUMMY_ARRAY = DummyRegressionArrayType(hyperparams_class=NoArtifactHyperparams)
