from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Array
from artifact_core.binary_classification._hyperparams.arrays import ConfusionMatrixHyperparams
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class BinaryClassificationArrayType(
    ArtifactType[BinaryClassificationArtifactResourcesBase, Array, ArtifactHyperparamsT]
): ...


class BinaryClassificationArrays(ArtifactCatalog):
    CONFUSION_MATRIX = BinaryClassificationArrayType(hyperparams_class=ConfusionMatrixHyperparams)
