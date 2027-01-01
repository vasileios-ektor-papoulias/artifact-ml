from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ArrayCollection
from artifact_core.binary_classification._hyperparams.array_collections import (
    ConfusionMatrixCollectionHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class BinaryClassificationArrayCollectionType(
    ArtifactType[BinaryClassificationArtifactResourcesBase, ArrayCollection, ArtifactHyperparamsT]
): ...


class BinaryClassificationArrayCollections(ArtifactCatalog):
    CONFUSION_MATRICES = BinaryClassificationArrayCollectionType(
        hyperparams_class=ConfusionMatrixCollectionHyperparams
    )
