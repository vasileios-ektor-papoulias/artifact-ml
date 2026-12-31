from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.binary_classification._hyperparams.array_collections import (
    ConfusionMatrixCollectionHyperparams,
)


class BinaryClassificationArrayCollectionType(ArtifactType):
    CONFUSION_MATRICES = ArtifactKey(hyperparams_class=ConfusionMatrixCollectionHyperparams)
