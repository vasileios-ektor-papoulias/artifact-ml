from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.binary_classification._hyperparams.arrays import ConfusionMatrixHyperparams


class BinaryClassificationArrayType(ArtifactType):
    CONFUSION_MATRIX = ArtifactKey(hyperparams_class=ConfusionMatrixHyperparams)
