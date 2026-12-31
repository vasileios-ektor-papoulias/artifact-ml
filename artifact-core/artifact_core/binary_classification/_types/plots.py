from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.binary_classification._hyperparams.plots import ConfusionMatrixPlotHyperparams


class BinaryClassificationPlotType(ArtifactType):
    CONFUSION_MATRIX_PLOT = ArtifactKey(hyperparams_class=ConfusionMatrixPlotHyperparams)
    ROC_CURVE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    PR_CURVE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    DET_CURVE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    RECALL_THRESHOLD_CURVE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    PRECISION_THRESHOLD_CURVE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    SCORE_PDF = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_PDF = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
