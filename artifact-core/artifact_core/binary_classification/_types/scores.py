from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType


class BinaryClassificationScoreType(ArtifactType):
    ACCURACY = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    BALANCED_ACCURACY = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    PRECISION = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    NPV = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    RECALL = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    TNR = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    FPR = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    FNR = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    F1 = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    MCC = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    ROC_AUC = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    PR_AUC = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_MEAN = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_STD = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_VARIANCE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_MEDIAN = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_FIRST_QUARTILE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_THIRD_QUARTILE = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_MIN = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_MAX = ArtifactKey(hyperparams_class=NoArtifactHyperparams)
