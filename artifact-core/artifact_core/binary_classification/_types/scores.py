from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Score
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class BinaryClassificationScoreType(
    ArtifactType[BinaryClassificationArtifactResourcesBase, Score, ArtifactHyperparamsT]
): ...


class BinaryClassificationScores(ArtifactCatalog):
    ACCURACY = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    BALANCED_ACCURACY = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    PRECISION = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    NPV = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    RECALL = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    TNR = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    FPR = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    FNR = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    F1 = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    MCC = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    ROC_AUC = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    PR_AUC = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_MEAN = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_STD = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_VARIANCE = BinaryClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_MEDIAN = BinaryClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_FIRST_QUARTILE = BinaryClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_THIRD_QUARTILE = BinaryClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_MIN = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    GROUND_TRUTH_PROB_MAX = BinaryClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
