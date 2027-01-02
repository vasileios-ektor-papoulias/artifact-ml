from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams, NoArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import Score
from artifact_core.multiclass_classification._hyperparams.scores.prediction_metrics import (
    ClassAverageHyperparams,
)
from artifact_core.multiclass_classification._hyperparams.scores.probability_metrics import (
    TopKAccuracyHyperparams,
)
from artifact_core.multiclass_classification._resources import (
    MulticlassClassificationArtifactResourcesBase,
)

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class MulticlassClassificationScoreType(
    ArtifactType[MulticlassClassificationArtifactResourcesBase, Score, ArtifactHyperparamsT]
): ...


class MulticlassClassificationScores(ArtifactCatalog):
    ACCURACY = MulticlassClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    BALANCED_ACCURACY = MulticlassClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    TOP_K_ACCURACY = MulticlassClassificationScoreType(hyperparams_class=TopKAccuracyHyperparams)
    PRECISION = MulticlassClassificationScoreType(hyperparams_class=ClassAverageHyperparams)
    RECALL = MulticlassClassificationScoreType(hyperparams_class=ClassAverageHyperparams)
    F1 = MulticlassClassificationScoreType(hyperparams_class=ClassAverageHyperparams)
    MCC = MulticlassClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    COHEN_KAPPA = MulticlassClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    LOG_LOSS = MulticlassClassificationScoreType(hyperparams_class=NoArtifactHyperparams)
    ROC_AUC = MulticlassClassificationScoreType(hyperparams_class=ClassAverageHyperparams)
    PR_AUC = MulticlassClassificationScoreType(hyperparams_class=ClassAverageHyperparams)
    GROUND_TRUTH_PROB_MEAN = MulticlassClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_STD = MulticlassClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_VARIANCE = MulticlassClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_MEDIAN = MulticlassClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_FIRST_QUARTILE = MulticlassClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_THIRD_QUARTILE = MulticlassClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_MIN = MulticlassClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
    GROUND_TRUTH_PROB_MAX = MulticlassClassificationScoreType(
        hyperparams_class=NoArtifactHyperparams
    )
