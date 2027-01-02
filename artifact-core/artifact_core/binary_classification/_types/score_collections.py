from typing import TypeVar

from artifact_core._base.core.hyperparams import ArtifactHyperparams
from artifact_core._base.primitives.artifact_type import ArtifactCatalog, ArtifactType
from artifact_core._base.typing.artifact_result import ScoreCollection
from artifact_core.binary_classification._hyperparams.score_collections.confusion import (
    NormalizedConfusionCountsHyperparams,
)
from artifact_core.binary_classification._hyperparams.score_collections.ground_truth_prob import (
    GroundTruthProbStatsHyperparams,
)
from artifact_core.binary_classification._hyperparams.score_collections.prediction_metrics import (
    BinaryPredictionScoresHyperparams,
)
from artifact_core.binary_classification._hyperparams.score_collections.score_stats_by_split import (  # noqa: E501
    ScoreStatsBySplitHyperparams,
)
from artifact_core.binary_classification._hyperparams.score_collections.score_stats_by_stat import (
    ScoreStatsByStatHyperparams,
)
from artifact_core.binary_classification._hyperparams.score_collections.threshold_variation import (
    ThresholdVariationScoresHyperparams,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResourcesBase

ArtifactHyperparamsT = TypeVar("ArtifactHyperparamsT", bound=ArtifactHyperparams)


class BinaryClassificationScoreCollectionType(
    ArtifactType[BinaryClassificationArtifactResourcesBase, ScoreCollection, ArtifactHyperparamsT]
): ...


class BinaryClassificationScoreCollections(ArtifactCatalog):
    NORMALIZED_CONFUSION_COUNTS = BinaryClassificationScoreCollectionType(
        hyperparams_class=NormalizedConfusionCountsHyperparams
    )
    BINARY_PREDICTION_SCORES = BinaryClassificationScoreCollectionType(
        hyperparams_class=BinaryPredictionScoresHyperparams
    )
    THRESHOLD_VARIATION_SCORES = BinaryClassificationScoreCollectionType(
        hyperparams_class=ThresholdVariationScoresHyperparams
    )
    SCORE_STATS = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsByStatHyperparams
    )
    POSITIVE_CLASS_SCORE_STATS = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsByStatHyperparams
    )
    NEGATIVE_CLASS_SCORE_STATS = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsByStatHyperparams
    )
    SCORE_MEANS = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsBySplitHyperparams
    )
    SCORE_STDS = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsBySplitHyperparams
    )
    SCORE_VARIANCES = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsBySplitHyperparams
    )
    SCORE_MEDIANS = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsBySplitHyperparams
    )
    SCORE_FIRST_QUARTILES = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsBySplitHyperparams
    )
    SCORE_THIRD_QUARTILES = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsBySplitHyperparams
    )
    SCORE_MINIMA = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsBySplitHyperparams
    )
    SCORE_MAXIMA = BinaryClassificationScoreCollectionType(
        hyperparams_class=ScoreStatsBySplitHyperparams
    )
    GROUND_TRUTH_PROB_STATS = BinaryClassificationScoreCollectionType(
        hyperparams_class=GroundTruthProbStatsHyperparams
    )
