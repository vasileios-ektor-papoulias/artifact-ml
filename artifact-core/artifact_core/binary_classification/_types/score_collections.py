from artifact_core._base.primitives.artifact_key import ArtifactKey
from artifact_core._base.primitives.artifact_type import ArtifactType
from artifact_core.binary_classification._hyperparams.score_collections import (
    BinaryPredictionScoresHyperparams,
    GroundTruthProbStatsHyperparams,
    NormalizedConfusionCountsHyperparams,
    ScoreStatsBySplitHyperparams,
    ScoreStatsByStatHyperparams,
    ThresholdVariationScoresHyperparams,
)


class BinaryClassificationScoreCollectionType(ArtifactType):
    NORMALIZED_CONFUSION_COUNTS = ArtifactKey(
        hyperparams_class=NormalizedConfusionCountsHyperparams
    )
    BINARY_PREDICTION_SCORES = ArtifactKey(hyperparams_class=BinaryPredictionScoresHyperparams)
    THRESHOLD_VARIATION_SCORES = ArtifactKey(hyperparams_class=ThresholdVariationScoresHyperparams)
    SCORE_STATS = ArtifactKey(hyperparams_class=ScoreStatsByStatHyperparams)
    POSITIVE_CLASS_SCORE_STATS = ArtifactKey(hyperparams_class=ScoreStatsByStatHyperparams)
    NEGATIVE_CLASS_SCORE_STATS = ArtifactKey(hyperparams_class=ScoreStatsByStatHyperparams)
    SCORE_MEANS = ArtifactKey(hyperparams_class=ScoreStatsBySplitHyperparams)
    SCORE_STDS = ArtifactKey(hyperparams_class=ScoreStatsBySplitHyperparams)
    SCORE_VARIANCES = ArtifactKey(hyperparams_class=ScoreStatsBySplitHyperparams)
    SCORE_MEDIANS = ArtifactKey(hyperparams_class=ScoreStatsBySplitHyperparams)
    SCORE_FIRST_QUARTILES = ArtifactKey(hyperparams_class=ScoreStatsBySplitHyperparams)
    SCORE_THIRD_QUARTILES = ArtifactKey(hyperparams_class=ScoreStatsBySplitHyperparams)
    SCORE_MINIMA = ArtifactKey(hyperparams_class=ScoreStatsBySplitHyperparams)
    SCORE_MAXIMA = ArtifactKey(hyperparams_class=ScoreStatsBySplitHyperparams)
    GROUND_TRUTH_PROB_STATS = ArtifactKey(hyperparams_class=GroundTruthProbStatsHyperparams)
