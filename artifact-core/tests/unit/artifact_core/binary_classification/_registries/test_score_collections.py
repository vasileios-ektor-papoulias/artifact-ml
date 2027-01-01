from typing import Any

import pytest
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationScoreCollection
from artifact_core.binary_classification._artifacts.score_collections.confusion import (
    NormalizedConfusionCounts,
)
from artifact_core.binary_classification._artifacts.score_collections.ground_truth_prob import (
    GroundTruthProbStats,
)
from artifact_core.binary_classification._artifacts.score_collections.prediction_metrics import (
    BinaryPredictionScores,
)
from artifact_core.binary_classification._artifacts.score_collections.score_stats_by_split import (
    ScoreFirstQuartiles,
    ScoreMaxima,
    ScoreMeans,
    ScoreMedians,
    ScoreMinima,
    ScoreStds,
    ScoreThirdQuartiles,
    ScoreVariances,
)
from artifact_core.binary_classification._artifacts.score_collections.score_stats_by_stat import (
    NegativeClassScoreStats,
    PositiveClassScoreStats,
    ScoreStats,
)
from artifact_core.binary_classification._artifacts.score_collections.threshold_variation import (
    ThresholdVariationScores,
)
from artifact_core.binary_classification._registries.score_collections import (
    BinaryClassificationScoreCollectionRegistry,
)
from artifact_core.binary_classification._types.score_collections import (
    BinaryClassificationScoreCollections,
    BinaryClassificationScoreCollectionType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (
            BinaryClassificationScoreCollections.NORMALIZED_CONFUSION_COUNTS,
            NormalizedConfusionCounts,
        ),
        (
            BinaryClassificationScoreCollections.BINARY_PREDICTION_SCORES,
            BinaryPredictionScores,
        ),
        (
            BinaryClassificationScoreCollections.THRESHOLD_VARIATION_SCORES,
            ThresholdVariationScores,
        ),
        (BinaryClassificationScoreCollections.SCORE_STATS, ScoreStats),
        (
            BinaryClassificationScoreCollections.POSITIVE_CLASS_SCORE_STATS,
            PositiveClassScoreStats,
        ),
        (
            BinaryClassificationScoreCollections.NEGATIVE_CLASS_SCORE_STATS,
            NegativeClassScoreStats,
        ),
        (BinaryClassificationScoreCollections.SCORE_MEANS, ScoreMeans),
        (BinaryClassificationScoreCollections.SCORE_STDS, ScoreStds),
        (BinaryClassificationScoreCollections.SCORE_VARIANCES, ScoreVariances),
        (BinaryClassificationScoreCollections.SCORE_MEDIANS, ScoreMedians),
        (BinaryClassificationScoreCollections.SCORE_FIRST_QUARTILES, ScoreFirstQuartiles),
        (BinaryClassificationScoreCollections.SCORE_THIRD_QUARTILES, ScoreThirdQuartiles),
        (BinaryClassificationScoreCollections.SCORE_MINIMA, ScoreMinima),
        (BinaryClassificationScoreCollections.SCORE_MAXIMA, ScoreMaxima),
        (BinaryClassificationScoreCollections.GROUND_TRUTH_PROB_STATS, GroundTruthProbStats),
    ],
)
def test_get(
    resource_spec: BinaryClassSpecProtocol,
    artifact_type: BinaryClassificationScoreCollectionType[Any],
    artifact_class: type[BinaryClassificationScoreCollection],
) -> None:
    artifact = BinaryClassificationScoreCollectionRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
