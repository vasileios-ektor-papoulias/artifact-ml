from typing import Any

import pytest
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationScore
from artifact_core.binary_classification._artifacts.scores.ground_truth_prob import (
    GroundTruthProbFirstQuartile,
    GroundTruthProbMax,
    GroundTruthProbMean,
    GroundTruthProbMedian,
    GroundTruthProbMin,
    GroundTruthProbSTD,
    GroundTruthProbThirdQuartile,
    GroundTruthProbVariance,
)
from artifact_core.binary_classification._artifacts.scores.prediction_metrics import (
    AccuracyScore,
    BalancedAccuracyScore,
    F1ScoreScore,
    FNRScore,
    FPRScore,
    MCCScore,
    NPVScore,
    PrecisionScore,
    RecallScore,
    TNRScore,
)
from artifact_core.binary_classification._artifacts.scores.threshold_variation import (
    PRAUCScore,
    ROCAUCScore,
)
from artifact_core.binary_classification._registries.scores import BinaryClassificationScoreRegistry
from artifact_core.binary_classification._types.scores import (
    BinaryClassificationScores,
    BinaryClassificationScoreType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (BinaryClassificationScores.ACCURACY, AccuracyScore),
        (BinaryClassificationScores.BALANCED_ACCURACY, BalancedAccuracyScore),
        (BinaryClassificationScores.PRECISION, PrecisionScore),
        (BinaryClassificationScores.NPV, NPVScore),
        (BinaryClassificationScores.RECALL, RecallScore),
        (BinaryClassificationScores.TNR, TNRScore),
        (BinaryClassificationScores.FPR, FPRScore),
        (BinaryClassificationScores.FNR, FNRScore),
        (BinaryClassificationScores.F1, F1ScoreScore),
        (BinaryClassificationScores.MCC, MCCScore),
        (BinaryClassificationScores.ROC_AUC, ROCAUCScore),
        (BinaryClassificationScores.PR_AUC, PRAUCScore),
        (BinaryClassificationScores.GROUND_TRUTH_PROB_MEAN, GroundTruthProbMean),
        (BinaryClassificationScores.GROUND_TRUTH_PROB_STD, GroundTruthProbSTD),
        (BinaryClassificationScores.GROUND_TRUTH_PROB_VARIANCE, GroundTruthProbVariance),
        (BinaryClassificationScores.GROUND_TRUTH_PROB_MEDIAN, GroundTruthProbMedian),
        (
            BinaryClassificationScores.GROUND_TRUTH_PROB_FIRST_QUARTILE,
            GroundTruthProbFirstQuartile,
        ),
        (
            BinaryClassificationScores.GROUND_TRUTH_PROB_THIRD_QUARTILE,
            GroundTruthProbThirdQuartile,
        ),
        (BinaryClassificationScores.GROUND_TRUTH_PROB_MIN, GroundTruthProbMin),
        (BinaryClassificationScores.GROUND_TRUTH_PROB_MAX, GroundTruthProbMax),
    ],
)
def test_get(
    resource_spec: BinaryClassSpecProtocol,
    artifact_type: BinaryClassificationScoreType[Any],
    artifact_class: type[BinaryClassificationScore],
) -> None:
    artifact = BinaryClassificationScoreRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
