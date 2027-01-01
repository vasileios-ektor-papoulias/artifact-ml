import math

import pytest
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS, NoArtifactHyperparams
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
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources


@pytest.mark.unit
@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (AccuracyScore, 4 / 5),
        (BalancedAccuracyScore, (2 / 3 + 1) / 2),
        (PrecisionScore, 1.0),
        (NPVScore, 2 / 3),
        (RecallScore, 2 / 3),
        (TNRScore, 1.0),
        (FPRScore, 0.0),
        (FNRScore, 1 / 3),
        (F1ScoreScore, 4 / 5),
        (MCCScore, 2 / 3),
        (GroundTruthProbMean, 0.76),
        (GroundTruthProbSTD, math.sqrt(0.043)),
        (GroundTruthProbVariance, 0.043),
        (GroundTruthProbMedian, 0.8),
        (GroundTruthProbFirstQuartile, 0.8),
        (GroundTruthProbThirdQuartile, 0.9),
        (GroundTruthProbMin, 0.4),
        (GroundTruthProbMax, 0.9),
        (ROCAUCScore, 1.0),
        (PRAUCScore, 1.0),
    ],
)
def test_compute(
    resource_spec: BinaryClassSpecProtocol,
    resources: BinaryClassificationArtifactResources,
    artifact_class: type[BinaryClassificationScore[NoArtifactHyperparams]],
    expected: float,
):
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS)
    result = artifact.compute(resources=resources)
    assert result == pytest.approx(expected)
