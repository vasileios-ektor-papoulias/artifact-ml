from typing import Any

import pytest
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationScore
from artifact_core.multiclass_classification._artifacts.scores.ground_truth_prob import (
    GroundTruthProbFirstQuartile,
    GroundTruthProbMax,
    GroundTruthProbMean,
    GroundTruthProbMedian,
    GroundTruthProbMin,
    GroundTruthProbSTD,
    GroundTruthProbThirdQuartile,
    GroundTruthProbVariance,
)
from artifact_core.multiclass_classification._artifacts.scores.one_vs_rest import (
    PRAUCScore,
    ROCAUCScore,
)
from artifact_core.multiclass_classification._artifacts.scores.prediction_metrics import (
    AccuracyScore,
    BalancedAccuracyScore,
    CohenKappaScore,
    F1Score,
    MCCScore,
    PrecisionScore,
    RecallScore,
)
from artifact_core.multiclass_classification._artifacts.scores.probability_metrics import (
    LogLossScore,
    TopKAccuracyScore,
)
from artifact_core.multiclass_classification._registries.scores import (
    MulticlassClassificationScoreRegistry,
)
from artifact_core.multiclass_classification._types.scores import (
    MulticlassClassificationScores,
    MulticlassClassificationScoreType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (MulticlassClassificationScores.ACCURACY, AccuracyScore),
        (MulticlassClassificationScores.BALANCED_ACCURACY, BalancedAccuracyScore),
        (MulticlassClassificationScores.TOP_K_ACCURACY, TopKAccuracyScore),
        (MulticlassClassificationScores.PRECISION, PrecisionScore),
        (MulticlassClassificationScores.RECALL, RecallScore),
        (MulticlassClassificationScores.F1, F1Score),
        (MulticlassClassificationScores.MCC, MCCScore),
        (MulticlassClassificationScores.COHEN_KAPPA, CohenKappaScore),
        (MulticlassClassificationScores.LOG_LOSS, LogLossScore),
        (MulticlassClassificationScores.ROC_AUC, ROCAUCScore),
        (MulticlassClassificationScores.PR_AUC, PRAUCScore),
        (MulticlassClassificationScores.GROUND_TRUTH_PROB_MEAN, GroundTruthProbMean),
        (MulticlassClassificationScores.GROUND_TRUTH_PROB_STD, GroundTruthProbSTD),
        (MulticlassClassificationScores.GROUND_TRUTH_PROB_VARIANCE, GroundTruthProbVariance),
        (MulticlassClassificationScores.GROUND_TRUTH_PROB_MEDIAN, GroundTruthProbMedian),
        (
            MulticlassClassificationScores.GROUND_TRUTH_PROB_FIRST_QUARTILE,
            GroundTruthProbFirstQuartile,
        ),
        (
            MulticlassClassificationScores.GROUND_TRUTH_PROB_THIRD_QUARTILE,
            GroundTruthProbThirdQuartile,
        ),
        (MulticlassClassificationScores.GROUND_TRUTH_PROB_MIN, GroundTruthProbMin),
        (MulticlassClassificationScores.GROUND_TRUTH_PROB_MAX, GroundTruthProbMax),
    ],
)
def test_get(
    resource_spec: ClassSpecProtocol,
    artifact_type: MulticlassClassificationScoreType[Any],
    artifact_class: type[MulticlassClassificationScore],
) -> None:
    artifact = MulticlassClassificationScoreRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
