from typing import Any

import pytest
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationPlot
from artifact_core.binary_classification._artifacts.plots.confusion import ConfusionMatrixPlot
from artifact_core.binary_classification._artifacts.plots.ground_truth_prob import (
    GroundTruthProbPDFPlot,
)
from artifact_core.binary_classification._artifacts.plots.score_distribution import (
    ScoreDistributionPlot,
)
from artifact_core.binary_classification._artifacts.plots.threshold_variation import (
    DETCurve,
    PRCurve,
    PrecisionThresholdCurve,
    RecallThresholdCurve,
    ROCCurve,
)
from artifact_core.binary_classification._registries.plots import BinaryClassificationPlotRegistry
from artifact_core.binary_classification._types.plots import (
    BinaryClassificationPlots,
    BinaryClassificationPlotType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (BinaryClassificationPlots.CONFUSION_MATRIX_PLOT, ConfusionMatrixPlot),
        (BinaryClassificationPlots.ROC_CURVE, ROCCurve),
        (BinaryClassificationPlots.PR_CURVE, PRCurve),
        (BinaryClassificationPlots.DET_CURVE, DETCurve),
        (BinaryClassificationPlots.RECALL_THRESHOLD_CURVE, RecallThresholdCurve),
        (BinaryClassificationPlots.PRECISION_THRESHOLD_CURVE, PrecisionThresholdCurve),
        (BinaryClassificationPlots.SCORE_PDF, ScoreDistributionPlot),
        (BinaryClassificationPlots.GROUND_TRUTH_PROB_PDF, GroundTruthProbPDFPlot),
    ],
)
def test_get(
    resource_spec: BinaryClassSpecProtocol,
    artifact_type: BinaryClassificationPlotType[Any],
    artifact_class: type[BinaryClassificationPlot],
) -> None:
    artifact = BinaryClassificationPlotRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
