from typing import Any

import pytest
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core.binary_classification._artifacts.arrays.confusion import ConfusionMatrix
from artifact_core.binary_classification._artifacts.arrays.ground_truth_prob import (
    GroundTruthProbPDFArray,
)
from artifact_core.binary_classification._artifacts.arrays.score_distribution import ScorePDFArray
from artifact_core.binary_classification._artifacts.arrays.threshold_variation import (
    DETCurveArray,
    PRCurveArray,
    PrecisionThresholdCurveArray,
    RecallThresholdCurveArray,
    ROCCurveArray,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationArray
from artifact_core.binary_classification._registries.arrays import BinaryClassificationArrayRegistry
from artifact_core.binary_classification._types.arrays import (
    BinaryClassificationArrays,
    BinaryClassificationArrayType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (BinaryClassificationArrays.CONFUSION_MATRIX, ConfusionMatrix),
        (BinaryClassificationArrays.ROC_CURVE, ROCCurveArray),
        (BinaryClassificationArrays.PR_CURVE, PRCurveArray),
        (BinaryClassificationArrays.DET_CURVE, DETCurveArray),
        (BinaryClassificationArrays.RECALL_THRESHOLD_CURVE, RecallThresholdCurveArray),
        (BinaryClassificationArrays.PRECISION_THRESHOLD_CURVE, PrecisionThresholdCurveArray),
        (BinaryClassificationArrays.SCORE_PDF, ScorePDFArray),
        (BinaryClassificationArrays.GROUND_TRUTH_PROB_PDF, GroundTruthProbPDFArray),
    ],
)
def test_get(
    resource_spec: BinaryClassSpecProtocol,
    artifact_type: BinaryClassificationArrayType[Any],
    artifact_class: type[BinaryClassificationArray],
) -> None:
    artifact = BinaryClassificationArrayRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
