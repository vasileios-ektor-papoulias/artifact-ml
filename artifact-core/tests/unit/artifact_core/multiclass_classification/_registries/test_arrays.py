from typing import Any

import pytest
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.arrays.confusion import ConfusionMatrix
from artifact_core.multiclass_classification._artifacts.arrays.ground_truth_prob import (
    GroundTruthProbPDFArray,
)
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationArray
from artifact_core.multiclass_classification._registries.arrays import (
    MulticlassClassificationArrayRegistry,
)
from artifact_core.multiclass_classification._types.arrays import (
    MulticlassClassificationArrays,
    MulticlassClassificationArrayType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (MulticlassClassificationArrays.CONFUSION_MATRIX, ConfusionMatrix),
        (MulticlassClassificationArrays.GROUND_TRUTH_PROB_PDF, GroundTruthProbPDFArray),
    ],
)
def test_get(
    resource_spec: ClassSpecProtocol,
    artifact_type: MulticlassClassificationArrayType[Any],
    artifact_class: type[MulticlassClassificationArray],
) -> None:
    artifact = MulticlassClassificationArrayRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
