from typing import Any

import pytest
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.array_collections.confusion import (
    ConfusionMatrixArrays,
)
from artifact_core.multiclass_classification._artifacts.array_collections.one_vs_rest import (
    PRCurveArrays,
    ROCCurveArrays,
)
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationArrayCollection,
)
from artifact_core.multiclass_classification._registries.array_collections import (
    MulticlassClassificationArrayCollectionRegistry,
)
from artifact_core.multiclass_classification._types.array_collections import (
    MulticlassClassificationArrayCollections,
    MulticlassClassificationArrayCollectionType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (MulticlassClassificationArrayCollections.CONFUSION_MATRICES, ConfusionMatrixArrays),
        (MulticlassClassificationArrayCollections.ROC_CURVES, ROCCurveArrays),
        (MulticlassClassificationArrayCollections.PR_CURVES, PRCurveArrays),
    ],
)
def test_get(
    resource_spec: ClassSpecProtocol,
    artifact_type: MulticlassClassificationArrayCollectionType[Any],
    artifact_class: type[MulticlassClassificationArrayCollection],
) -> None:
    artifact = MulticlassClassificationArrayCollectionRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
