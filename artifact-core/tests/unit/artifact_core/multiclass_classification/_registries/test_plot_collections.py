from typing import Any

import pytest
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import (
    MulticlassClassificationPlotCollection,
)
from artifact_core.multiclass_classification._artifacts.plot_collections.confusion import (
    ConfusionMatrixPlots,
)
from artifact_core.multiclass_classification._artifacts.plot_collections.one_vs_rest import (
    PRCurvePlots,
    ROCCurvePlots,
)
from artifact_core.multiclass_classification._registries.plot_collections import (
    MulticlassClassificationPlotCollectionRegistry,
)
from artifact_core.multiclass_classification._types.plot_collections import (
    MulticlassClassificationPlotCollections,
    MulticlassClassificationPlotCollectionType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (MulticlassClassificationPlotCollections.CONFUSION_MATRIX_PLOTS, ConfusionMatrixPlots),
        (MulticlassClassificationPlotCollections.ROC_CURVES, ROCCurvePlots),
        (MulticlassClassificationPlotCollections.PR_CURVES, PRCurvePlots),
    ],
)
def test_get(
    resource_spec: ClassSpecProtocol,
    artifact_type: MulticlassClassificationPlotCollectionType[Any],
    artifact_class: type[MulticlassClassificationPlotCollection],
) -> None:
    artifact = MulticlassClassificationPlotCollectionRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
