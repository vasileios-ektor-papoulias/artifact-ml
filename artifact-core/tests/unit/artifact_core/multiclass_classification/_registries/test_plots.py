from typing import Any

import pytest
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core.multiclass_classification._artifacts.base import MulticlassClassificationPlot
from artifact_core.multiclass_classification._artifacts.plots.confusion import ConfusionMatrixPlot
from artifact_core.multiclass_classification._artifacts.plots.ground_truth_prob import (
    GroundTruthProbPDFPlot,
)
from artifact_core.multiclass_classification._registries.plots import (
    MulticlassClassificationPlotRegistry,
)
from artifact_core.multiclass_classification._types.plots import (
    MulticlassClassificationPlots,
    MulticlassClassificationPlotType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (MulticlassClassificationPlots.CONFUSION_MATRIX_PLOT, ConfusionMatrixPlot),
        (MulticlassClassificationPlots.GROUND_TRUTH_PROB_PDF, GroundTruthProbPDFPlot),
    ],
)
def test_get(
    resource_spec: ClassSpecProtocol,
    artifact_type: MulticlassClassificationPlotType[Any],
    artifact_class: type[MulticlassClassificationPlot],
) -> None:
    artifact = MulticlassClassificationPlotRegistry.get(
        artifact_type=artifact_type, resource_spec=resource_spec
    )
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
