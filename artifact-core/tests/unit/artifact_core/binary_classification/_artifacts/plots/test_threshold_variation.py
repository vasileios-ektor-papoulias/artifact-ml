import pytest
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS, NoArtifactHyperparams
from artifact_core._libs.artifacts.binary_classification.threshold_variation.curves import (
    ThresholdVariationCurveType,
)
from artifact_core._libs.artifacts.binary_classification.threshold_variation.plotter import (
    ThresholdVariationCurvePlotter,
)
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core._libs.resources.binary_classification.class_store import BinaryClassStore
from artifact_core._libs.resources.binary_classification.classification_results import (
    BinaryClassificationResults,
)
from artifact_core.binary_classification._artifacts.base import BinaryClassificationPlot
from artifact_core.binary_classification._artifacts.plots.threshold_variation import (
    DETCurve,
    PRCurve,
    PrecisionThresholdCurve,
    RecallThresholdCurve,
    ROCCurve,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources
from matplotlib.figure import Figure
from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    "artifact_class, curve_type",
    [
        (ROCCurve, ThresholdVariationCurveType.ROC),
        (PRCurve, ThresholdVariationCurveType.PR),
        (DETCurve, ThresholdVariationCurveType.DET),
        (RecallThresholdCurve, ThresholdVariationCurveType.RECALL_THRESHOLD),
        (PrecisionThresholdCurve, ThresholdVariationCurveType.PRECISION_THRESHOLD),
    ],
)
def test_compute(
    mocker: MockerFixture,
    resource_spec: BinaryClassSpecProtocol,
    true_class_store: BinaryClassStore,
    classification_results: BinaryClassificationResults,
    artifact_class: type[BinaryClassificationPlot[NoArtifactHyperparams]],
    curve_type: ThresholdVariationCurveType,
) -> None:
    fake_fig = Figure()
    patch_plot = mocker.patch.object(
        target=ThresholdVariationCurvePlotter,
        attribute="plot",
        return_value=fake_fig,
    )
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS)
    resources = BinaryClassificationArtifactResources.from_stores(
        true_class_store=true_class_store,
        classification_results=classification_results,
    )
    result = artifact.compute(resources=resources)
    patch_plot.assert_called_once_with(
        curve_type=curve_type,
        true=true_class_store.id_to_is_positive,
        probs=classification_results.id_to_prob_pos,
    )
    assert result is fake_fig
