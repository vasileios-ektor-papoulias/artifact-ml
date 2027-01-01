import pytest
from artifact_core._base.core.hyperparams import NO_ARTIFACT_HYPERPARAMS
from artifact_core._libs.artifacts.classification.ground_truth_prob.plotter import (
    GroundTruthProbPDFPlotter,
)
from artifact_core._libs.resource_specs.binary_classification.protocol import (
    BinaryClassSpecProtocol,
)
from artifact_core.binary_classification._artifacts.plots.ground_truth_prob import (
    GroundTruthProbPDFPlot,
)
from artifact_core.binary_classification._resources import BinaryClassificationArtifactResources
from matplotlib.figure import Figure
from pytest_mock import MockerFixture


@pytest.mark.unit
def test_compute(
    mocker: MockerFixture,
    resource_spec: BinaryClassSpecProtocol,
    resources: BinaryClassificationArtifactResources,
):
    fake_fig = Figure()
    patch_plot = mocker.patch.object(
        target=GroundTruthProbPDFPlotter, attribute="plot", return_value=fake_fig
    )
    artifact = GroundTruthProbPDFPlot(
        resource_spec=resource_spec, hyperparams=NO_ARTIFACT_HYPERPARAMS
    )
    result = artifact.compute(resources=resources)
    patch_plot.assert_called_once_with(
        true_class_store=resources.true_class_store,
        classification_results=resources.classification_results,
    )
    assert result is fake_fig
