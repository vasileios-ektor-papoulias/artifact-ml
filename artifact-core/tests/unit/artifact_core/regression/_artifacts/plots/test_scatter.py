import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._artifacts.arrays.scatter import (
    PredictedVsTrueArray,
    ResidualQQArray,
    ResidualsVsPredictedArray,
)
from artifact_core.regression._artifacts.base import RegressionArray, RegressionPlot
from artifact_core.regression._artifacts.plots.scatter import (
    PredictedVsTruePlot,
    ResidualQQPlot,
    ResidualsVsPredictedPlot,
)
from artifact_core.regression._resources import RegressionArtifactResources


@pytest.mark.parametrize(
    "plot_class, array_class, expected_x_label",
    [
        (PredictedVsTruePlot, PredictedVsTrueArray, "True MaxHR"),
        (ResidualsVsPredictedPlot, ResidualsVsPredictedArray, "Predicted MaxHR"),
        (ResidualQQPlot, ResidualQQArray, "Quantile of the standard normal distribution"),
    ],
)
def test_compute(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    resource_spec: TargetSpecProtocol,
    resources: RegressionArtifactResources,
    plot_class: type[RegressionPlot[NoArtifactHyperparams]],
    array_class: type[RegressionArray[NoArtifactHyperparams]],
    expected_x_label: str,
) -> None:
    hyperparams = NoArtifactHyperparams()
    plot = plot_class(resource_spec=resource_spec, hyperparams=hyperparams)
    array = array_class(resource_spec=resource_spec, hyperparams=hyperparams)
    (ax,) = plot.compute(resources=resources).axes
    np.testing.assert_allclose(
        np.asarray(ax.collections[0].get_offsets(), dtype=float), array.compute(resources=resources)
    )
    assert ax.get_xlabel() == expected_x_label
