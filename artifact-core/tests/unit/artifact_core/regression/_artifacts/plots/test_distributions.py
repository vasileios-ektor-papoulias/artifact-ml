import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._artifacts.arrays.distributions import (
    AbsoluteErrorCDFArray,
    ResidualPDFArray,
    TrueAndPredictedPDFArray,
)
from artifact_core.regression._artifacts.base import RegressionArray, RegressionPlot
from artifact_core.regression._artifacts.plots.distributions import (
    AbsoluteErrorCDFPlot,
    ResidualPDFPlot,
    TrueAndPredictedPDFPlot,
)
from artifact_core.regression._resources import RegressionArtifactResources
from matplotlib.patches import Rectangle


@pytest.mark.parametrize(
    "plot_class, array_class, expected_title",
    [
        (ResidualPDFPlot, ResidualPDFArray, "PDF: Residual (true minus predicted)"),
        (TrueAndPredictedPDFPlot, TrueAndPredictedPDFArray, "PDF Comparison: MaxHR"),
    ],
)
def test_compute_pdf(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    resource_spec: TargetSpecProtocol,
    resources: RegressionArtifactResources,
    plot_class: type[RegressionPlot[NoArtifactHyperparams]],
    array_class: type[RegressionArray[NoArtifactHyperparams]],
    expected_title: str,
) -> None:
    hyperparams = NoArtifactHyperparams()
    plot = plot_class(resource_spec=resource_spec, hyperparams=hyperparams)
    array = array_class(resource_spec=resource_spec, hyperparams=hyperparams)
    fig = plot.compute(resources=resources)
    _, left, _, density, _ = array.compute(resources=resources).T
    bars = [bar for bar in fig.axes[0].patches if isinstance(bar, Rectangle)]
    np.testing.assert_allclose(
        [(bar.get_x(), bar.get_height()) for bar in bars], np.column_stack([left, density])
    )
    assert fig.get_suptitle() == expected_title


def test_compute_cdf(
    set_agg_backend: None,
    close_all_figs_after_test: None,
    resource_spec: TargetSpecProtocol,
    resources: RegressionArtifactResources,
) -> None:
    hyperparams = NoArtifactHyperparams()
    plot = AbsoluteErrorCDFPlot(resource_spec=resource_spec, hyperparams=hyperparams)
    array = AbsoluteErrorCDFArray(resource_spec=resource_spec, hyperparams=hyperparams)
    (line,) = plot.compute(resources=resources).axes[0].lines
    np.testing.assert_array_equal(line.get_xydata(), array.compute(resources=resources)[:, 1:])
