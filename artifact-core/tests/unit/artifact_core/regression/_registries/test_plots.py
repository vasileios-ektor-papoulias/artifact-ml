from typing import Any

import pytest
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._artifacts.base import RegressionPlot
from artifact_core.regression._artifacts.plots.distributions import (
    AbsoluteErrorCDFPlot,
    ResidualPDFPlot,
    TrueAndPredictedPDFPlot,
)
from artifact_core.regression._artifacts.plots.scatter import (
    PredictedVsTruePlot,
    ResidualQQPlot,
    ResidualsVsPredictedPlot,
)
from artifact_core.regression._registries.plots import RegressionPlotRegistry
from artifact_core.regression._types.plots import (
    RegressionPlots,
    RegressionPlotType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (RegressionPlots.RESIDUAL_PDF, ResidualPDFPlot),
        (RegressionPlots.ABSOLUTE_ERROR_CDF, AbsoluteErrorCDFPlot),
        (RegressionPlots.TRUE_AND_PREDICTED_PDF, TrueAndPredictedPDFPlot),
        (RegressionPlots.PREDICTED_VS_TRUE, PredictedVsTruePlot),
        (RegressionPlots.RESIDUALS_VS_PREDICTED, ResidualsVsPredictedPlot),
        (RegressionPlots.RESIDUAL_QQ, ResidualQQPlot),
    ],
)
def test_get(
    resource_spec: TargetSpecProtocol,
    artifact_type: RegressionPlotType[Any],
    artifact_class: type[RegressionPlot],
) -> None:
    artifact = RegressionPlotRegistry.get(artifact_type=artifact_type, resource_spec=resource_spec)
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
