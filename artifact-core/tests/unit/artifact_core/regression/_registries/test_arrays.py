from typing import Any

import pytest
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._artifacts.arrays.distributions import (
    AbsoluteErrorCDFArray,
    ResidualPDFArray,
    TrueAndPredictedPDFArray,
)
from artifact_core.regression._artifacts.arrays.scatter import (
    PredictedVsTrueArray,
    ResidualQQArray,
    ResidualsVsPredictedArray,
)
from artifact_core.regression._artifacts.base import RegressionArray
from artifact_core.regression._registries.arrays import RegressionArrayRegistry
from artifact_core.regression._types.arrays import (
    RegressionArrays,
    RegressionArrayType,
)


@pytest.mark.parametrize(
    "artifact_type, artifact_class",
    [
        (RegressionArrays.RESIDUAL_PDF, ResidualPDFArray),
        (RegressionArrays.ABSOLUTE_ERROR_CDF, AbsoluteErrorCDFArray),
        (RegressionArrays.TRUE_AND_PREDICTED_PDF, TrueAndPredictedPDFArray),
        (RegressionArrays.PREDICTED_VS_TRUE, PredictedVsTrueArray),
        (RegressionArrays.RESIDUALS_VS_PREDICTED, ResidualsVsPredictedArray),
        (RegressionArrays.RESIDUAL_QQ, ResidualQQArray),
    ],
)
def test_get(
    resource_spec: TargetSpecProtocol,
    artifact_type: RegressionArrayType[Any],
    artifact_class: type[RegressionArray],
) -> None:
    artifact = RegressionArrayRegistry.get(artifact_type=artifact_type, resource_spec=resource_spec)
    assert isinstance(artifact, artifact_class)
    assert artifact.resource_spec == resource_spec
