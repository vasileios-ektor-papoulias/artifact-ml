import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._artifacts.arrays.scatter import (
    PredictedVsTrueArray,
    ResidualQQArray,
    ResidualsVsPredictedArray,
)
from artifact_core.regression._artifacts.base import RegressionArray
from artifact_core.regression._resources import RegressionArtifactResources


@pytest.mark.parametrize(
    "artifact_class, expected",
    [
        (PredictedVsTrueArray, [[1, 2], [2, 2], [4, 3], [5, 7]]),
        (ResidualsVsPredictedArray, [[2, -1], [2, 0], [3, 1], [7, -2]]),
        (ResidualQQArray, [[-1.15035, -2], [-0.318639, -1], [0.318639, 0], [1.15035, 1]]),
    ],
)
def test_compute(
    resource_spec: TargetSpecProtocol,
    resources: RegressionArtifactResources,
    artifact_class: type[RegressionArray[NoArtifactHyperparams]],
    expected: list[list[float]],
) -> None:
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NoArtifactHyperparams())
    np.testing.assert_allclose(artifact.compute(resources=resources), expected, rtol=1e-5)
