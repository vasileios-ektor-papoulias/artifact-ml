import numpy as np
import pytest
from artifact_core._base.core.hyperparams import NoArtifactHyperparams
from artifact_core._libs.resource_specs.regression.protocol import TargetSpecProtocol
from artifact_core.regression._artifacts.arrays.distributions import (
    AbsoluteErrorCDFArray,
    ResidualPDFArray,
    TrueAndPredictedPDFArray,
)
from artifact_core.regression._artifacts.base import RegressionArray
from artifact_core.regression._resources import RegressionArtifactResources


@pytest.mark.parametrize(
    "artifact_class, expected_ranges",
    [
        (ResidualPDFArray, {0: (-2, 1)}),
        (TrueAndPredictedPDFArray, {0: (1, 5), 1: (2, 7)}),
    ],
)
def test_compute_pdf(
    resource_spec: TargetSpecProtocol,
    resources: RegressionArtifactResources,
    artifact_class: type[RegressionArray[NoArtifactHyperparams]],
    expected_ranges: dict[int, tuple[float, float]],
) -> None:
    artifact = artifact_class(resource_spec=resource_spec, hyperparams=NoArtifactHyperparams())
    arr_pdf = artifact.compute(resources=resources)
    assert set(arr_pdf[:, 0]) == set(expected_ranges)
    for series, expected_range in expected_ranges.items():
        _, left, right, density, _ = arr_pdf[arr_pdf[:, 0] == series].T
        assert (left[0], right[-1]) == pytest.approx(expected_range)
        assert np.sum((right - left) * density) == pytest.approx(1)


def test_compute_cdf(
    resource_spec: TargetSpecProtocol, resources: RegressionArtifactResources
) -> None:
    artifact = AbsoluteErrorCDFArray(
        resource_spec=resource_spec, hyperparams=NoArtifactHyperparams()
    )
    np.testing.assert_allclose(
        artifact.compute(resources=resources),
        [[0.0, 0.0, 0.25], [0.0, 1.0, 0.5], [0.0, 1.0, 0.75], [0.0, 2.0, 1.0]],
    )
