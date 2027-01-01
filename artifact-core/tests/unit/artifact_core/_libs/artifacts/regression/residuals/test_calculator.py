from collections.abc import Hashable, Mapping

import numpy as np
from artifact_core._libs.artifacts.regression.residuals.calculator import ResidualCalculator


def test_compute_residuals(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    residuals = ResidualCalculator.compute_residuals(true=true, predicted=predicted)
    np.testing.assert_array_equal(residuals, [-1, 0, 1, -2])


def test_compute_absolute_errors(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    errors = ResidualCalculator.compute_absolute_errors(true=true, predicted=predicted)
    np.testing.assert_array_equal(errors, [1, 0, 1, 2])
