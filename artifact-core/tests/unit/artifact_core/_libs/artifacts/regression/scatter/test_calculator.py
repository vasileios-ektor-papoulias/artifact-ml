from collections.abc import Hashable, Mapping

import numpy as np
from artifact_core._libs.artifacts.regression.scatter.calculator import RegressionScatterCalculator


def test_compute_predicted_vs_true(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    arr_points = RegressionScatterCalculator.compute_predicted_vs_true(
        true=true, predicted=predicted
    )
    np.testing.assert_array_equal(arr_points, [[1, 2], [2, 2], [4, 3], [5, 7]])


def test_compute_residuals_vs_predicted(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    arr_points = RegressionScatterCalculator.compute_residuals_vs_predicted(
        true=true, predicted=predicted
    )
    np.testing.assert_array_equal(arr_points, [[2, -1], [2, 0], [3, 1], [7, -2]])
