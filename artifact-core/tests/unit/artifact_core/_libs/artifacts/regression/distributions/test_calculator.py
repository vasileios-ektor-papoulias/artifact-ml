from collections.abc import Callable, Hashable, Mapping

import numpy as np
import pytest
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.regression.distributions.calculator import (
    RegressionDistributionCalculator,
)


@pytest.mark.parametrize(
    "compute, expected_ranges",
    [
        (RegressionDistributionCalculator.compute_residual_pdf, {0: (-2, 1)}),
        (RegressionDistributionCalculator.compute_target_pdf, {0: (1, 5), 1: (2, 7)}),
    ],
)
def test_compute_pdf(
    true: Mapping[Hashable, float],
    predicted: Mapping[Hashable, float],
    compute: Callable[..., Array],
    expected_ranges: dict[int, tuple[float, float]],
) -> None:
    arr_pdf = compute(true=true, predicted=predicted)
    assert set(arr_pdf[:, 0]) == set(expected_ranges)
    for series, expected_range in expected_ranges.items():
        _, left, right, density, _ = arr_pdf[arr_pdf[:, 0] == series].T
        assert len(left) == 50
        assert (left[0], right[-1]) == pytest.approx(expected_range)
        assert np.sum((right - left) * density) == pytest.approx(1)


@pytest.mark.parametrize(
    "compute, expected_series",
    [
        (RegressionDistributionCalculator.compute_residual_curve, {0}),
        (RegressionDistributionCalculator.compute_target_curves, {0, 1}),
    ],
)
def test_compute_curves(
    true: Mapping[Hashable, float],
    predicted: Mapping[Hashable, float],
    compute: Callable[..., Array],
    expected_series: set[int],
) -> None:
    arr_curves = compute(true=true, predicted=predicted)
    assert arr_curves.shape[1] == 3
    assert set(arr_curves[:, 0]) == expected_series
    assert (arr_curves[:, 2] > 0).all()


def test_compute_absolute_error_cdf(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    arr_cdf = RegressionDistributionCalculator.compute_absolute_error_cdf(
        true=true, predicted=predicted
    )
    np.testing.assert_allclose(arr_cdf, [[0.0, 0.0, 0.25], [0.0, 1.0, 0.75], [0.0, 2.0, 1.0]])


def test_residuals_that_differ_by_rounding_have_no_shape() -> None:
    true: Mapping[Hashable, float] = {i: i * 1e8 / 3 for i in range(1, 21)}
    predicted: Mapping[Hashable, float] = {i: value - 0.1 for i, value in true.items()}
    arr_pdf = RegressionDistributionCalculator.compute_residual_pdf(true=true, predicted=predicted)
    arr_curve = RegressionDistributionCalculator.compute_residual_curve(
        true=true, predicted=predicted
    )
    assert np.count_nonzero(arr_pdf[:, 3]) == 1
    assert np.isnan(arr_curve[:, 2]).all()
