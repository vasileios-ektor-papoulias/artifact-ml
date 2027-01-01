from collections.abc import Hashable, Mapping

import numpy as np
import pytest
from artifact_core._libs.artifacts.regression.scatter.qq_calculator import ResidualQQCalculator


def test_compute(true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]) -> None:
    arr_qq = ResidualQQCalculator.compute(true=true, predicted=predicted)
    # Quantiles of the normal distribution at 1/8, 3/8, 5/8 and 7/8.
    expected = [[-1.15035, -2], [-0.318639, -1], [0.318639, 0], [1.15035, 1]]
    np.testing.assert_allclose(arr_qq, expected, rtol=1e-5)


def test_compute_normal_line(
    true: Mapping[Hashable, float], predicted: Mapping[Hashable, float]
) -> None:
    line = ResidualQQCalculator.compute_normal_line(true=true, predicted=predicted)
    assert line.mean == -0.5
    assert line.std == pytest.approx(1.25**0.5)
