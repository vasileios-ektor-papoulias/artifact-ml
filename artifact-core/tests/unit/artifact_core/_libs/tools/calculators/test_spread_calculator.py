import numpy as np
import pytest
from artifact_core._libs.tools.calculators.spread_calculator import SpreadCalculator


@pytest.mark.parametrize(
    "values, magnitude, expected",
    [
        ([0.0, 0.0], None, True),
        ([3.0, 3.0], None, True),
        ([0.1 + 0.2, 0.3], None, True),
        ([1.0, 1.0 + 1e-9], None, False),
        ([1e-200, 2e-200], None, False),
        ([1e-9, 2e-9], 1e6, True),
        ([1e-9, 2e-9], 1.0, False),
    ],
)
def test_is_constant(values: list[float], magnitude: float | None, expected: bool) -> None:
    result = SpreadCalculator.is_constant(values=np.array(values), magnitude=magnitude)
    assert result is expected
